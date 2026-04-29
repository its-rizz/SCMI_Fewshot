#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCMI Few-Shot ProtoNet trainer using cached high-quality residual patches.

The script reads a YAML/JSON config that fully describes:

    - Dataset paths (train / test directories, expected layout: <root>/<class>/*.jpg)
    - Number of training images per class (the "few-shot" support budget)
    - Few-shot setting (n_way, q_query, list of K-shots to evaluate)
    - Patch extraction parameters (size, stride, top-K quality patches)
    - Optimization parameters (episodes, lr, weight decay, embedding dim, ...)
    - Output / caching behavior

Any config value can also be overridden via CLI flags, which is convenient for
sweeping a single parameter without editing files.

Pipeline (per K-shot in `k_shot_list`):

    1. Selects only `max_train_images_per_class` images per class from `train_dir`.
    2. Splits the selected set into an episodic-train / validation split.
    3. Builds (or loads from a shared on-disk cache) high-quality residual
       patch banks for episodic-train / val / final-train / test.
    4. Trains a ConvNet Prototypical Network, picks the best checkpoint by
       validation episodic accuracy.
    5. Builds final per-class prototypes from all selected training images
       (or only the episodic-train split) and runs image-level inference on
       the test set with three voting schemes:
            - Average probability voting
            - Majority voting
            - Confidence-weighted voting
    6. Writes per-K-shot predictions, classification report, confusion matrix,
       and a `summary.json`. After all K-shots finish, an `all_shots_summary.csv`
       and `.json` are written under `output_root`.

Usage:

    python train.py --config configs/socrates.yaml

    # CLI overrides (any config key can be overridden via --override key=value):
    python train.py --config configs/socrates.yaml \
        --override episodes=5000 \
        --override max_train_images_per_class=20 \
        --override k_shot_list=[1,2,3,5,10]
"""

import argparse
import ast
import hashlib
import json
import math
import os
import random
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

warnings.filterwarnings("ignore")


# ============================================================
# DEFAULT CONFIG
# ============================================================
# Anything in the YAML/JSON config file overrides these defaults.
# Anything passed via --override key=value overrides the YAML.

DEFAULT_CONFIG = {
    "train_dir": None,
    "test_dir": None,
    "output_root": "./runs/scmi_fewshot",

    "seed": 42,
    "img_extensions": [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"],

    "k_shot_list": [1, 2, 3, 5, 10],
    "n_way": 5,
    "q_query": 10,

    "max_train_images_per_class": 10,
    "val_images_per_class": 4,

    "patch_size": 224,
    "patch_stride": 112,
    "top_k_train_patches": 10,
    "top_k_val_patches": 10,
    "top_k_test_patches": 10,

    "use_patch_cache": True,
    "rebuild_patch_cache": False,
    "shared_cache_dir_name": "shared_patch_cache",

    "episodes": 3000,
    "eval_every": 250,

    "val_n_way": 5,
    "val_k_shot": 2,
    "val_q_query": 2,
    "val_episodes": 200,

    "lr": 1e-4,
    "weight_decay": 1e-4,
    "embedding_dim": 256,
    "grad_clip_norm": 5.0,

    "test_batch_size": 64,

    # Patch quality scoring constants. Defaults match the paper.
    "quality_alpha": 0.7,
    "quality_beta": 4.0,
    "quality_gamma": math.log(0.01),

    "use_augmentation": True,
    "aug_flip_prob": 0.5,
    "aug_noise_prob": 0.2,
    "aug_noise_std": 0.01,

    "best_model_name": "best_protonet_by_val.pth",
    "last_model_name": "last_protonet.pth",

    "use_all_selected_for_final_prototypes": True,
}


# ============================================================
# CONFIG LOADING / OVERRIDES
# ============================================================

def _load_yaml_or_json(path: Path) -> dict:
    text = path.read_text()
    if path.suffix.lower() in (".yaml", ".yml"):
        loaded = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        loaded = json.loads(text)
    else:
        # Try YAML first (it's a superset of JSON), then fall back.
        try:
            loaded = yaml.safe_load(text)
        except yaml.YAMLError:
            loaded = json.loads(text)
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config at {path} must be a mapping, got {type(loaded).__name__}.")
    return loaded


def _coerce_value(raw: str):
    """Best-effort string -> Python value coercion for --override."""
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _apply_overrides(config: dict, overrides: list) -> dict:
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--override expects key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        config[key] = _coerce_value(raw.strip())
    return config


def load_config(config_path: str | None, overrides: list | None = None) -> dict:
    config = dict(DEFAULT_CONFIG)
    if config_path:
        p = Path(config_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        config.update(_load_yaml_or_json(p))
    config = _apply_overrides(config, overrides)

    if config.get("train_dir") in (None, ""):
        raise ValueError("Config is missing required field: train_dir")
    if config.get("test_dir") in (None, ""):
        raise ValueError("Config is missing required field: test_dir")

    config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    return config


# ============================================================
# UTILS
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4, default=str)


def is_image_file(path, extensions):
    return Path(path).suffix.lower() in extensions


def read_image_rgb(path):
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def list_class_images(root_dir, img_extensions):
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path not found: {root_dir}")

    class_to_images = {}
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue
        image_paths = sorted(
            str(p)
            for p in class_dir.rglob("*")
            if p.is_file() and is_image_file(p, img_extensions)
        )
        if image_paths:
            class_to_images[class_dir.name] = image_paths
    return class_to_images


def limit_train_images_per_class(class_to_images, max_images_per_class=20, seed=42):
    rng = random.Random(seed)
    limited = {}
    for class_name, images in class_to_images.items():
        images = sorted(images)
        if len(images) > max_images_per_class:
            selected = sorted(rng.sample(images, max_images_per_class))
        else:
            selected = images
        limited[class_name] = selected
    return limited


def split_train_val_per_class(class_to_images, val_images_per_class=4, seed=42):
    rng = random.Random(seed)
    train_split, val_split = {}, {}

    for class_name, images in class_to_images.items():
        shuffled = sorted(images)[:]
        rng.shuffle(shuffled)

        if val_images_per_class <= 0:
            val_imgs = []
            train_imgs = sorted(shuffled)
        elif len(shuffled) <= val_images_per_class:
            val_count = max(1, len(shuffled) // 4)
            val_imgs = sorted(shuffled[:val_count])
            val_set = set(val_imgs)
            train_imgs = sorted(p for p in shuffled if p not in val_set)
        else:
            val_imgs = sorted(shuffled[:val_images_per_class])
            train_imgs = sorted(shuffled[val_images_per_class:])

        train_split[class_name] = train_imgs
        val_split[class_name] = val_imgs

    return train_split, val_split


def resize_if_small(img, patch_size):
    h, w = img.shape[:2]
    if h >= patch_size and w >= patch_size:
        return img
    scale = patch_size / min(h, w)
    return cv2.resize(
        img,
        (int(round(w * scale)), int(round(h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )


def stable_hash_for_paths(class_to_images, config, split_name, top_k):
    """Stable cache key based only on image paths and patch settings, so the
    same patch bank can be reused across all K-shot experiments."""
    payload = {
        "split_name": split_name,
        "class_to_images": {k: sorted(v) for k, v in sorted(class_to_images.items())},
        "patch_size": config["patch_size"],
        "patch_stride": config["patch_stride"],
        "quality_alpha": config["quality_alpha"],
        "quality_beta": config["quality_beta"],
        "quality_gamma": config["quality_gamma"],
        "top_k": top_k,
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


# ============================================================
# HIGH-QUALITY PATCH EXTRACTION
# ============================================================

def patch_quality_score(patch_rgb, alpha=0.7, beta=4.0, gamma=math.log(0.01)):
    patch = patch_rgb.astype(np.float32) / 255.0
    scores = []
    for c in range(3):
        channel = patch[:, :, c]
        mu = float(np.mean(channel))
        sigma = float(np.std(channel))
        term1 = alpha * beta * (mu - mu * mu)
        term2 = (1.0 - alpha) * (1.0 - math.exp(gamma * sigma))
        scores.append(term1 + term2)
    return float(np.mean(scores))


def extract_candidate_patches(img_rgb, patch_size, stride):
    h, w = img_rgb.shape[:2]
    patches = []
    if h < patch_size or w < patch_size:
        return patches

    y_positions = list(range(0, h - patch_size + 1, stride))
    x_positions = list(range(0, w - patch_size + 1, stride))
    if not y_positions or y_positions[-1] != h - patch_size:
        y_positions.append(h - patch_size)
    if not x_positions or x_positions[-1] != w - patch_size:
        x_positions.append(w - patch_size)

    for y in y_positions:
        for x in x_positions:
            patches.append((img_rgb[y:y + patch_size, x:x + patch_size], x, y))
    return patches


def select_top_quality_patches(img_rgb, patch_size, stride, top_k, alpha, beta, gamma):
    img_rgb = resize_if_small(img_rgb, patch_size)
    candidates = extract_candidate_patches(img_rgb, patch_size, stride)

    if not candidates:
        img_resized = cv2.resize(img_rgb, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
        return [(img_resized, 0, 0, 0.0)]

    scored = [
        (patch_quality_score(p, alpha=alpha, beta=beta, gamma=gamma), p, x, y)
        for p, x, y in candidates
    ]
    scored.sort(key=lambda z: z[0], reverse=True)
    return [(p, x, y, score) for score, p, x, y in scored[:top_k]]


# ============================================================
# RESIDUAL PREPROCESSING
# ============================================================

def median_residual_rgb(patch_rgb):
    patch = patch_rgb.astype(np.float32)
    residual_channels = []
    for c in range(3):
        channel = patch[:, :, c].astype(np.uint8)
        med = cv2.medianBlur(channel, 3).astype(np.float32)
        residual_channels.append(patch[:, :, c] - med)
    residual = np.stack(residual_channels, axis=2)
    residual = np.clip(residual, -30, 30) / 30.0
    return residual.astype(np.float32)


def patch_rgb_to_tensor(patch_rgb):
    return torch.from_numpy(median_residual_rgb(patch_rgb)).permute(2, 0, 1).float()


def augment_residual_tensor(tensor, config):
    x = tensor.clone()
    if random.random() < config["aug_flip_prob"]:
        x = torch.flip(x, dims=[2])
    if random.random() < config["aug_noise_prob"]:
        x = torch.clamp(x + torch.randn_like(x) * float(config["aug_noise_std"]), -1.0, 1.0)
    return x


# ============================================================
# PATCH BANK WITH SHARED CACHE
# ============================================================

class PatchBank:
    def __init__(self, class_to_images, config, split):
        self.class_to_images = class_to_images
        self.config = config
        self.split = split
        self.data = defaultdict(list)

        top_k_map = {
            "episodic_train": config["top_k_train_patches"],
            "validation": config["top_k_val_patches"],
            "final_train_selected": config["top_k_train_patches"],
            "test": config["top_k_test_patches"],
        }
        if split not in top_k_map:
            raise ValueError(f"Unknown split: {split}")
        self.top_k = top_k_map[split]

        self.build_or_load()

    def cache_path(self):
        cache_dir = Path(self.config["output_root"]) / self.config["shared_cache_dir_name"]
        ensure_dir(cache_dir)
        key = stable_hash_for_paths(self.class_to_images, self.config, self.split, self.top_k)
        fname = (
            f"{self.split}"
            f"_ps{self.config['patch_size']}"
            f"_st{self.config['patch_stride']}"
            f"_tk{self.top_k}"
            f"_{key}.pt"
        )
        return cache_dir / fname

    def build_or_load(self):
        path = self.cache_path()
        if (
            self.config["use_patch_cache"]
            and path.exists()
            and not self.config["rebuild_patch_cache"]
        ):
            print(f"\nLoading cached patch bank for {self.split}: {path}")
            obj = torch.load(path, map_location="cpu")
            self.data = defaultdict(list, obj["data"])
            return

        print(f"\nBuilding patch bank for {self.split}...")
        print(f"Cache will be saved to: {path}")

        for class_name in sorted(self.class_to_images.keys()):
            image_paths = self.class_to_images[class_name]
            print(f"{self.split} | {class_name} | images = {len(image_paths)}")

            for img_path in tqdm(image_paths, desc=f"{self.split}:{class_name}"):
                try:
                    img_rgb = read_image_rgb(img_path)
                    selected = select_top_quality_patches(
                        img_rgb=img_rgb,
                        patch_size=self.config["patch_size"],
                        stride=self.config["patch_stride"],
                        top_k=self.top_k,
                        alpha=self.config["quality_alpha"],
                        beta=self.config["quality_beta"],
                        gamma=self.config["quality_gamma"],
                    )

                    tensors, patch_meta = [], []
                    for patch_rgb, x, y, q in selected:
                        tensors.append(patch_rgb_to_tensor(patch_rgb))
                        patch_meta.append({"x": int(x), "y": int(y), "quality": float(q)})

                    if not tensors:
                        continue

                    self.data[class_name].append({
                        "image_path": img_path,
                        "patch_tensors": torch.stack(tensors, dim=0).cpu(),
                        "patch_meta": patch_meta,
                    })
                except Exception as e:
                    print(f"[WARNING] Failed image: {img_path}\nReason: {e}")

        if self.config["use_patch_cache"]:
            torch.save({
                "data": dict(self.data),
                "split": self.split,
                "config_subset": {
                    "patch_size": self.config["patch_size"],
                    "patch_stride": self.config["patch_stride"],
                    "top_k": self.top_k,
                },
            }, path)
            print(f"Saved patch cache: {path}")

    def get_classes(self):
        return sorted(self.data.keys())

    def get_images(self, class_name):
        return self.data[class_name]

    def sample_patch_from_image(self, image_record, use_augmentation=False):
        patch_tensors = image_record["patch_tensors"]
        idx = random.randrange(patch_tensors.shape[0])
        tensor = patch_tensors[idx]
        if use_augmentation:
            tensor = augment_residual_tensor(tensor, self.config)
        else:
            tensor = tensor.clone()
        return tensor

    def get_all_patch_tensors_from_image(self, image_record):
        return [
            image_record["patch_tensors"][i].clone()
            for i in range(image_record["patch_tensors"].shape[0])
        ]


# ============================================================
# EPISODE SAMPLER
# ============================================================

class FewShotEpisodeSampler:
    def __init__(self, patch_bank, n_way, k_shot, q_query, use_augmentation=True):
        self.patch_bank = patch_bank
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.use_augmentation = use_augmentation
        self.classes = patch_bank.get_classes()
        if len(self.classes) < self.n_way:
            raise ValueError(
                f"n_way={self.n_way}, but only {len(self.classes)} classes available."
            )

    def sample_episode(self):
        selected_classes = random.sample(self.classes, self.n_way)
        support_tensors, support_labels, query_tensors, query_labels = [], [], [], []

        for local_label, class_name in enumerate(selected_classes):
            images = self.patch_bank.get_images(class_name)
            required = self.k_shot + self.q_query
            if not images:
                raise RuntimeError(f"No images available for class: {class_name}")
            sampled_images = (
                random.choices(images, k=required)
                if len(images) < required
                else random.sample(images, required)
            )

            for img_rec in sampled_images[: self.k_shot]:
                support_tensors.append(self.patch_bank.sample_patch_from_image(
                    img_rec, use_augmentation=self.use_augmentation,
                ))
                support_labels.append(local_label)

            for img_rec in sampled_images[self.k_shot:]:
                query_tensors.append(self.patch_bank.sample_patch_from_image(
                    img_rec, use_augmentation=self.use_augmentation,
                ))
                query_labels.append(local_label)

        return (
            torch.stack(support_tensors, dim=0),
            torch.tensor(support_labels, dtype=torch.long),
            torch.stack(query_tensors, dim=0),
            torch.tensor(query_labels, dtype=torch.long),
        )


# ============================================================
# MODEL
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SCMIEmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(3, 32, pool=True),     # 224 -> 112
            ConvBlock(32, 64, pool=True),    # 112 -> 56
            ConvBlock(64, 128, pool=True),   # 56 -> 28
            ConvBlock(128, 256, pool=True),  # 28 -> 14
            ConvBlock(256, 256, pool=True),  # 14 -> 7
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projector = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x):
        feat = self.encoder(x)
        feat = self.pool(feat).flatten(1)
        emb = self.projector(feat)
        return F.normalize(emb, p=2, dim=1)


# ============================================================
# PROTOTYPICAL FUNCTIONS
# ============================================================

def compute_prototypes(support_emb, support_y, n_way):
    prototypes = torch.stack(
        [support_emb[support_y == c].mean(dim=0) for c in range(n_way)],
        dim=0,
    )
    return F.normalize(prototypes, p=2, dim=1)


def cosine_logits(query_emb, prototypes, scale=10.0):
    query_emb = F.normalize(query_emb, p=2, dim=1)
    prototypes = F.normalize(prototypes, p=2, dim=1)
    return scale * torch.matmul(query_emb, prototypes.t())


def prototypical_loss(model, support_x, support_y, query_x, query_y, n_way, device):
    support_x, support_y = support_x.to(device), support_y.to(device)
    query_x, query_y = query_x.to(device), query_y.to(device)

    support_emb = model(support_x)
    query_emb = model(query_x)

    prototypes = compute_prototypes(support_emb, support_y, n_way)
    logits = cosine_logits(query_emb, prototypes, scale=10.0)
    loss = F.cross_entropy(logits, query_y)
    acc = (torch.argmax(logits, dim=1) == query_y).float().mean().item()
    return loss, acc


@torch.no_grad()
def evaluate_episodic_validation(model, val_sampler, config):
    model.eval()
    losses, accs = [], []
    for _ in range(config["val_episodes"]):
        s_x, s_y, q_x, q_y = val_sampler.sample_episode()
        loss, acc = prototypical_loss(
            model, s_x, s_y, q_x, q_y, config["val_n_way"], config["device"],
        )
        losses.append(float(loss.item()))
        accs.append(float(acc))
    return float(np.mean(losses)), float(np.mean(accs))


# ============================================================
# TRAINING
# ============================================================

def train_protonet(model, train_sampler, val_sampler, config):
    device = config["device"]
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["episodes"])

    output_dir = Path(config["output_dir"])
    ensure_dir(output_dir)
    best_model_path = output_dir / config["best_model_name"]
    last_model_path = output_dir / config["last_model_name"]

    history = {
        "episode": [], "train_loss": [], "train_episodic_acc": [],
        "val_loss": [], "val_episodic_acc": [], "best_val_episodic_acc": [],
    }

    best_val_acc, best_episode = -1.0, -1
    recent_losses, recent_accs = [], []

    print("\nStarting episodic Prototypical Network training...")
    print(f"Device: {device}")
    print(f"K-shot: {config['k_shot']}")
    print("Best model will be selected using validation episodic accuracy.")

    pbar = tqdm(range(1, config["episodes"] + 1),
                desc=f"Training {config['n_way']}way-{config['k_shot']}shot")

    for episode in pbar:
        model.train()
        s_x, s_y, q_x, q_y = train_sampler.sample_episode()
        loss, acc = prototypical_loss(model, s_x, s_y, q_x, q_y, config["n_way"], device)

        optimizer.zero_grad()
        loss.backward()
        if config["grad_clip_norm"] is not None and config["grad_clip_norm"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip_norm"])
        optimizer.step()
        scheduler.step()

        recent_losses.append(float(loss.item()))
        recent_accs.append(float(acc))
        pbar.set_postfix({
            "loss": f"{np.mean(recent_losses[-50:]):.4f}",
            "acc": f"{np.mean(recent_accs[-50:]):.4f}",
            "best_val": f"{best_val_acc:.4f}" if best_val_acc >= 0 else "NA",
        })

        if episode % config["eval_every"] == 0:
            train_loss = float(np.mean(recent_losses[-config["eval_every"]:]))
            train_acc = float(np.mean(recent_accs[-config["eval_every"]:]))
            val_loss, val_acc = evaluate_episodic_validation(model, val_sampler, config)

            history["episode"].append(episode)
            history["train_loss"].append(train_loss)
            history["train_episodic_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_episodic_acc"].append(val_acc)

            if val_acc > best_val_acc:
                best_val_acc, best_episode = val_acc, episode
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "episode": episode,
                    "best_val_episodic_acc": best_val_acc,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "train_episodic_acc": train_acc,
                }, best_model_path)
                print(f"\nSaved best validation model: {best_model_path}")

            history["best_val_episodic_acc"].append(best_val_acc)
            print(
                f"\nEpisode {episode:05d} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                f"Best Val: {best_val_acc:.4f} @ episode {best_episode}"
            )

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "episode": config["episodes"],
        "best_val_episodic_acc": best_val_acc,
        "best_episode": best_episode,
    }, last_model_path)

    save_json(history, output_dir / "training_history.json")

    print("\nTraining completed.")
    print(f"Best validation episodic accuracy: {best_val_acc:.4f}")
    print(f"Best episode: {best_episode}")
    print(f"Best model path: {best_model_path}")
    print(f"Last model path: {last_model_path}")

    return {
        "best_val_episodic_acc": float(best_val_acc),
        "best_episode": int(best_episode),
        "best_model_path": str(best_model_path),
        "last_model_path": str(last_model_path),
    }


# ============================================================
# EMBEDDING AND TESTING
# ============================================================

@torch.no_grad()
def embed_tensors(model, tensors, device, batch_size=64):
    model.eval()
    embeddings = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i:i + batch_size], dim=0).to(device)
        embeddings.append(model(batch).cpu())
    return torch.cat(embeddings, dim=0)


@torch.no_grad()
def build_class_prototypes_from_patch_bank(model, patch_bank, class_to_idx, config, title):
    device = config["device"]
    class_proto_dict = {}
    print(f"\n{title}...")

    for class_name in sorted(patch_bank.get_classes()):
        images = patch_bank.get_images(class_name)
        all_tensors = []
        for img_rec in images:
            all_tensors.extend(patch_bank.get_all_patch_tensors_from_image(img_rec))
        if not all_tensors:
            raise RuntimeError(f"No patch tensors found for class: {class_name}")

        emb = embed_tensors(model, all_tensors, device, batch_size=config["test_batch_size"])
        proto = F.normalize(emb.mean(dim=0), p=2, dim=0)
        class_proto_dict[class_to_idx[class_name]] = proto

        print(
            f"{class_name:35s} | "
            f"images: {len(images):3d} | patches used: {len(all_tensors):4d}"
        )

    prototypes = torch.stack(
        [class_proto_dict[idx] for idx in range(len(class_to_idx))],
        dim=0,
    )
    return prototypes


@torch.no_grad()
def test_image_level(model, test_patch_bank, prototypes, class_to_idx, idx_to_class, config):
    device = config["device"]
    model.eval()
    prototypes = F.normalize(prototypes.to(device), p=2, dim=1)

    image_rows, patch_rows = [], []
    print("\nTesting on all test images...")

    for class_name in sorted(test_patch_bank.get_classes()):
        true_idx = class_to_idx[class_name]
        images = test_patch_bank.get_images(class_name)

        for img_rec in tqdm(images, desc=f"Testing:{class_name}"):
            patch_tensors = test_patch_bank.get_all_patch_tensors_from_image(img_rec)
            emb = embed_tensors(model, patch_tensors, device, batch_size=config["test_batch_size"]).to(device)
            emb = F.normalize(emb, p=2, dim=1)

            logits = cosine_logits(emb, prototypes, scale=10.0)
            probs = F.softmax(logits, dim=1)

            patch_pred_indices = torch.argmax(probs, dim=1).cpu().numpy().tolist()
            patch_confidences = torch.max(probs, dim=1).values.cpu().numpy().tolist()

            avg_probs = probs.mean(dim=0)
            avg_prob_pred_idx = int(torch.argmax(avg_probs).item())
            avg_prob_conf = float(torch.max(avg_probs).item())

            majority_pred_idx = Counter(patch_pred_indices).most_common(1)[0][0]

            weighted_scores = defaultdict(float)
            for pred_idx, conf in zip(patch_pred_indices, patch_confidences):
                weighted_scores[pred_idx] += conf
            conf_weighted_pred_idx = max(weighted_scores.items(), key=lambda z: z[1])[0]

            image_rows.append({
                "image_path": img_rec["image_path"],
                "true_class_idx": int(true_idx),
                "true_class_name": class_name,
                "avg_prob_pred_idx": int(avg_prob_pred_idx),
                "avg_prob_pred_name": idx_to_class[int(avg_prob_pred_idx)],
                "avg_prob_confidence": float(avg_prob_conf),
                "majority_pred_idx": int(majority_pred_idx),
                "majority_pred_name": idx_to_class[int(majority_pred_idx)],
                "conf_weighted_pred_idx": int(conf_weighted_pred_idx),
                "conf_weighted_pred_name": idx_to_class[int(conf_weighted_pred_idx)],
                "num_patches": len(patch_tensors),
                "patch_predictions": [idx_to_class[x] for x in patch_pred_indices],
            })

            for patch_i, (pred_idx, conf) in enumerate(zip(patch_pred_indices, patch_confidences)):
                patch_rows.append({
                    "image_path": img_rec["image_path"],
                    "true_class_idx": int(true_idx),
                    "true_class_name": class_name,
                    "patch_idx": int(patch_i),
                    "pred_class_idx": int(pred_idx),
                    "pred_class_name": idx_to_class[int(pred_idx)],
                    "confidence": float(conf),
                })

    return pd.DataFrame(image_rows), pd.DataFrame(patch_rows)


# ============================================================
# REPORTING
# ============================================================

def save_confusion_matrix_png(cm, class_names, save_path, title):
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90)
    plt.yticks(tick_marks, class_names)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, str(cm[i, j]),
                horizontalalignment="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_results(image_df, patch_df, idx_to_class, config, train_info):
    output_dir = Path(config["output_dir"])

    y_true = image_df["true_class_idx"].values
    y_avg = image_df["avg_prob_pred_idx"].values
    y_majority = image_df["majority_pred_idx"].values
    y_weighted = image_df["conf_weighted_pred_idx"].values

    avg_acc = accuracy_score(y_true, y_avg)
    majority_acc = accuracy_score(y_true, y_majority)
    weighted_acc = accuracy_score(y_true, y_weighted)

    class_names = [idx_to_class[i] for i in sorted(idx_to_class.keys())]

    print("\n" + "=" * 100)
    print(f"FINAL IMAGE-LEVEL TEST RESULTS | {config['n_way']}WAY-{config['k_shot']}SHOT")
    print("=" * 100)
    print(f"Average probability voting accuracy : {avg_acc:.4f}")
    print(f"Majority voting accuracy            : {majority_acc:.4f}")
    print(f"Confidence-weighted voting accuracy : {weighted_acc:.4f}")
    print("=" * 100)

    report_text = classification_report(y_true, y_avg, target_names=class_names, digits=4)
    report_dict = classification_report(y_true, y_avg, target_names=class_names, digits=4, output_dict=True)

    print("\nClassification Report using Average Probability Voting:")
    print(report_text)

    cm = confusion_matrix(y_true, y_avg)

    image_csv = output_dir / "test_image_predictions.csv"
    patch_csv = output_dir / "test_patch_predictions.csv"
    report_txt = output_dir / "classification_report.txt"
    report_json = output_dir / "classification_report.json"
    cm_csv = output_dir / "confusion_matrix.csv"
    cm_png = output_dir / "confusion_matrix.png"
    summary_json = output_dir / "summary.json"

    image_df.to_csv(image_csv, index=False)
    patch_df.to_csv(patch_csv, index=False)
    with open(report_txt, "w") as f:
        f.write(report_text)
    save_json(report_dict, report_json)

    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(cm_csv)

    save_confusion_matrix_png(
        cm, class_names, cm_png,
        title=f"Few-Shot ProtoNet SCMI Confusion Matrix | {config['n_way']}way-{config['k_shot']}shot",
    )

    summary = {
        "setting": f"{config['n_way']}way_{config['k_shot']}shot",
        "n_way": int(config["n_way"]),
        "k_shot": int(config["k_shot"]),
        "q_query": int(config["q_query"]),
        "image_level_avg_probability_accuracy": float(avg_acc),
        "image_level_majority_accuracy": float(majority_acc),
        "image_level_confidence_weighted_accuracy": float(weighted_acc),
        "num_test_images": int(len(image_df)),
        "num_test_patches": int(len(patch_df)),
        "num_classes": int(len(class_names)),
        "class_names": class_names,
        "best_val_episodic_acc": float(train_info["best_val_episodic_acc"]),
        "best_episode": int(train_info["best_episode"]),
        "best_model_path": train_info["best_model_path"],
        "last_model_path": train_info["last_model_path"],
        "shared_patch_cache_dir": str(Path(config["output_root"]) / config["shared_cache_dir_name"]),
        "output_dir": str(output_dir),
        "config": config,
    }
    save_json(summary, summary_json)

    print("\nSaved outputs:")
    print(f"Image predictions      : {image_csv}")
    print(f"Patch predictions      : {patch_csv}")
    print(f"Classification report  : {report_txt}")
    print(f"Confusion matrix CSV   : {cm_csv}")
    print(f"Confusion matrix PNG   : {cm_png}")
    print(f"Summary                : {summary_json}")
    return summary


# ============================================================
# PREPARE DATA ONCE
# ============================================================

def prepare_data_and_patch_banks(config):
    print("\nLoading dataset paths...")
    train_class_to_images_all = list_class_images(config["train_dir"], config["img_extensions"])
    test_class_to_images = list_class_images(config["test_dir"], config["img_extensions"])

    selected_class_to_images = limit_train_images_per_class(
        class_to_images=train_class_to_images_all,
        max_images_per_class=config["max_train_images_per_class"],
        seed=config["seed"],
    )

    train_classes = sorted(selected_class_to_images.keys())
    test_classes = sorted(test_class_to_images.keys())
    common_classes = sorted(set(train_classes) & set(test_classes))
    if not common_classes:
        raise RuntimeError("No common classes found between train and test folders.")

    selected_class_to_images = {c: selected_class_to_images[c] for c in common_classes}
    test_class_to_images = {c: test_class_to_images[c] for c in common_classes}

    episodic_train_class_to_images, val_class_to_images = split_train_val_per_class(
        selected_class_to_images,
        val_images_per_class=config["val_images_per_class"],
        seed=config["seed"],
    )

    class_to_idx = {c: i for i, c in enumerate(common_classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    output_root = Path(config["output_root"])
    ensure_dir(output_root)

    print("\nFinal classes used:")
    split_summary_rows = []
    for idx, class_name in idx_to_class.items():
        num_selected = len(selected_class_to_images[class_name])
        num_ep_train = len(episodic_train_class_to_images[class_name])
        num_val = len(val_class_to_images[class_name])
        num_test = len(test_class_to_images[class_name])
        print(
            f"{idx:02d} | {class_name:35s} | "
            f"selected_train={num_selected:3d} | episodic_train={num_ep_train:3d} | "
            f"val={num_val:3d} | test={num_test:4d}"
        )
        if num_selected < config["max_train_images_per_class"]:
            print(f"     [WARNING] Class {class_name} has only {num_selected} selected train images.")
        split_summary_rows.append({
            "class_idx": idx,
            "class_name": class_name,
            "selected_train_images": num_selected,
            "episodic_train_images": num_ep_train,
            "validation_images": num_val,
            "test_images": num_test,
        })

    save_json(class_to_idx, output_root / "class_to_idx.json")
    save_json(idx_to_class, output_root / "idx_to_class.json")
    pd.DataFrame(split_summary_rows).to_csv(output_root / "split_summary.csv", index=False)

    if config["n_way"] > len(common_classes):
        raise ValueError(f"n_way={config['n_way']} > number of classes={len(common_classes)}")
    if config["val_n_way"] > len(common_classes):
        raise ValueError(f"val_n_way={config['val_n_way']} > number of classes={len(common_classes)}")

    print("\nBuilding/loading shared cached patch banks once...")

    return {
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "common_classes": common_classes,
        "episodic_train_class_to_images": episodic_train_class_to_images,
        "val_class_to_images": val_class_to_images,
        "selected_class_to_images": selected_class_to_images,
        "test_class_to_images": test_class_to_images,
        "episodic_train_patch_bank": PatchBank(
            episodic_train_class_to_images, config, "episodic_train",
        ),
        "val_patch_bank": PatchBank(
            val_class_to_images, config, "validation",
        ),
        "final_train_patch_bank": PatchBank(
            selected_class_to_images, config, "final_train_selected",
        ),
        "test_patch_bank": PatchBank(
            test_class_to_images, config, "test",
        ),
    }


# ============================================================
# SINGLE K-SHOT EXPERIMENT
# ============================================================

def run_single_kshot_experiment(base_config, prepared, k_shot):
    config = dict(base_config)
    config["k_shot"] = int(k_shot)
    config["output_dir"] = str(Path(config["output_root"]) / f"{config['n_way']}way_{k_shot}shot")

    set_seed(config["seed"] + int(k_shot))

    output_dir = Path(config["output_dir"])
    ensure_dir(output_dir)
    save_json(config, output_dir / "config.json")

    print("\n" + "#" * 100)
    print(f"RUNNING EXPERIMENT: {config['n_way']}WAY-{config['k_shot']}SHOT")
    print("#" * 100)
    print(f"Output dir      : {config['output_dir']}")
    print(f"Shared cache dir: {Path(config['output_root']) / config['shared_cache_dir_name']}")
    print(f"Episodes        : {config['episodes']}")
    print(f"Eval every      : {config['eval_every']}")
    print("#" * 100)

    for class_name, images in prepared["episodic_train_class_to_images"].items():
        if len(images) < config["k_shot"] + config["q_query"]:
            print(
                f"[WARNING] Episodic-train class {class_name} has {len(images)} images, "
                f"but k_shot + q_query = {config['k_shot'] + config['q_query']}. "
                f"Sampling with replacement will be used."
            )

    train_sampler = FewShotEpisodeSampler(
        patch_bank=prepared["episodic_train_patch_bank"],
        n_way=config["n_way"],
        k_shot=config["k_shot"],
        q_query=config["q_query"],
        use_augmentation=config["use_augmentation"],
    )
    val_sampler = FewShotEpisodeSampler(
        patch_bank=prepared["val_patch_bank"],
        n_way=config["val_n_way"],
        k_shot=config["val_k_shot"],
        q_query=config["val_q_query"],
        use_augmentation=False,
    )

    model = SCMIEmbeddingNet(embedding_dim=config["embedding_dim"])

    start_time = time.time()
    train_info = train_protonet(model, train_sampler, val_sampler, config)

    best_model_path = Path(train_info["best_model_path"])
    if not best_model_path.exists():
        raise FileNotFoundError(f"Best validation model not found: {best_model_path}")

    print(f"\nLoading best validation model from: {best_model_path}")
    checkpoint = torch.load(best_model_path, map_location=config["device"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(config["device"])
    print(
        f"Loaded checkpoint from episode {checkpoint.get('episode', 'NA')} "
        f"with best validation episodic accuracy = "
        f"{checkpoint.get('best_val_episodic_acc', 'NA')}"
    )

    if config["use_all_selected_for_final_prototypes"]:
        prototype_patch_bank = prepared["final_train_patch_bank"]
        proto_title = "Building final prototypes from all selected train images/class"
    else:
        prototype_patch_bank = prepared["episodic_train_patch_bank"]
        proto_title = "Building final prototypes from episodic-train images only"

    prototypes = build_class_prototypes_from_patch_bank(
        model=model,
        patch_bank=prototype_patch_bank,
        class_to_idx=prepared["class_to_idx"],
        config=config,
        title=proto_title,
    )

    image_df, patch_df = test_image_level(
        model=model,
        test_patch_bank=prepared["test_patch_bank"],
        prototypes=prototypes,
        class_to_idx=prepared["class_to_idx"],
        idx_to_class=prepared["idx_to_class"],
        config=config,
    )

    summary = evaluate_results(image_df, patch_df, prepared["idx_to_class"], config, train_info)
    summary["elapsed_minutes"] = float((time.time() - start_time) / 60.0)
    save_json(summary, output_dir / "summary.json")

    print("\n" + "=" * 100)
    print(f"DONE: {config['n_way']}WAY-{config['k_shot']}SHOT")
    print("=" * 100)
    print(f"Total time: {summary['elapsed_minutes']:.2f} minutes")
    print(f"Best validation model: {best_model_path}")
    print(f"Average-probability test accuracy: {summary['image_level_avg_probability_accuracy']:.4f}")
    print("=" * 100)
    return summary


# ============================================================
# CLI
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="SCMI few-shot ProtoNet trainer (config-driven).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c", type=str, default=None,
        help="Path to a YAML/JSON config file.",
    )
    parser.add_argument(
        "--override", "-o", action="append", default=[],
        help=(
            "Override a config key. Format: key=value. Values are parsed as "
            "Python literals when possible (so --override episodes=5000 sets an "
            "int, --override k_shot_list=[1,5] sets a list). May be repeated."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config, args.override)

    set_seed(config["seed"])

    output_root = Path(config["output_root"])
    ensure_dir(output_root)
    save_json(config, output_root / "base_config.json")

    print("=" * 100)
    print("SCMI Few-Shot ProtoNet Multi K-Shot Runner")
    print("=" * 100)
    print(f"Train dir                         : {config['train_dir']}")
    print(f"Test dir                          : {config['test_dir']}")
    print(f"Output root                       : {config['output_root']}")
    print(f"Device                            : {config['device']}")
    print(f"K-shot list                       : {config['k_shot_list']}")
    print(f"N-way                             : {config['n_way']}")
    print(f"Q-query                           : {config['q_query']}")
    print(f"Max selected train images/class   : {config['max_train_images_per_class']}")
    print(f"Validation images/class           : {config['val_images_per_class']}")
    print(f"Episodes / eval_every             : {config['episodes']} / {config['eval_every']}")
    print(f"Val N-way/K-shot/Q-query          : {config['val_n_way']} / {config['val_k_shot']} / {config['val_q_query']}")
    print(f"Patch size / stride               : {config['patch_size']} / {config['patch_stride']}")
    print(f"Top-K train / val / test patches  : {config['top_k_train_patches']} / {config['top_k_val_patches']} / {config['top_k_test_patches']}")
    print(f"Use shared patch cache            : {config['use_patch_cache']}")
    print(f"Rebuild patch cache               : {config['rebuild_patch_cache']}")
    print(f"Shared cache dir                  : {output_root / config['shared_cache_dir_name']}")
    print("=" * 100)

    total_start = time.time()
    prepared = prepare_data_and_patch_banks(config)

    all_summaries = [
        run_single_kshot_experiment(base_config=config, prepared=prepared, k_shot=k)
        for k in config["k_shot_list"]
    ]

    summary_rows = [{
        "setting": s["setting"],
        "n_way": s["n_way"],
        "k_shot": s["k_shot"],
        "q_query": s["q_query"],
        "best_val_episodic_acc": s["best_val_episodic_acc"],
        "best_episode": s["best_episode"],
        "image_level_avg_probability_accuracy": s["image_level_avg_probability_accuracy"],
        "image_level_majority_accuracy": s["image_level_majority_accuracy"],
        "image_level_confidence_weighted_accuracy": s["image_level_confidence_weighted_accuracy"],
        "num_test_images": s["num_test_images"],
        "num_test_patches": s["num_test_patches"],
        "elapsed_minutes": s["elapsed_minutes"],
        "output_dir": s["output_dir"],
        "best_model_path": s["best_model_path"],
    } for s in all_summaries]

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_root / "all_shots_summary.csv", index=False)
    save_json(all_summaries, output_root / "all_shots_summary.json")

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 100)
    print("ALL K-SHOT EXPERIMENTS COMPLETED")
    print("=" * 100)
    print(summary_df.to_string(index=False))
    print("=" * 100)
    print(f"Total time: {total_elapsed / 60:.2f} minutes")
    print(f"Combined CSV summary : {output_root / 'all_shots_summary.csv'}")
    print(f"Combined JSON summary: {output_root / 'all_shots_summary.json'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
