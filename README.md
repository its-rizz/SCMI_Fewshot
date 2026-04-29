# SCMI Few-Shot — Source Camera Model Identification with Prototypical Networks

Few-shot learning baseline for **Source Camera Model Identification (SCMI)**.
A Prototypical Network is trained over high-quality residual patches mined
from a small budget of training images per camera class, then used at test
time to classify whole images by aggregating per-patch predictions.

The whole pipeline (data selection, patch extraction & caching, episodic
training, validation-based checkpoint selection, image-level inference,
reporting) is driven by a single YAML config so that the same code reproduces
results across multiple SCMI datasets — the dataset paths, the per-class
image budget, and every training hyperparameter are values in the config.

## Highlights

- **One script, any SCMI dataset.** Point `train_dir` / `test_dir` at any
  `class_name/*.jpg` layout and the rest of the pipeline adapts.
- **Configurable few-shot budget.** `max_train_images_per_class` controls
  how many training images per class are used, and `k_shot_list` controls
  which support sizes are evaluated in a single sweep.
- **High-quality residual patches.** Patches are scored by a brightness /
  contrast quality metric, the top-K are kept per image, and the residual
  (`image - median_blur(image)`) is used as the network input — suppresses
  scene content while preserving camera traces.
- **Shared on-disk patch cache.** All K-shot runs that share `output_root`
  reuse the same cached patch tensors, so a 1/2/3/5/10-shot sweep only pays
  the patch-extraction cost once.
- **Prototypical Network with cosine logits.** A 5-block ConvNet emits L2-
  normalized 256-d embeddings; class prototypes are the L2-normalized mean
  of class-conditional embeddings and queries are scored by scaled cosine
  similarity.
- **Three image-level voting schemes.** Average-probability, majority,
  and confidence-weighted voting over a test image's patches; all three
  accuracies are reported per K-shot.

## Repository layout

```
SCMI_Fewshot/
├── train.py                      # entry point — config-driven trainer + tester
├── configs/
│   ├── default.yaml              # documented template; copy and edit
│   ├── socrates.yaml             # Socrates dataset, 10 imgs/class
│   ├── scmi30_iitrpr.yaml        # SCMI30-IITRPR, 15 imgs/class
│   ├── floreview.yaml            # FloreView, 15 imgs/class
│   └── vision35.yaml             # Vision-35, sweep 10/15/20 imgs/class
├── scripts/
│   └── run_all_datasets.sh       # reproduces every dataset sweep
├── requirements.txt
├── LICENSE                       # MIT
└── README.md
```

## Installation

```bash
git clone https://github.com/its-rizz/SCMI_Fewshot.git
cd SCMI_Fewshot

python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
```

If pip's default `torch` wheel does not match your CUDA toolkit, install the
right build from the [PyTorch installation matrix](https://pytorch.org/get-started/locally/)
*before* running `pip install -r requirements.txt`. Everything else is plain
Python.

## Dataset layout

The trainer expects a per-class folder layout. Class names that appear in
*both* `train_dir` and `test_dir` define the label set; extra classes on
either side are dropped.

```
<train_dir>/
    Apple_iPhone6/        IMG_0001.jpg  IMG_0002.jpg  ...
    Canon_EOS70D/         _MG_3001.jpg  _MG_3002.jpg  ...
    Samsung_GalaxyS9/     20240101_001.jpg  ...
    ...

<test_dir>/
    Apple_iPhone6/        ...
    Canon_EOS70D/         ...
    Samsung_GalaxyS9/     ...
    ...
```

Supported extensions are configurable (`img_extensions`) but default to
`.jpg .jpeg .png .bmp .tif .tiff`.

## Quickstart

1. Copy the documented template and fill in your dataset paths:

   ```bash
   cp configs/default.yaml configs/my_dataset.yaml
   ```

   Edit `configs/my_dataset.yaml`:

   ```yaml
   train_dir: /data/MyDataset/train
   test_dir:  /data/MyDataset/test
   output_root: ./runs/my_dataset
   max_train_images_per_class: 10
   k_shot_list: [1, 2, 3, 5, 10]
   episodes: 3000
   ```

2. Run the full K-shot sweep:

   ```bash
   python train.py --config configs/my_dataset.yaml
   ```

3. Inspect the results under `output_root`:

   ```
   runs/my_dataset/
       all_shots_summary.csv          # one row per K-shot — headline metrics
       all_shots_summary.json
       base_config.json               # exact resolved config
       class_to_idx.json
       idx_to_class.json
       split_summary.csv              # per-class counts (train/val/test)
       shared_patch_cache/            # reused across K-shot runs
       5way_1shot/
           best_protonet_by_val.pth   # best checkpoint by val episodic acc
           last_protonet.pth
           training_history.json
           classification_report.txt / .json
           confusion_matrix.csv / .png
           test_image_predictions.csv
           test_patch_predictions.csv
           summary.json               # full per-K-shot summary
       5way_2shot/   ...
       5way_3shot/   ...
       5way_5shot/   ...
       5way_10shot/  ...
   ```

## Configuration

Every knob is a YAML key. The full schema with comments lives in
[`configs/default.yaml`](configs/default.yaml); the most important groups
are summarized below.

### Required

| Key | Description |
| --- | --- |
| `train_dir` | Root containing `<class>/*.jpg` for training. |
| `test_dir`  | Root containing `<class>/*.jpg` for evaluation. |

### Few-shot setup

| Key | Default | Description |
| --- | --- | --- |
| `n_way` | `5` | Classes per episode. |
| `q_query` | `10` | Query samples per class per episode. |
| `k_shot_list` | `[1,2,3,5,10]` | Support sizes — one full training run per K. |

### Training-data budget

| Key | Default | Description |
| --- | --- | --- |
| `max_train_images_per_class` | `10` | Cap on training images per class — the "few" of few-shot. |
| `val_images_per_class` | `4` | Held-out images per class for episodic validation. |

### Patch extraction

| Key | Default | Description |
| --- | --- | --- |
| `patch_size` | `224` | Square patch side. |
| `patch_stride` | `112` | Stride for the candidate-patch grid. |
| `top_k_train_patches` / `top_k_val_patches` / `top_k_test_patches` | `10` each | Top-K quality patches retained per image, per split. |
| `quality_alpha` / `quality_beta` / `quality_gamma` | `0.7` / `4.0` / `ln(0.01)` | Patch-quality scoring constants. |

### Optimization

| Key | Default | Description |
| --- | --- | --- |
| `episodes` | `3000` | Total training episodes. |
| `eval_every` | `250` | Validate (and possibly save best) every N episodes. |
| `lr` / `weight_decay` | `1e-4` / `1e-4` | AdamW settings. |
| `embedding_dim` | `256` | Final L2-normalized embedding dimension. |
| `grad_clip_norm` | `5.0` | Set to `0` or `null` to disable. |
| `val_n_way` / `val_k_shot` / `val_q_query` / `val_episodes` | `5 / 2 / 2 / 200` | Episodic validation setup (independent of training K-shot). |

### Caching, augmentation, testing, prototypes

See `configs/default.yaml` for the rest (`use_patch_cache`,
`rebuild_patch_cache`, `use_augmentation`, `aug_*`, `test_batch_size`,
`use_all_selected_for_final_prototypes`, ...).

### CLI overrides

Any config value can be overridden on the command line without editing the
YAML file. Use `--override key=value` (or the short form `-o key=value`),
repeated as needed. Values are parsed as Python literals where possible:

```bash
python train.py -c configs/default.yaml \
    -o train_dir=/data/MyDS/train \
    -o test_dir=/data/MyDS/test \
    -o max_train_images_per_class=15 \
    -o k_shot_list=[1,5,10] \
    -o episodes=5000 \
    -o use_augmentation=False
```

This makes single-knob sweeps painless without a config explosion.

## Reproducing the dataset sweeps

The provided configs reproduce the runs that produced `summary.json`s and
checkpoints under each dataset's `runs/` directory:

```bash
# Socrates @ 10 imgs/class
python train.py --config configs/socrates.yaml

# SCMI30-IITRPR @ 15 imgs/class
python train.py --config configs/scmi30_iitrpr.yaml

# FloreView @ 15 imgs/class
python train.py --config configs/floreview.yaml

# Vision-35 @ 10 / 15 / 20 imgs/class (run three times)
python train.py -c configs/vision35.yaml \
    -o max_train_images_per_class=10 \
    -o output_root=./runs/vision35_10img
python train.py -c configs/vision35.yaml \
    -o max_train_images_per_class=15 \
    -o output_root=./runs/vision35_15img
python train.py -c configs/vision35.yaml \
    -o max_train_images_per_class=20 \
    -o output_root=./runs/vision35_20img
```

Or run all of them sequentially via:

```bash
bash scripts/run_all_datasets.sh
```

Logs are written to `logs/<tag>_<timestamp>.log`.

## What the trainer actually does

1. **Selects a per-class training subset** of size `max_train_images_per_class`
   from `train_dir`. This is the "few" budget; everything else is derived from it.
2. **Splits** that subset into an episodic-train / validation set
   (`val_images_per_class` images per class for validation).
3. **Builds (or loads from `shared_patch_cache/`) high-quality residual
   patches** for episodic-train / val / final-train / test:
   - Slides a `patch_size × patch_size` window with stride `patch_stride`.
   - Scores each patch with `Q = 1/3 sum_c [ alpha*beta*(mu - mu^2)
     + (1 - alpha)*(1 - exp(gamma * sigma)) ]` over the three RGB channels.
   - Keeps the `top_k_*_patches` highest-scoring patches per image.
   - Replaces each patch with its median residual
     (`image - cv2.medianBlur(image, 3)`), clipped to ±30 and normalized to ±1.
4. **Trains a 5-block ConvNet** (`SCMIEmbeddingNet`) episodically:
   - Each episode: sample `n_way` classes; `k_shot` support + `q_query`
     query images per class; one residual patch per image (with optional
     augmentation).
   - Class prototypes = L2-normalized mean of support embeddings.
   - Logits = `10 * cos(query_emb, prototypes)`; cross-entropy loss.
   - AdamW + cosine LR schedule; gradient clipping at `grad_clip_norm`.
   - Every `eval_every` episodes, run `val_episodes` validation episodes
     and save the checkpoint if val accuracy improves.
5. **Reloads the best-by-val checkpoint** and rebuilds final per-class
   prototypes — by default from *all* selected training images (set
   `use_all_selected_for_final_prototypes: false` to use only the
   episodic-train half).
6. **Tests image-by-image.** For each test image, every retained patch
   gets a softmax distribution over the closed class set. The image-level
   prediction is then aggregated three ways and reported separately:
   - **Average probability**: argmax over the mean softmax across patches.
   - **Majority**: most common per-patch argmax.
   - **Confidence-weighted**: argmax over per-class sum of confidences.

## Outputs

Per K-shot run directory (e.g. `runs/my_dataset/5way_5shot/`):

| File | What's in it |
| --- | --- |
| `summary.json` | All headline metrics + the resolved config + paths. |
| `best_protonet_by_val.pth` | Best-by-validation checkpoint (state dict + config + episode). |
| `last_protonet.pth` | Final-episode checkpoint. |
| `training_history.json` | Per-`eval_every` train/val loss & accuracy. |
| `classification_report.{txt,json}` | sklearn classification report (avg-prob voting). |
| `confusion_matrix.csv` / `.png` | Confusion matrix and a labeled heatmap. |
| `test_image_predictions.csv` | One row per test image with all three votes + per-patch predictions. |
| `test_patch_predictions.csv` | One row per (image, patch). |
| `config.json` | Exact config used for this K-shot run. |

`output_root/` also gets `all_shots_summary.csv` / `.json`, `base_config.json`,
`class_to_idx.json`, `idx_to_class.json`, `split_summary.csv`, and the shared
`shared_patch_cache/` directory.

## Tips

- **Reuse `output_root` across runs.** The patch cache key is derived from
  image paths + patch settings, so re-running with a different `k_shot_list`
  or `episodes` reuses the same cache automatically.
- **Force a cache rebuild** by setting `rebuild_patch_cache: true` (or
  `--override rebuild_patch_cache=True`) — useful if the source images change.
- **Disable augmentation** for ablations with
  `--override use_augmentation=False`.
- **Smaller `n_way`** is fine for tiny datasets; just keep
  `n_way <= number_of_common_classes`.

## License

[MIT](LICENSE).
