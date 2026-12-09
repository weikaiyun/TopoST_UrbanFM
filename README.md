# TopoST_UrbanFM

A minimal repository containing the models, data preparation, pretraining, and zero-shot forecasting workflows for two experiments:

| Experiment | Configuration | Input → Output |
|---|---|---|
| UrbanFM_OpenCity | `configs/UrbanFM_OpenCity.json` | One day → One day |
| TopoST_UrbanFM | `configs/TopoST_UrbanFM_24.json` | 12→12 |
| TopoST_UrbanFM | `configs/TopoST_UrbanFM_48.json` | 24→24 |

Within each experiment, all evaluation targets use the same checkpoint, data processing, and original metric definitions. The three configurations use seeds 12, 0, and 0, respectively.

## Installation

Use Python 3.11 on Linux with NVIDIA CUDA. Install a PyTorch 2.5.1 build compatible with your CUDA environment before installing the remaining dependencies. You can also use an existing environment with the required PyTorch version:

```bash
python -m pip install -r requirements.txt
python run.py --help
```

The models retain BF16 computation. `flash-attn` is optional; native PyTorch attention is used when it is unavailable. CPU execution is supported for small batch checks. Run all commands from the repository root.

## Data Preparation

### UrbanFM: Baidu Netdisk

[Download the dataset](https://pan.baidu.com/s/1HMC1o4soantWqDMlYHEDyA?pwd=1234). Access code: **1234**.

After downloading and extracting the archive, locate the `datasets` root containing:

```text
datasets/
├── metis_full_pretrain_datasets/   # 83 pretraining sources
└── metis_eval_datasets/            # 12 evaluation targets
```

Each dataset directory must contain `<name>_temporal.pkl`, `<name>_spatial.pkl`, `<name>_adjacency.npz`, `partition_16.json`, `index_16.pkl`, `mask_16.pkl`, and `core_index_16.pkl`. Use the prepared METIS data pools from the release, preserving their node order and cleaned observations.

```bash
python -m scripts.prepare_urbanfm --source /path/to/downloaded/datasets
# Add --eval-only to prepare evaluation data only.
```

The script validates the dataset list, graphs, and unique core ownership of every node, then creates symbolic links under this repository's `datasets/` directory. Temporal caches are stored in `datasets/.cache/`. Download the shared files using the Baidu Netdisk client; the preparation script reports any missing directories or files.

### OpenCity: Hugging Face

The data is available from [hkuds/OpenCity-dataset](https://huggingface.co/datasets/hkuds/OpenCity-dataset/tree/main).

```bash
python -m scripts.download_opencity
python -m scripts.prepare_opencity
```

The downloader pins Hugging Face revision `6fbaa4d` and retrieves only the files needed for the 20 pretraining sources and 6 evaluation targets. If you have already downloaded and extracted the data, run:

```bash
python -m scripts.prepare_opencity --raw-root /path/to/opencity/files
```

Preparation reads the selected CAD nodes and time ranges directly from `ca_his_raw_2020.h5`; other datasets are read from the released NPZ files. `assets/opencity_partitions.json` contains the fixed 16-node partitions and data fingerprints used by this experiment. The script verifies the complete temporal values, node order, and ownership of nodes for scoring. No coordinates or intermediate data from other repositories are required.

The prepared pools are written to `datasets/opencity_pretrain_datasets/` and `datasets/opencity_eval_datasets/`. Native sampling frequencies, missing observations, and zero values are preserved, without interpolation or downsampling.

## Pretraining

```bash
python run.py train UrbanFM_OpenCity --device cuda:0 --epochs 10 --output runs/opencity_train
python run.py train TopoST_UrbanFM_24 --device cuda:0 --epochs 10 --output runs/topost24_train
python run.py train TopoST_UrbanFM_48 --device cuda:0 --epochs 10 --output runs/topost48_train
```

Supported options include `--batch-size`, `--workers`, `--epochs`, `--seed`, and `--data-root`. The default batch size is 32 for OpenCity and 256 for TopoST. The output directory must not already exist, to avoid overwriting a previous run.

Each training run saves `best.pth` and checkpoints for individual epochs, such as `best_epochs/epoch_001.pth`. Epoch numbering starts at 1. The effective configuration is recorded in `manifest.json`, and training logs are written to `record.log`. The configurations retain the original early stopping behavior; if training stops early, checkpoints for subsequent epochs are not created.

## Evaluation

Pass the path to an existing checkpoint with `--checkpoint`:

```bash
python run.py eval UrbanFM_OpenCity --checkpoint /path/to/checkpoint.pth --device cuda:0 --batch-size 64
python run.py eval TopoST_UrbanFM_24 --checkpoint /path/to/checkpoint.pth --device cuda:0
python run.py eval TopoST_UrbanFM_48 --checkpoint /path/to/checkpoint.pth --device cuda:0
```

You can also evaluate a specific epoch from a new training run:

```bash
python run.py eval TopoST_UrbanFM_24 \
  --checkpoint runs/topost24_train/best_epochs/epoch_009.pth --device cuda:0
python run.py eval TopoST_UrbanFM_48 \
  --checkpoint runs/topost48_train/best_epochs/epoch_003.pth --device cuda:0
```

Use `--datasets` to select targets, for example `--datasets pems03_flow,metrla_speed`. All targets are evaluated when this option is omitted. The OpenCity target names are `CAD3,CAD5,PEMS07M,TrafficSH,CHI_TAXI,NYC_BIKE-3`.

The MAE, RMSE, and MAPE_percent values in `results.json` are computed by the current evaluation run. `manifest.json` records the checkpoint path and SHA-256 hash. Pretrained weights are runtime artifacts and are not included in the Git repository; obtain them separately or train your own.

## Repository Layout and Validation

```text
run.py               # Single entry point for training and evaluation
configs/             # Three fixed configurations
urbanfm/models/      # STFormer and TopoST/NAPL
urbanfm/data/        # Windows, partitions, topology, and Baseline Ratio
urbanfm/engine/      # Training and the two metric protocols
scripts/             # Data download and preparation
assets/              # Dataset lists and fixed OpenCity partitions
tests/               # Small-scale training/evaluation and data integrity checks
```

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```
