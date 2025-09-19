# Triple-Attention Energy Map + GA-based Seam Carving

This repository provides a **reference implementation** for a hybrid seam carving pipeline that combines
a **triple-attention encoder–decoder** (energy map prediction) with a **Genetic Algorithm (GA)** for global seam optimization.

## Highlights
- Spatial + Channel + Directional attention in a U-Net–style encoder–decoder.
- GA-based seam search to avoid local minima of greedy methods.
- Clean API, configs, dataset loaders (UCID/BOSSBase/BOWS2), and reproducible scripts.
- Unit tests for key components.

## Quickstart
```bash
conda env create -f environment.yml
conda activate seamcarve-ga-attn
python tools/prepare_ucid.py      # or prepare_bossbase.py / prepare_bows2.py (place raw data under raw/)
python train.py --config configs/default.yaml
python infer.py --input samples/example.jpg --target_h 256 --ckpt checkpoints/taenet.pt
```

## Structure
- `seamcarve/`: model, loss, GA, seam ops, viz utilities
- `datasets/`: PyTorch datasets (UCID, BOSSBase, BOWS2)
- `tools/`: dataset preparation scripts
- `configs/`: YAML configs for model, GA, and datasets
- `train.py`, `eval.py`, `infer.py`: training, evaluation, inference
- `tests/`: unit tests
- `scripts/`: reproduction helpers
- `docs/`: additional notes

See `docs/OVERVIEW.md` for a system diagram and data flow.

## 📚 Reproducibility Guide (Quick Start)

### Setup
```bash
pip install -r requirements.txt
```

### Training (with proxy energy target)
This uses an edge-based proxy target (Sobel magnitude) so the model learns a meaningful energy map without GT labels.
```bash
python train.py --config configs/default.yaml
```

### Inference on a single image
```bash
python infer.py --config configs/default.yaml --image samples/example.jpg --target_h 220
# -> saves resized.png
```

### Dataset Evaluation (SSIM/PSNR)
Evaluates our seam-carving output against a bicubic-resized baseline of the same target size, and writes a CSV.
```bash
python eval_dataset.py --config configs/default.yaml --data_root data/UCID --target_h 220 --csv ucid_results.csv
```

