# NarraSense: Character-Centric Film Understanding via Mamba-Based Tracking and Narrative Saliency Modeling

[![IEEE Access](https://img.shields.io/badge/IEEE%20Access-2026-blue)](https://doi.org/10.1109/ACCESS.2026.0000000)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

Official implementation of the paper:

> **NarraSense: Character-Centric Film Understanding via Mamba-Based Tracking and Narrative Saliency Modeling**  
> Qi-Ming Liu, Fang-Rong Cao, Ying-Jie Li, Ruo-Lei Deng  
> *IEEE Access*, 2026

## Overview

NarraSense is an end-to-end framework for automatic character-centric film video understanding. It jointly solves:
- **Character detection** via a Narrative-Aware Detection Module (FIB + QCE + ASCG)
- **Multi-object tracking** via the Motion Mamba Tracker (MM-Tracker)
- **Scene segmentation** via an Entangled-Clue mechanism with graph neural networks
- **Narrative centrality estimation** via a learnable multi-dimensional scoring model

![Architecture](assets/architecture.png)

## Results on MovieNet

| Task | Metric | Score |
|------|--------|-------|
| Character Detection | AP | 45.7% |
| Character Tracking | MOTA | 59.8% |
| Scene Segmentation | AP | 56.3% |
| Narrative Centrality | Spearman's ρ | 0.718 |

## Installation

```bash
git clone https://github.com/QimingLiu-k/NarraSense.git
cd NarraSense
pip install -r requirements.txt
```

### Requirements
- Python >= 3.8
- PyTorch >= 2.0
- CUDA >= 11.7 (recommended: 12.x)
- 4× NVIDIA A100 GPUs (training); 1× A100 (inference)

## Dataset

We use the [MovieNet](https://movienet.github.io/) dataset. Download and organize as follows:

```
data/
└── movienet/
    ├── frames/          # Extracted movie frames
    ├── annotations/
    │   ├── character/   # Bounding box annotations
    │   ├── scene/       # Scene boundary annotations
    │   └── cast/        # IMDb cast order rankings
    └── splits/
        ├── train.txt
        ├── val.txt
        └── test.txt
```

## Training

```bash
# Single-node, 4 GPUs
python -m torch.distributed.launch --nproc_per_node=4 train.py \
    --config configs/default.yaml \
    --output_dir output/narrasense_swin_t
```

## Evaluation

```bash
python evaluate.py \
    --config configs/default.yaml \
    --checkpoint output/narrasense_swin_t/checkpoint_best.pth \
    --split test
```

## Inference

```bash
python inference.py \
    --video path/to/movie.mp4 \
    --checkpoint output/narrasense_swin_t/checkpoint_best.pth \
    --output_dir results/
```

## Model Zoo

Pre-trained models will be released upon paper acceptance.

| Backbone | AP | MOTA | ρ | FPS | Download |
|----------|----|------|---|-----|----------|
| ResNet-50 | 42.3 | 56.1 | 0.672 | 15.8 | Coming soon |
| ResNet-101 | 43.8 | 57.5 | 0.691 | 13.1 | Coming soon |
| Swin-T | 45.7 | 59.8 | 0.718 | 12.3 | Coming soon |

## Citation

```bibtex
@article{liu2026narrasense,
  title={NarraSense: Character-Centric Film Understanding via Mamba-Based Tracking and Narrative Saliency Modeling},
  author={Liu, Qi-Ming and Cao, Fang-Rong and Li, Ying-Jie and Deng, Ruo-Lei},
  journal={IEEE Access},
  year={2026},
  publisher={IEEE},
  doi={10.1109/ACCESS.2026.0000000}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgment

We thank the [MovieNet](https://movienet.github.io/) team for providing the dataset.
