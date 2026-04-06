# SFSCDNet: Spatial Flow-based Semantic Change Detection Network

## Overview

SFSCDNet is a deep learning model for semantic change detection in bi-temporal satellite images. It can detect, localize, and classify land-cover changes between two time periods with high accuracy.

## Features

- **Dual-Encoder Architecture**: Siamese network for feature extraction from bi-temporal images
- **Triple-Decoder Structure**: Two semantic decoders and one binary change decoder
- **Attention Mechanisms**: Spatial and channel attention for better feature fusion
- **Differentiable Binarization**: Adaptive thresholding for precise change detection
- **Multi-task Learning**: Jointly optimizes semantic segmentation and change detection

## Requirements

- Python 3.8+
- PyTorch 1.9.0+
- torchvision 0.10.0+
- NVIDIA GPU with CUDA (recommended for training)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/FATHIMA-ROSHINI/SFSCDNet-PRJ.git
   cd SFSCDNet-PRJ
   ```

2. Create and activate a conda environment:
   ```bash
   conda create -n sfscdnet python=3.8
   conda activate sfscdnet
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Preparation

### Option 1: SECOND Dataset (Recommended)
Download the SECOND dataset from the official source and organize it:

```
data/
└── SECOND/
    ├── train/
    │   ├── A/               # Time 1 images
    │   ├── B/               # Time 2 images
    │   ├── label_A/         # Semantic labels for time 1
    │   ├── label_B/         # Semantic labels for time 2
    │   └── change/          # Binary change maps
    ├── val/                 # Same structure as train
    └── test/                # Same structure as train
```

### Option 2: Custom Dataset
Create your own dataset in the same format:
- Images: RGB PNG/JPEG files (512x512 recommended)
- Labels: Class indices (0, 1, 2, ... for multi-class)
- Change maps: Binary masks (0 = no change, 1 = change)

## Training

To train the model with default settings:

```bash
python train.py --config configs/train_config.yaml
```

### Training Options

- `--config`: Path to the configuration file (default: `configs/train_config.yaml`)
- `--resume`: Path to a checkpoint to resume from (optional)

### Custom Training Example

```python
# Edit configs/train_config.yaml to customize:
# - Batch size, learning rate
# - Number of epochs
# - GPU settings
# - Data paths
```

### Expected Training Time
- GPU (NVIDIA RTX 3080+): ~2-4 hours for 100 epochs
- CPU: ~10-20 hours (not recommended)

## Evaluation

To evaluate a trained model on the test set:

```bash
python evaluate.py --config configs/train_config.yaml --checkpoint path/to/checkpoint.pth
```

### Expected Results on SECOND Dataset

| Metric | Value |
|--------|-------|
| Overall Accuracy (OA) | 86.7% |
| Mean IoU (mIoU) | 72.3% |
| F1 Score (Change) | 68.5% |
| Separated Kappa (SeK) | 24.1% |

## Inference

To run inference on new image pairs:

```bash
python inference.py \
    --checkpoint path/to/checkpoint.pth \
    --image1 path/to/time1_image.png \
    --image2 path/to/time2_image.png \
    --output_dir output/
```

### Python API Usage

```python
import torch
from src.model import SFSCDNet

# Load model
model = SFSCDNet(in_channels=3, num_classes=5)
checkpoint = torch.load('best_model.pth')
model.load_state_dict(checkpoint['state_dict'])
model.eval()

# Run inference
with torch.no_grad():
    pred_sem1, pred_sem2, pred_change = model(img1, img2)
```

## Model Architecture

SFSCDNet consists of:

1. **Dual Encoder**: Shared-weight Siamese network for feature extraction
2. **Attention Fusion Module**: Combines features from both time steps
   - ChannelAttention: Focus on important feature channels
   - SpatialAttention: Focus on important spatial locations
   - CCAFB: Cascaded Convolutional Attention Fusion Block
3. **Triple Decoder**:
   - Two semantic decoders for land-cover classification
   - One binary decoder for change detection
4. **Differentiable Binarization**: For precise change map generation

## Project Structure

```
SFSCDNet-PRJ/
├── configs/
│   └── train_config.yaml         # Training configuration
├── src/
│   ├── model.py                  # SFSCDNet model architecture
│   ├── dataset.py                # Data loading and preprocessing
│   ├── losses.py                 # Custom loss functions
│   ├── metrics.py                # Evaluation metrics
│   ├── visualize.py              # Visualization utilities
│   └── prepare_data.py          # Data preparation script
├── train.py                      # Training script
├── evaluate.py                   # Evaluation script
├── inference.py                  # Inference script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## License

This project is licensed under the MIT License.

## Acknowledgments

- SECOND dataset authors for providing benchmark data
- Code structure inspired by [mmsegmentation](https://github.com/open-mmlab/mmsegmentation)

## Contact

For questions or issues, please open a GitHub issue or contact: rxzrosh@gmail.com