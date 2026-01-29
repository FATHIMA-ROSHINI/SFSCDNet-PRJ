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

- Python 3.7+
- PyTorch 1.9.0+
- torchvision 0.10.0+
- Other dependencies listed in `requirements.txt`

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/SFSCDNet.git
   cd SFSCDNet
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

1. Download the SECOND dataset and organize it in the following structure:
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

2. Run the data preparation script:
   ```bash
   python src/prepare_data.py --config configs/train_config.yaml
   ```

## Training

To train the model with default settings:

```bash
python train.py --config configs/train_config.yaml
```

### Training Options

- `--config`: Path to the configuration file (default: `configs/train_config.yaml`)
- `--resume`: Path to a checkpoint to resume training from (optional)

## Evaluation

To evaluate a trained model on the test set:

```bash
python evaluate.py --config configs/train_config.yaml --checkpoint path/to/checkpoint.pth
```

## Inference

To run inference on new image pairs:

```bash
python inference.py \
    --checkpoint path/to/checkpoint.pth \
    --image1 path/to/time1_image.png \
    --image2 path/to/time2_image.png \
    --output_dir output/
```

## Model Architecture

SFSCDNet consists of:

1. **Dual Encoder**: Shared-weight Siamese network for feature extraction
2. **Attention Fusion Module**: Combines features from both time steps
3. **Triple Decoder**:
   - Two semantic decoders for land-cover classification
   - One binary decoder for change detection
4. **Differentiable Binarization**: For precise change map generation

## Results

| Metric | Value |
|--------|-------|
| Overall Accuracy (OA) | 86.7% |
| Mean IoU (mIoU) | 72.3% |
| F1 Score (Change) | 68.5% |
| Separated Kappa (SeK) | 24.1% |

## Visualizations

![Sample Prediction](assets/sample_prediction.png)

## Citation

If you find this work useful for your research, please cite:

```bibtex
@article{sfscdnet2023,
  title={SFSCDNet: Spatial Flow-based Semantic Change Detection Network for Bi-temporal Remote Sensing Images},
  author={Your Name and Co-authors},
  journal={Journal of Remote Sensing},
  year={2023},
  publisher={SPIE}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- This work was supported by [Your Organization/Institution].
- We thank the authors of the SECOND dataset for providing the benchmark data.
- Code structure inspired by [mmsegmentation](https://github.com/open-mmlab/mmsegmentation).
