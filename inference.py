import os
import torch
import yaml
import argparse
import numpy as np
from PIL import Image
from pathlib import Path
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.model import SFSCDNet
from src.visualize import visualize_sample

def load_image(image_path):
    """Load and preprocess an image."""
    image = Image.open(image_path).convert('RGB')
    image = np.array(image)
    
    # Normalize
    transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), 
                   std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    transformed = transform(image=image)
    return transformed['image'].unsqueeze(0)  # Add batch dimension

def run_inference(config_path, checkpoint_path, image1_path, image2_path, output_dir):
    """Run inference on a pair of images."""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set up device
    device = torch.device(f"cuda:{config['system']['gpu']}" 
                         if torch.cuda.is_available() and config['system']['gpu'] >= 0 
                         else "cpu")
    
    print(f"Using device: {device}")
    
    # Load model
    model = SFSCDNet(
        in_channels=config['model']['in_channels'],
        num_classes=config['model']['num_classes']
    ).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    
    print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Load images
    print(f"Loading images...")
    print(f"  Image 1: {image1_path}")
    print(f"  Image 2: {image2_path}")
    
    img1 = load_image(image1_path).to(device)
    img2 = load_image(image2_path).to(device)
    
    # Run inference
    print("Running inference...")
    with torch.no_grad():
        pred_sem1, pred_sem2, pred_change = model(img1, img2)
    
    # Convert predictions to numpy
    pred_sem1_np = torch.argmax(pred_sem1, dim=1).cpu().numpy()[0]
    pred_sem2_np = torch.argmax(pred_sem2, dim=1).cpu().numpy()[0]
    pred_change_np = (pred_change > 0.5).cpu().numpy()[0, 0]
    
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save predictions
    print(f"Saving predictions to {output_dir}")
    
    # Save semantic predictions
    sem1_img = Image.fromarray(pred_sem1_np.astype(np.uint8))
    sem1_img.save(output_dir / 'predicted_semantics_t1.png')
    
    sem2_img = Image.fromarray(pred_sem2_np.astype(np.uint8))
    sem2_img.save(output_dir / 'predicted_semantics_t2.png')
    
    # Save change map
    change_img = Image.fromarray((pred_change_np * 255).astype(np.uint8))
    change_img.save(output_dir / 'predicted_change.png')
    
    # Create visualization
    print("Creating visualization...")
    img1_np = img1.cpu().numpy()[0]
    img2_np = img2.cpu().numpy()[0]
    
    fig = visualize_sample(
        img1_np, img2_np,
        None, None, None,  # No ground truth available
        pred_sem1[0].cpu(), pred_sem2[0].cpu(), pred_change[0].cpu(),
        class_names=config['logging'].get('class_names')
    )
    
    fig.savefig(output_dir / 'visualization.png', bbox_inches='tight', dpi=150)
    
    print("Inference complete!")
    print(f"Results saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Run inference with SFSCDNet')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file')
    parser.add_argument('--image1', type=str, required=True,
                        help='Path to time 1 image')
    parser.add_argument('--image2', type=str, required=True,
                        help='Path to time 2 image')
    parser.add_argument('--output_dir', type=str, default='output/',
                        help='Output directory for predictions')
    args = parser.parse_args()
    
    run_inference(
        args.config,
        args.checkpoint,
        args.image1,
        args.image2,
        args.output_dir
    )

if __name__ == '__main__':
    main()
