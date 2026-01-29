import os
import torch
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm

from src.model import SFSCDNet
from src.dataset import get_dataloaders
from src.metrics import compute_metrics, print_metrics

def evaluate_model(config_path, checkpoint_path):
    """Evaluate a trained model on the test set."""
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
    
    # Get test dataloader
    _, _, test_loader = get_dataloaders(config)
    
    if test_loader is None:
        print("No test dataset found!")
        return
    
    # Initialize metrics
    metrics = {
        'sem1_metrics': {'confusion': None},
        'sem2_metrics': {'confusion': None},
        'change_metrics': {'confusion': None}
    }
    
    num_classes = config['model']['num_classes']
    
    # Evaluate
    print("Evaluating on test set...")
    with torch.no_grad():
        for img1, img2, sem1, sem2, change in tqdm(test_loader):
            # Move data to device
            img1, img2 = img1.to(device), img2.to(device)
            sem1, sem2 = sem1.to(device), sem2.to(device)
            change = change.to(device)
            
            # Forward pass
            pred_sem1, pred_sem2, pred_change = model(img1, img2)
            
            # Compute metrics for this batch
            batch_metrics = compute_metrics(
                pred_sem1, pred_sem2, pred_change,
                sem1, sem2, change,
                num_classes=num_classes
            )
            
            # Initialize confusion matrices if needed
            if metrics['sem1_metrics']['confusion'] is None:
                metrics['sem1_metrics']['confusion'] = batch_metrics['sem1_metrics']['confusion']
                metrics['sem2_metrics']['confusion'] = batch_metrics['sem2_metrics']['confusion']
                metrics['change_metrics']['confusion'] = batch_metrics['change_metrics']['confusion']
            else:
                # Accumulate metrics
                metrics['sem1_metrics']['confusion'] += batch_metrics['sem1_metrics']['confusion']
                metrics['sem2_metrics']['confusion'] += batch_metrics['sem2_metrics']['confusion']
                metrics['change_metrics']['confusion'] += batch_metrics['change_metrics']['confusion']
    
    # Calculate final metrics
    import numpy as np
    eps = 1e-6
    
    # Calculate metrics for semantic segmentation
    for sem_key in ['sem1_metrics', 'sem2_metrics']:
        conf = metrics[sem_key]['confusion']
        tp = np.diag(conf)
        fp = conf.sum(axis=0) - tp
        fn = conf.sum(axis=1) - tp
        
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * (precision * recall) / (precision + recall + eps)
        iou = tp / (tp + fp + fn + eps)
        
        metrics[sem_key]['precision'] = precision
        metrics[sem_key]['recall'] = recall
        metrics[sem_key]['f1'] = f1
        metrics[sem_key]['iou'] = iou
        metrics[sem_key]['mIoU'] = np.nanmean(iou)
        metrics[sem_key]['mean_f1'] = np.nanmean(f1)
    
    # Calculate metrics for change detection
    conf = metrics['change_metrics']['confusion']
    tn, fp, fn, tp = conf.ravel()
    
    metrics['change_metrics'].update({
        'accuracy': (tp + tn) / (tp + tn + fp + fn + eps),
        'precision': tp / (tp + fp + eps),
        'recall': tp / (tp + fn + eps),
        'f1': 2 * tp / (2 * tp + fp + fn + eps),
        'iou': tp / (tp + fp + fn + eps),
        'false_alarm_rate': fp / (fp + tn + eps)
    })
    
    # Calculate Separated Kappa (SeK)
    OA = metrics['change_metrics']['accuracy']
    p0 = (tp + fn) * (tp + fp) / ((tp + tn + fp + fn) ** 2)
    p1 = (fp + tn) * (fn + tn) / ((tp + tn + fp + fn) ** 2)
    EA = p0 + p1
    metrics['change_metrics']['sek'] = (OA - EA) / (1 - EA + eps) if EA < 1 else 0
    
    # Print results
    print("\n" + "="*60)
    print("TEST SET EVALUATION RESULTS")
    print("="*60)
    print_metrics(metrics, class_names=config['logging'].get('class_names'))
    
    # Save results
    results_dir = Path(config['paths']['results'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = results_dir / 'evaluation_results.txt'
    with open(results_file, 'w') as f:
        f.write("TEST SET EVALUATION RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"mIoU (T1): {metrics['sem1_metrics']['mIoU']:.4f}\n")
        f.write(f"mIoU (T2): {metrics['sem2_metrics']['mIoU']:.4f}\n")
        f.write(f"Change Detection Accuracy: {metrics['change_metrics']['accuracy']:.4f}\n")
        f.write(f"Change Detection F1: {metrics['change_metrics']['f1']:.4f}\n")
        f.write(f"Separated Kappa (SeK): {metrics['change_metrics']['sek']:.4f}\n")
    
    print(f"\nResults saved to {results_file}")

def main():
    parser = argparse.ArgumentParser(description='Evaluate SFSCDNet model')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file')
    args = parser.parse_args()
    
    evaluate_model(args.config, args.checkpoint)

if __name__ == '__main__':
    main()
