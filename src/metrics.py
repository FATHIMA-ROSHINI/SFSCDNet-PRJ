import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix

def compute_metrics(pred_sem1, pred_sem2, pred_change, 
                   target_sem1, target_sem2, target_change, 
                   num_classes=7):
    """
    Compute evaluation metrics for semantic change detection.
    
    Args:
        pred_sem1: Predicted semantic map for time step 1 (B x C x H x W)
        pred_sem2: Predicted semantic map for time step 2 (B x C x H x W)
        pred_change: Predicted change map (B x 1 x H x W)
        target_sem1: Ground truth semantic map for time step 1 (B x H x W)
        target_sem2: Ground truth semantic map for time step 2 (B x H x W)
        target_change: Ground truth change map (B x 1 x H x W)
        num_classes: Number of semantic classes
        
    Returns:
        Dictionary containing various evaluation metrics
    """
    batch_size = pred_sem1.size(0)
    
    # Convert predictions to class indices
    pred_sem1 = torch.argmax(pred_sem1, dim=1)  # B x H x W
    pred_sem2 = torch.argmax(pred_sem2, dim=1)  # B x H x W
    pred_change = (pred_change > 0.5).long().squeeze(1)  # B x H x W
    
    # Initialize metrics
    metrics = {
        'sem1_metrics': {'confusion': np.zeros((num_classes, num_classes))},
        'sem2_metrics': {'confusion': np.zeros((num_classes, num_classes))},
        'change_metrics': {'confusion': np.zeros((2, 2))}
    }
    
    for i in range(batch_size):
        # Flatten predictions and targets
        sem1_pred_flat = pred_sem1[i].cpu().numpy().flatten()
        sem2_pred_flat = pred_sem2[i].cpu().numpy().flatten()
        change_pred_flat = pred_change[i].cpu().numpy().flatten()
        
        sem1_target_flat = target_sem1[i].cpu().numpy().flatten()
        sem2_target_flat = target_sem2[i].cpu().numpy().flatten()
        change_target_flat = target_change[i].cpu().numpy().flatten()
        if len(change_target_flat.shape) > 0 and change_target_flat.shape[0] > 0:
            change_target_flat = change_target_flat.flatten()
        
        # Update confusion matrices
        metrics['sem1_metrics']['confusion'] += confusion_matrix(
            sem1_target_flat, sem1_pred_flat, 
            labels=np.arange(num_classes)
        )
        
        metrics['sem2_metrics']['confusion'] += confusion_matrix(
            sem2_target_flat, sem2_pred_flat, 
            labels=np.arange(num_classes)
        )
        
        metrics['change_metrics']['confusion'] += confusion_matrix(
            change_target_flat, change_pred_flat,
            labels=[0, 1]
        )
    
    # Calculate metrics for semantic segmentation
    for sem_key in ['sem1_metrics', 'sem2_metrics']:
        conf = metrics[sem_key]['confusion']
        
        # Calculate per-class metrics
        tp = np.diag(conf)
        fp = conf.sum(axis=0) - tp
        fn = conf.sum(axis=1) - tp
        
        # Avoid division by zero
        eps = 1e-6
        
        # Precision, Recall, F1, IoU
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * (precision * recall) / (precision + recall + eps)
        iou = tp / (tp + fp + fn + eps)
        
        # Store metrics
        metrics[sem_key]['precision'] = precision
        metrics[sem_key]['recall'] = recall
        metrics[sem_key]['f1'] = f1
        metrics[sem_key]['iou'] = iou
        metrics[sem_key]['mIoU'] = np.nanmean(iou)
        metrics[sem_key]['mean_f1'] = np.nanmean(f1)
    
    # Calculate metrics for change detection
    conf = metrics['change_metrics']['confusion']
    tn, fp, fn, tp = conf.ravel()
    
    # Change detection metrics
    metrics['change_metrics'].update({
        'accuracy': (tp + tn) / (tp + tn + fp + fn + eps),
        'precision': tp / (tp + fp + eps),
        'recall': tp / (tp + fn + eps),
        'f1': 2 * tp / (2 * tp + fp + fn + eps),
        'iou': tp / (tp + fp + fn + eps),
        'false_alarm_rate': fp / (fp + tn + eps)
    })
    
    # Calculate Separated Kappa (SeK)
    # SeK = (OA - EA) / (1 - EA)
    # where EA is the expected agreement by chance
    OA = metrics['change_metrics']['accuracy']
    p0 = (tp + fn) * (tp + fp) / ((tp + tn + fp + fn) ** 2)
    p1 = (fp + tn) * (fn + tn) / ((tp + tn + fp + fn) ** 2)
    EA = p0 + p1
    metrics['change_metrics']['sek'] = (OA - EA) / (1 - EA + eps) if EA < 1 else 0
    
    return metrics

def log_metrics(metrics, writer, epoch, prefix='val'):
    """Log metrics to TensorBoard"""
    # Log semantic segmentation metrics
    for sem_key in ['sem1_metrics', 'sem2_metrics']:
        writer.add_scalar(f'{prefix}/{sem_key}/mIoU', 
                         metrics[sem_key]['mIoU'], epoch)
        writer.add_scalar(f'{prefix}/{sem_key}/mean_f1', 
                         metrics[sem_key]['mean_f1'], epoch)
    
    # Log change detection metrics
    writer.add_scalar(f'{prefix}/change/accuracy', 
                     metrics['change_metrics']['accuracy'], epoch)
    writer.add_scalar(f'{prefix}/change/precision', 
                     metrics['change_metrics']['precision'], epoch)
    writer.add_scalar(f'{prefix}/change/recall', 
                     metrics['change_metrics']['recall'], epoch)
    writer.add_scalar(f'{prefix}/change/f1', 
                     metrics['change_metrics']['f1'], epoch)
    writer.add_scalar(f'{prefix}/change/iou', 
                     metrics['change_metrics']['iou'], epoch)
    writer.add_scalar(f'{prefix}/change/sek', 
                     metrics['change_metrics']['sek'], epoch)

def print_metrics(metrics, class_names=None):
    """Print metrics in a formatted way"""
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(metrics['sem1_metrics']['iou']))]
    
    print('\nSemantic Segmentation Metrics (Time Step 1):')
    print('Class\t\tPrecision\tRecall\t\tF1 Score\tIoU')
    print('-' * 60)
    for i, (p, r, f1, iou) in enumerate(zip(
        metrics['sem1_metrics']['precision'],
        metrics['sem1_metrics']['recall'],
        metrics['sem1_metrics']['f1'],
        metrics['sem1_metrics']['iou']
    )):
        print(f"{class_names[i]}\t{p:.4f}\t\t{r:.4f}\t\t{f1:.4f}\t\t{iou:.4f}")
    print('-' * 60)
    print(f"mIoU: {metrics['sem1_metrics']['mIoU']:.4f}")
    print(f"Mean F1: {metrics['sem1_metrics']['mean_f1']:.4f}")
    
    print('\nChange Detection Metrics:')
    print(f"Accuracy: {metrics['change_metrics']['accuracy']:.4f}")
    print(f"Precision: {metrics['change_metrics']['precision']:.4f}")
    print(f"Recall: {metrics['change_metrics']['recall']:.4f}")
    print(f"F1 Score: {metrics['change_metrics']['f1']:.4f}")
    print(f"IoU: {metrics['change_metrics']['iou']:.4f}")
    print(f"Separated Kappa (SeK): {metrics['change_metrics']['sek']:.4f}")
    print('-' * 60)
