import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def visualize_sample(image1, image2, label1, label2, change, pred1=None, pred2=None, pred_change=None, class_names=None):
    """
    Visualize a sample from the dataset with optional predictions.
    
    Args:
        image1: Image at time 1 (C, H, W)
        image2: Image at time 2 (C, H, W)
        label1: Semantic label at time 1 (H, W)
        label2: Semantic label at time 2 (H, W)
        change: Binary change map (H, W)
        pred1: Predicted semantic map at time 1 (optional)
        pred2: Predicted semantic map at time 2 (optional)
        pred_change: Predicted change map (optional)
        class_names: List of class names for the legend
    """
    # Convert tensors to numpy arrays if needed
    if hasattr(image1, 'cpu'):
        image1 = image1.cpu().numpy()
    if hasattr(image2, 'cpu'):
        image2 = image2.cpu().numpy()
    if hasattr(label1, 'cpu'):
        label1 = label1.cpu().numpy()
    if hasattr(label2, 'cpu'):
        label2 = label2.cpu().numpy()
    if hasattr(change, 'cpu'):
        change = change.cpu().numpy()
    
    # Create figure
    n_cols = 3  # Time 1, Time 2, Change
    if pred1 is not None and pred2 is not None and pred_change is not None:
        n_cols = 6  # Add columns for predictions
    
    fig, axes = plt.subplots(1, n_cols, figsize=(5*n_cols, 5))
    if n_cols == 1:
        axes = [axes]
    
    # Plot Time 1
    if len(image1.shape) == 3 and image1.shape[0] == 3:  # RGB
        axes[0].imshow(np.transpose(image1, (1, 2, 0)))
    elif len(image1.shape) == 3:  # Grayscale
        axes[0].imshow(image1[0], cmap='gray')
    else:
        axes[0].imshow(image1, cmap='gray')
    axes[0].set_title('Time 1 Image')
    axes[0].axis('off')
    
    # Plot Time 2
    if len(image2.shape) == 3 and image2.shape[0] == 3:  # RGB
        axes[1].imshow(np.transpose(image2, (1, 2, 0)))
    elif len(image2.shape) == 3:  # Grayscale
        axes[1].imshow(image2[0], cmap='gray')
    else:
        axes[1].imshow(image2, cmap='gray')
    axes[1].set_title('Time 2 Image')
    axes[1].axis('off')
    
    # Plot Ground Truth Change
    change_plot = change[0] if len(change.shape) == 3 else change
    axes[2].imshow(change_plot, cmap='gray')
    axes[2].set_title('Ground Truth Change')
    axes[2].axis('off')
    
    # Plot predictions if provided
    if n_cols > 3:
        # Plot Predicted Semantic 1
        if pred1 is not None:
            if hasattr(pred1, 'cpu'):
                pred1_np = pred1.cpu().numpy()
            else:
                pred1_np = pred1
            if len(pred1_np.shape) > 2:
                axes[3].imshow(np.argmax(pred1_np, axis=0))
            else:
                axes[3].imshow(pred1_np)
        else:
            axes[3].imshow(label1)
        axes[3].set_title('Predicted Semantics T1')
        axes[3].axis('off')
        
        # Plot Predicted Semantic 2
        if pred2 is not None:
            if hasattr(pred2, 'cpu'):
                pred2_np = pred2.cpu().numpy()
            else:
                pred2_np = pred2
            if len(pred2_np.shape) > 2:
                axes[4].imshow(np.argmax(pred2_np, axis=0))
            else:
                axes[4].imshow(pred2_np)
        else:
            axes[4].imshow(label2)
        axes[4].set_title('Predicted Semantics T2')
        axes[4].axis('off')
        
        # Plot Predicted Change
        if pred_change is not None:
            if hasattr(pred_change, 'cpu'):
                pred_change_np = pred_change.cpu().numpy()
            else:
                pred_change_np = pred_change
            pred_change_plot = (pred_change_np[0] > 0.5) if len(pred_change_np.shape) == 3 else (pred_change_np > 0.5)
            axes[5].imshow(pred_change_plot, cmap='gray')
        else:
            axes[5].imshow(change_plot, cmap='gray')
        axes[5].set_title('Predicted Change')
        axes[5].axis('off')
    
    # Add colorbar for semantic labels
    if class_names is not None and len(class_names) > 0:
        # Create a custom colormap for the legend
        cmap = plt.cm.get_cmap('tab10', len(class_names))
        
        # Create a legend
        legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=cmap(i), label=name) 
                          for i, name in enumerate(class_names)]
        
        # Add the legend to the plot
        plt.figlegend(handles=legend_elements, loc='lower center', 
                     bbox_to_anchor=(0.5, -0.05), ncol=len(class_names))
    
    plt.tight_layout()
    return fig
