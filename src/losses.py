import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticChangeDetectionLoss(nn.Module):
    """
    Combined loss function for semantic change detection.
    Includes:
    - Semantic segmentation loss (CE + Dice) for both time steps
    - Binary change detection loss (BCE + Dice)
    - Semantic consistency loss
    """
    
    def __init__(self, num_classes=7, alpha=1.0, beta=1.0, gamma=0.5):
        """
        Initialize the loss function.
        
        Args:
            num_classes (int): Number of semantic classes
            alpha (float): Weight for semantic segmentation loss
            beta (float): Weight for binary change detection loss
            gamma (float): Weight for semantic consistency loss
        """
        super(SemanticChangeDetectionLoss, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Loss functions
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=255)
        self.bce_loss = nn.BCELoss()
    
    def dice_loss(self, pred, target, smooth=1e-5):
        """Dice coefficient loss"""
        iflat = pred.contiguous().view(-1)
        tflat = target.contiguous().view(-1)
        intersection = (iflat * tflat).sum()
        
        return 1 - ((2. * intersection + smooth) / 
                   (iflat.sum() + tflat.sum() + smooth))
    
    def semantic_consistency_loss(self, pred1, pred2, change_mask):
        """
        Semantic consistency loss to ensure that unchanged areas have similar
        semantic predictions in both time steps.
        """
        # Convert predictions to probabilities
        prob1 = F.softmax(pred1, dim=1)
        prob2 = F.softmax(pred2, dim=1)
        
        # Calculate KL divergence between predictions
        kl_div = F.kl_div(
            (prob1 + 1e-10).log(), 
            prob2.detach(), 
            reduction='none'
        ).sum(dim=1, keepdim=True)
        
        # Only apply to unchanged regions (1 - change_mask)
        loss = (1 - change_mask) * kl_div
        
        return loss.mean()
    
    def forward(self, pred_sem1, pred_sem2, pred_change, 
                target_sem1, target_sem2, target_change):
        """
        Forward pass for the loss function.
        
        Args:
            pred_sem1: Predicted semantic map for time step 1 (B x C x H x W)
            pred_sem2: Predicted semantic map for time step 2 (B x C x H x W)
            pred_change: Predicted binary change map (B x 1 x H x W)
            target_sem1: Ground truth semantic map for time step 1 (B x H x W)
            target_sem2: Ground truth semantic map for time step 2 (B x H x W)
            target_change: Ground truth binary change map (B x 1 x H x W)
            
        Returns:
            Combined loss value
        """
        # Semantic segmentation loss for both time steps
        sem1_ce = self.ce_loss(pred_sem1, target_sem1)
        sem2_ce = self.ce_loss(pred_sem2, target_sem2)
        
        # Dice loss for semantic segmentation
        sem1_dice = 0
        sem2_dice = 0
        for i in range(self.num_classes):
            sem1_dice += self.dice_loss(
                (F.softmax(pred_sem1, dim=1)[:, i] > 0.5).float(),
                (target_sem1 == i).float()
            )
            sem2_dice += self.dice_loss(
                (F.softmax(pred_sem2, dim=1)[:, i] > 0.5).float(),
                (target_sem2 == i).float()
            )
        sem1_dice /= self.num_classes
        sem2_dice /= self.num_classes
        
        # Combine CE and Dice losses
        sem1_loss = sem1_ce + sem1_dice
        sem2_loss = sem2_ce + sem2_dice
        
        # Binary change detection loss
        bce_loss = self.bce_loss(pred_change, target_change.float())
        bce_dice = self.dice_loss(pred_change, target_change.float())
        change_loss = bce_loss + bce_dice
        
        # Semantic consistency loss
        consistency_loss = self.semantic_consistency_loss(
            pred_sem1, pred_sem2, target_change.float()
        )
        
        # Total loss
        total_loss = (self.alpha * (sem1_loss + sem2_loss) / 2 + 
                     self.beta * change_loss + 
                     self.gamma * consistency_loss)
        
        # Store individual losses for logging
        loss_dict = {
            'total': total_loss.item(),
            'sem1_ce': sem1_ce.item(),
            'sem2_ce': sem2_ce.item(),
            'sem1_dice': sem1_dice.item(),
            'sem2_dice': sem2_dice.item(),
            'bce': bce_loss.item(),
            'bce_dice': bce_dice.item(),
            'consistency': consistency_loss.item()
        }
        
        return total_loss, loss_dict
