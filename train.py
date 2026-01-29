import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import yaml
import argparse
import shutil
from pathlib import Path
import matplotlib.pyplot as plt

# Import our modules
from src.model import SFSCDNet
from src.losses import SemanticChangeDetectionLoss
from src.dataset import get_dataloaders
from src.metrics import compute_metrics, log_metrics, print_metrics
from src.visualize import visualize_sample

class Trainer:
    """Class to handle model training and evaluation."""
    
    def __init__(self, config_path):
        """Initialize the trainer with config."""
        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set up device
        self.device = torch.device(f"cuda:{self.config['system']['gpu']}" 
                                 if torch.cuda.is_available() and self.config['system']['gpu'] >= 0 
                                 else "cpu")
        
        # Set random seeds for reproducibility
        self._set_seed(self.config['system'].get('seed', 42))
        
        # Create output directories
        self._create_directories()
        
        # Save a copy of the config
        self._save_config()
        
        # Initialize model, loss, optimizer, etc.
        self._init_components()
        
        # Load data
        self._load_data()
        
        # Set up TensorBoard
        self.writer = SummaryWriter(log_dir=self.config['logging']['log_dir'])
    
    def _set_seed(self, seed):
        """Set random seeds for reproducibility."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    def _create_directories(self):
        """Create necessary directories."""
        # Create output directory
        self.output_dir = Path(self.config['logging']['log_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(self.config['logging']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Create results directory
        self.results_dir = Path(self.config['paths']['results'])
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def _save_config(self):
        """Save a copy of the config file."""
        config_path = self.output_dir / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def _init_components(self):
        """Initialize model, loss, optimizer, and scheduler."""
        # Initialize model
        self.model = SFSCDNet(
            in_channels=self.config['model']['in_channels'],
            num_classes=self.config['model']['num_classes']
        ).to(self.device)
        
        # Print model summary
        print(self.model)
        print(f"Number of parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        # Loss function
        self.criterion = SemanticChangeDetectionLoss(
            num_classes=self.config['model']['num_classes'],
            alpha=self.config['training']['alpha'],
            beta=self.config['training']['beta'],
            gamma=self.config['training']['gamma']
        )
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config['training']['lr'],
            weight_decay=self.config['training'].get('weight_decay', 1e-4)
        )
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=self.config['training']['lr_scheduler']['factor'],
            patience=self.config['training']['lr_scheduler']['patience'],
            min_lr=self.config['training']['lr_scheduler']['min_lr'],
            verbose=True
        )
        
        # Load checkpoint if resuming
        self.start_epoch = 0
        if self.config['training'].get('resume'):
            self._load_checkpoint(self.config['training']['resume'])
    
    def _load_data(self):
        """Load and prepare the data."""
        print("Loading data...")
        
        # Get dataloaders
        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(self.config)
        
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset) if self.test_loader else 0}")
    
    def train_epoch(self, epoch):
        """Train the model for one epoch."""
        self.model.train()
        
        # Initialize metrics
        epoch_loss = 0.0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1}/{self.config["training"]["epochs"]}')
        
        for batch_idx, (img1, img2, sem1, sem2, change) in enumerate(pbar):
            # Move data to device
            img1, img2 = img1.to(self.device), img2.to(self.device)
            sem1, sem2 = sem1.to(self.device), sem2.to(self.device)
            change = change.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            pred_sem1, pred_sem2, pred_change = self.model(img1, img2)
            
            # Compute loss
            loss, loss_dict = self.criterion(
                pred_sem1, pred_sem2, pred_change,
                sem1, sem2, change
            )
            
            # Backward pass and optimize
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # Log training metrics
            if batch_idx % self.config['logging'].get('log_interval', 10) == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self._log_metrics(loss_dict, 'train', step)
        
        # Calculate average loss for the epoch
        avg_loss = epoch_loss / len(self.train_loader)
        self.writer.add_scalar('train/loss', avg_loss, epoch)
        
        return avg_loss
    
    def validate(self, epoch, dataloader=None, split='val'):
        """Validate the model."""
        if dataloader is None:
            dataloader = self.val_loader
        
        self.model.eval()
        
        # Initialize metrics
        total_loss = 0.0
        metrics = {
            'sem1_metrics': {'confusion': np.zeros((self.config['model']['num_classes'], 
                                                  self.config['model']['num_classes']))},
            'sem2_metrics': {'confusion': np.zeros((self.config['model']['num_classes'], 
                                                  self.config['model']['num_classes']))},
            'change_metrics': {'confusion': np.zeros((2, 2))}
        }
        
        with torch.no_grad():
            for img1, img2, sem1, sem2, change in tqdm(dataloader, desc=f'Validating {split}'):
                # Move data to device
                img1, img2 = img1.to(self.device), img2.to(self.device)
                sem1, sem2 = sem1.to(self.device), sem2.to(self.device)
                change = change.to(self.device)
                
                # Forward pass
                pred_sem1, pred_sem2, pred_change = self.model(img1, img2)
                
                # Compute loss
                loss, _ = self.criterion(
                    pred_sem1, pred_sem2, pred_change,
                    sem1, sem2, change
                )
                
                # Update metrics
                total_loss += loss.item()
                
                # Compute metrics for this batch
                batch_metrics = compute_metrics(
                    pred_sem1, pred_sem2, pred_change,
                    sem1, sem2, change,
                    num_classes=self.config['model']['num_classes']
                )
                
                # Accumulate metrics
                for k in metrics:
                    metrics[k]['confusion'] += batch_metrics[k]['confusion']
        
        # Calculate final metrics
        avg_loss = total_loss / len(dataloader)
        
        # Log metrics
        self.writer.add_scalar(f'{split}/loss', avg_loss, epoch)
        log_metrics(metrics, self.writer, epoch, prefix=split)
        
        # Print metrics
        print(f"\n{split.capitalize()} Loss: {avg_loss:.4f}")
        print_metrics(metrics)
        
        return avg_loss, metrics
    
    def _log_metrics(self, metrics_dict, prefix, step):
        """Log metrics to TensorBoard."""
        for key, value in metrics_dict.items():
            self.writer.add_scalar(f'{prefix}/{key}', value, step)
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint."""
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'config': self.config
        }
        
        # Save checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(state, checkpoint_path)
        
        # Save as best if applicable
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            shutil.copyfile(checkpoint_path, best_path)
    
    def _load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        if not os.path.isfile(checkpoint_path):
            print(f"No checkpoint found at '{checkpoint_path}'", flush=True)
            return
        
        print(f"Loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['state_dict'])
        
        # Load optimizer state
        if 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        
        # Load scheduler state
        if 'scheduler' in checkpoint and checkpoint['scheduler'] is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler'])
        
        # Load epoch
        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1
            print(f"Resuming training from epoch {self.start_epoch}")
        
        print(f"Loaded checkpoint '{checkpoint_path}' (epoch {checkpoint.get('epoch', 'unknown')})")
    
    def train(self):
        """Train the model."""
        print("Starting training...")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.start_epoch, self.config['training']['epochs']):
            # Train for one epoch
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_metrics = self.validate(epoch)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Save checkpoint
            if (epoch + 1) % self.config['training'].get('save_interval', 1) == 0:
                self.save_checkpoint(epoch, is_best=val_loss < best_val_loss)
            
            # Update best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"New best validation loss: {best_val_loss:.4f}")
            
            # Visualize predictions
            if (epoch + 1) % self.config['logging'].get('vis_interval', 5) == 0:
                self.visualize_predictions(epoch)
        
        print("Training complete!")
        
        # Test the model
        if self.test_loader is not None:
            print("\nTesting the model...")
            test_loss, test_metrics = self.validate(epoch, self.test_loader, 'test')
    
    def visualize_predictions(self, epoch, num_samples=3):
        """Visualize model predictions."""
        self.model.eval()
        
        # Get a batch of validation data
        data_iter = iter(self.val_loader)
        images1, images2, sem1, sem2, changes = next(data_iter)
        
        # Move to device
        images1, images2 = images1.to(self.device), images2.to(self.device)
        
        # Get predictions
        with torch.no_grad():
            pred_sem1, pred_sem2, pred_change = self.model(images1, images2)
        
        # Convert to CPU for visualization
        images1 = images1.cpu()
        images2 = images2.cpu()
        sem1 = sem1.cpu()
        sem2 = sem2.cpu()
        changes = changes.cpu()
        pred_sem1 = pred_sem1.cpu()
        pred_sem2 = pred_sem2.cpu()
        pred_change = pred_change.cpu()
        
        # Visualize samples
        for i in range(min(num_samples, images1.size(0))):
            fig = visualize_sample(
                images1[i], images2[i],
                sem1[i], sem2[i], changes[i],
                pred_sem1[i], pred_sem2[i], pred_change[i],
                class_names=self.config['logging'].get('class_names')
            )
            
            # Save figure
            fig.savefig(
                self.output_dir / f'epoch_{epoch+1}_sample_{i+1}.png',
                bbox_inches='tight',
                dpi=150
            )
            plt.close(fig)

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train SFSCDNet for semantic change detection')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    return parser.parse_args()

def main():
    """Main function."""
    # Parse command line arguments
    args = parse_args()
    
    # Initialize trainer
    trainer = Trainer(args.config)
    
    # Override resume path if provided
    if args.resume is not None:
        trainer.config['training']['resume'] = args.resume
    
    # Start training
    trainer.train()
    
    # Close TensorBoard writer
    trainer.writer.close()

if __name__ == '__main__':
    main()
