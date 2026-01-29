import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SECOND_Dataset(Dataset):
    """
    Dataset class for the SECOND (Semantic Change detectiON Dataset)
    """
    
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir (str): Root directory of the dataset
            split (str): One of 'train', 'val', or 'test'
            transform: Optional transform to be applied on a sample
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform or self._get_default_transform()
        
        # Load image and label paths
        self.image1_paths = []
        self.image2_paths = []
        self.sem1_paths = []
        self.sem2_paths = []
        self.change_paths = []
        
        # Load data paths based on split
        split_file = os.path.join(root_dir, f'{split}.txt')
        if os.path.exists(split_file):
            with open(split_file, 'r') as f:
                sample_names = [line.strip() for line in f.readlines()]
        else:
            # If no split file, use all files in A directory
            a_dir = os.path.join(root_dir, 'A')
            if os.path.exists(a_dir):
                sample_names = [f.stem for f in Path(a_dir).glob('*.png')]
            else:
                sample_names = []
        
        for name in sample_names:
            self.image1_paths.append(os.path.join(root_dir, 'A', f'{name}.png'))
            self.image2_paths.append(os.path.join(root_dir, 'B', f'{name}.png'))
            self.sem1_paths.append(os.path.join(root_dir, 'label_A', f'{name}.png'))
            self.sem2_paths.append(os.path.join(root_dir, 'label_B', f'{name}.png'))
            self.change_paths.append(os.path.join(root_dir, 'change', f'{name}.png'))
    
    def __len__(self):
        return len(self.image1_paths)
    
    def __getitem__(self, idx):
        # Load images
        image1 = np.array(Image.open(self.image1_paths[idx]).convert('RGB'))
        image2 = np.array(Image.open(self.image2_paths[idx]).convert('RGB'))
        
        # Load semantic labels
        sem1 = np.array(Image.open(self.sem1_paths[idx]))
        sem2 = np.array(Image.open(self.sem2_paths[idx]))
        
        # Load change map
        change = np.array(Image.open(self.change_paths[idx]))
        
        # Apply augmentations
        if self.transform is not None:
            # For semantic segmentation, we need to apply the same transform to images and masks
            transformed = self.transform(image=image1, 
                                       image1=image2, 
                                       mask1=sem1, 
                                       mask2=sem2,
                                       mask_change=change)
            
            image1 = transformed['image']
            image2 = transformed['image1']
            sem1 = transformed['mask1']
            sem2 = transformed['mask2']
            change = transformed['mask_change']
        
        # Convert to tensors if not already done by the transform
        if not isinstance(image1, torch.Tensor):
            image1 = T.ToTensor()(image1)
            image2 = T.ToTensor()(image2)
            sem1 = torch.from_numpy(sem1).long()
            sem2 = torch.from_numpy(sem2).long()
            change = torch.from_numpy(change).float().unsqueeze(0)  # Add channel dim
        
        return image1, image2, sem1, sem2, change
    
    def _get_default_transform(self):
        """Default transform with data augmentation for training"""
        if self.split == 'train':
            return A.Compose([
                # Spatial transformations
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, 
                                 rotate_limit=15, p=0.5, border_mode=0),
                
                # Color jitter
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, 
                                             contrast_limit=0.2, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=20, 
                                       sat_shift_limit=30, 
                                       val_shift_limit=20, p=1.0),
                ], p=0.5),
                
                # Normalization
                A.Normalize(mean=(0.485, 0.456, 0.406), 
                          std=(0.229, 0.224, 0.225)),
                
                # Convert to tensor
                ToTensorV2()
            ], additional_targets={
                'image1': 'image',
                'mask1': 'mask',
                'mask2': 'mask',
                'mask_change': 'mask'
            })
        else:
            # For validation/test, only apply normalization
            return A.Compose([
                A.Normalize(mean=(0.485, 0.456, 0.406), 
                          std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ], additional_targets={
                'image1': 'image',
                'mask1': 'mask',
                'mask2': 'mask',
                'mask_change': 'mask'
            })

def get_dataloaders(config):
    """Create and return dataloaders for train, validation, and test sets"""
    from pathlib import Path
    
    # Create datasets
    train_dataset = SECOND_Dataset(
        root_dir=os.path.join(config['data']['root_dir'], 'train'),
        split='train',
        transform=None  # Will use default transform
    )
    
    val_dataset = SECOND_Dataset(
        root_dir=os.path.join(config['data']['root_dir'], 'val'),
        split='val',
        transform=None  # Will use default transform
    )
    
    test_dataset = None
    test_dir = os.path.join(config['data']['root_dir'], 'test')
    if os.path.exists(test_dir):
        test_dataset = SECOND_Dataset(
            root_dir=test_dir,
            split='test',
            transform=None
        )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['data'].get('num_workers', 4),
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['data'].get('num_workers', 4),
        pin_memory=True
    )
    
    test_loader = None
    if test_dataset is not None:
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1,  # Test one sample at a time
            shuffle=False,
            num_workers=config['data'].get('num_workers', 4),
            pin_memory=True
        )
    
    return train_loader, val_loader, test_loader
