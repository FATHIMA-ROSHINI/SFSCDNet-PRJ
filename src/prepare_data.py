import os
import shutil
import zipfile
import requests
from tqdm import tqdm
import numpy as np
from PIL import Image
from pathlib import Path
from sklearn.model_selection import train_test_split

class SECOND_Dataset_Preparer:
    """Class to download and prepare the SECOND dataset for training."""
    
    def __init__(self, config_path='configs/train_config.yaml'):
        """
        Initialize the dataset preparer.
        
        Args:
            config_path (str): Path to the config file
        """
        import yaml
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.base_dir = Path(self.config['data']['root_dir']).parent
        self.raw_dir = self.base_dir / 'raw'
        self.processed_dir = self.base_dir / 'processed'
        self.splits = ['train', 'val', 'test']
        
        # Create necessary directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # SECOND dataset URLs (update these with actual download links)
        self.dataset_urls = {
            'train': 'https://example.com/second_dataset_train.zip',
            'test': 'https://example.com/second_dataset_test.zip'
        }
        
    def download_file(self, url, dest_path):
        """Download a file with progress bar."""
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dest_path, 'wb') as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                bar.update(size)
    
    def extract_zip(self, zip_path, extract_to):
        """Extract zip file."""
        print(f"Extracting {zip_path} to {extract_to}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    
    def download_dataset(self):
        """Download the SECOND dataset."""
        print("Downloading SECOND dataset...")
        
        for split, url in self.dataset_urls.items():
            zip_path = self.raw_dir / f"second_{split}.zip"
            
            # Skip if already downloaded
            if zip_path.exists():
                print(f"{zip_path} already exists. Skipping download.")
                continue
                
            print(f"Downloading {split} split...")
            self.download_file(url, zip_path)
    
    def process_dataset(self):
        """Process the downloaded dataset into the required format."""
        print("Processing dataset...")
        
        # Create directory structure
        for split in self.splits:
            for folder in ['A', 'B', 'label_A', 'label_B', 'change']:
                (self.processed_dir / split / folder).mkdir(parents=True, exist_ok=True)
        
        # Process each split
        for split in self.splits:
            zip_path = self.raw_dir / f"second_{split}.zip"
            if not zip_path.exists():
                print(f"Warning: {zip_path} not found. Skipping {split} split.")
                continue
                
            # Extract to temporary directory
            temp_dir = self.raw_dir / 'temp'
            temp_dir.mkdir(exist_ok=True)
            self.extract_zip(zip_path, temp_dir)
            
            # Process images (this is a placeholder - adjust according to actual dataset structure)
            # The actual implementation will depend on how the SECOND dataset is structured
            self._process_split(temp_dir, self.processed_dir / split)
            
            # Clean up
            shutil.rmtree(temp_dir)
        
        # Create train/val/test splits if not already split
        self._create_splits()
    
    def _process_split(self, src_dir, dst_dir):
        """Process a single split of the dataset."""
        # This is a placeholder - implement according to the actual SECOND dataset structure
        # The following is an example structure:
        # src_dir/
        #   ├── time1/
        #   │   ├── images/
        #   │   └── labels/
        #   └── time2/
        #       ├── images/
        #       └── labels/
        
        time1_img_dir = src_dir / 'time1' / 'images'
        time1_label_dir = src_dir / 'time1' / 'labels'
        time2_img_dir = src_dir / 'time2' / 'images'
        time2_label_dir = src_dir / 'time2' / 'labels'
        
        # Get list of files (assuming corresponding files have the same names)
        img_files = list(time1_img_dir.glob('*.tif'))  # or .png, .jpg, etc.
        
        for img_file in tqdm(img_files, desc=f"Processing {dst_dir.name}"):
            # Example: img_001.tif -> 001
            sample_id = img_file.stem.split('_')[-1]
            
            # Copy/move files to the appropriate directories
            # Time 1 (A)
            shutil.copy2(
                img_file,
                dst_dir / 'A' / f"{sample_id}.png"
            )
            shutil.copy2(
                time1_label_dir / f"label_{sample_id}.png",
                dst_dir / 'label_A' / f"{sample_id}.png"
            )
            
            # Time 2 (B)
            shutil.copy2(
                time2_img_dir / f"img_{sample_id}.tif",
                dst_dir / 'B' / f"{sample_id}.png"
            )
            shutil.copy2(
                time2_label_dir / f"label_{sample_id}.png",
                dst_dir / 'label_B' / f"{sample_id}.png"
            )
            
            # Create change map (if not provided)
            self._create_change_map(
                dst_dir / 'label_A' / f"{sample_id}.png",
                dst_dir / 'label_B' / f"{sample_id}.png",
                dst_dir / 'change' / f"{sample_id}.png"
            )
    
    def _create_change_map(self, label1_path, label2_path, output_path):
        """Create a binary change map from two semantic labels."""
        label1 = np.array(Image.open(label1_path))
        label2 = np.array(Image.open(label2_path))
        
        # Binary change map (1 if different, 0 if same)
        change_map = (label1 != label2).astype(np.uint8) * 255
        
        # Save the change map
        Image.fromarray(change_map).save(output_path)
    
    def _create_splits(self, val_ratio=0.15, test_ratio=0.15):
        """Create train/val/test splits if not already provided."""
        # Check if splits already exist
        if all((self.processed_dir / split).exists() for split in self.splits):
            print("Splits already exist. Skipping split creation.")
            return
        
        # Get list of all samples
        all_samples = [f.stem for f in (self.processed_dir / 'A').glob('*.png')]
        
        # Split into train, val, test
        train_val, test = train_test_split(
            all_samples, 
            test_size=test_ratio,
            random_state=42
        )
        
        train, val = train_test_split(
            train_val,
            test_size=val_ratio/(1-test_ratio),
            random_state=42
        )
        
        # Create split files
        for split_name, samples in zip(['train', 'val', 'test'], [train, val, test]):
            with open(self.processed_dir / f"{split_name}.txt", 'w') as f:
                f.writelines(f"{s}\n" for s in samples)
            
            # Create symlinks or copy files to split directories
            split_dir = self.processed_dir / split_name
            split_dir.mkdir(exist_ok=True)
            
            for folder in ['A', 'B', 'label_A', 'label_B', 'change']:
                (split_dir / folder).mkdir(exist_ok=True, parents=True)
                for sample in samples:
                    src = self.processed_dir / folder / f"{sample}.png"
                    dst = split_dir / folder / f"{sample}.png"
                    if not dst.exists():
                        if os.name == 'nt':  # Windows
                            import ctypes
                            ctypes.windll.kernel32.CreateSymbolicLinkW(
                                str(dst), 
                                str(src), 
                                0 if src.is_file() else 1
                            )
                        else:  # Unix
                            os.symlink(src, dst)
    
    def verify_dataset(self):
        """Verify the integrity of the processed dataset."""
        print("Verifying dataset...")
        
        for split in self.splits:
            split_dir = self.processed_dir / split
            if not split_dir.exists():
                print(f"Warning: {split} split not found.")
                continue
                
            # Check required directories
            for folder in ['A', 'B', 'label_A', 'label_B', 'change']:
                if not (split_dir / folder).exists():
                    print(f"Warning: {split}/{folder} directory not found.")
            
            # Check corresponding files
            samples = [f.stem for f in (split_dir / 'A').glob('*.png')]
            for sample in samples:
                for folder, suffix in [('A', ''), ('B', ''), 
                                     ('label_A', '_label'), ('label_B', '_label'),
                                     ('change', '_change')]:
                    file_path = split_dir / folder / f"{sample}.png"
                    if not file_path.exists():
                        print(f"Missing file: {file_path}")
        
        print("Verification complete.")

def main():
    """Main function to prepare the dataset."""
    import argparse
    parser = argparse.ArgumentParser(description='Prepare SECOND dataset')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml',
                        help='Path to config file')
    args = parser.parse_args()
    
    preparer = SECOND_Dataset_Preparer(args.config)
    
    # Download the dataset
    preparer.download_dataset()
    
    # Process the dataset
    preparer.process_dataset()
    
    # Verify the dataset
    preparer.verify_dataset()
    
    print("Dataset preparation complete!")

if __name__ == "__main__":
    main()
