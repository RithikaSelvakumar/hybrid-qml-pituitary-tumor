"""
Dataset loading and preprocessing for pituitary tumor detection
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm


class PituitaryTumorDataset(Dataset):
    """
    Custom dataset for pituitary tumor detection.
    
    Dataset structure:
    brain_tumour/
        notumor/
        pituitary/
    """
    
    def __init__(self, root_dir, transform=None, image_size=64):
        """
        Args:
            root_dir (str): Path to brain_tumour directory
            transform: PyTorch transforms to apply
            image_size (int): Size to resize images to (default: 64x64)
        """
        self.root_dir = root_dir
        self.image_size = image_size
        self.images = []
        self.labels = []
        
        # Define transformations if not provided
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.Grayscale(num_output_channels=1),  # Convert to grayscale
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])  # Normalize to [-1, 1]
            ])
        else:
            self.transform = transform
        
        # Load dataset
        self._load_dataset()
    
    def _load_dataset(self):
        """Load all images and labels from directory structure."""
        
        # No tumor class (label 0)
        notumor_path = os.path.join(self.root_dir, 'notumor')
        if os.path.exists(notumor_path):
            for img_file in os.listdir(notumor_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(notumor_path, img_file))
                    self.labels.append(0)  # No tumor
        
        # Pituitary tumor class (label 1)
        tumor_path = os.path.join(self.root_dir, 'pituitary')
        if os.path.exists(tumor_path):
            for img_file in os.listdir(tumor_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(os.path.join(tumor_path, img_file))
                    self.labels.append(1)  # Pituitary tumor
        
        print(f"✓ Dataset loaded: {len(self.images)} images")
        print(f"  - No Tumor: {self.labels.count(0)}")
        print(f"  - Pituitary Tumor: {self.labels.count(1)}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        """Get image and label by index."""
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            # Load image
            image = Image.open(img_path)
            
            # Apply transforms
            if self.transform:
                image = self.transform(image)
            
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return dummy tensor on error
            return torch.zeros(1, self.image_size, self.image_size), label


def get_data_loaders(dataset_path, batch_size=16, train_split=0.8, image_size=64, num_workers=0):
    """
    Create train and test data loaders.
    
    Args:
        dataset_path (str): Path to brain_tumour directory
        batch_size (int): Batch size for training
        train_split (float): Fraction of data for training (0-1)
        image_size (int): Size to resize images to
        num_workers (int): Number of workers for data loading
    
    Returns:
        train_loader, test_loader, dataset_info
    """
    
    # Load full dataset
    dataset = PituitaryTumorDataset(dataset_path, image_size=image_size)
    
    # Split into train and test
    train_size = int(train_split * len(dataset))
    test_size = len(dataset) - train_size
    
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    print(f"\n✓ Data loaders created:")
    print(f"  - Train set: {train_size} images")
    print(f"  - Test set: {test_size} images")
    print(f"  - Batch size: {batch_size}")
    
    dataset_info = {
        'total': len(dataset),
        'train': train_size,
        'test': test_size,
        'num_classes': 2
    }
    
    return train_loader, test_loader, dataset_info


def visualize_samples(dataset_path, num_samples=4):
    """Visualize sample images from dataset."""
    import matplotlib.pyplot as plt
    
    dataset = PituitaryTumorDataset(dataset_path)
    
    fig, axes = plt.subplots(1, num_samples, figsize=(12, 3))
    
    for i in range(num_samples):
        idx = np.random.randint(0, len(dataset))
        image, label = dataset[idx]
        
        # Convert tensor to numpy and denormalize
        image = image.squeeze().numpy()
        image = (image + 1) / 2  # Denormalize from [-1, 1] to [0, 1]
        
        label_str = "No Tumor" if label == 0 else "Pituitary Tumor"
        
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(label_str)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=100, bbox_inches='tight')
    print("✓ Sample visualization saved as 'dataset_samples.png'")
    plt.close()


if __name__ == "__main__":
    # Test dataset loading
    dataset_path = "brain_tumour"
    
    # Visualize samples
    visualize_samples(dataset_path)
    
    # Get data loaders
    train_loader, test_loader, info = get_data_loaders(
        dataset_path,
        batch_size=8,
        image_size=64
    )
    
    # Check a batch
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels: {labels}")
