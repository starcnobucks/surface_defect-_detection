from pathlib import Path
from torch.utils.data import Dataset, DataLoader, RandomSampler
import os
from PIL import Image

class DefectDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.transform = transform

        self.image_files = sorted([f for f in self.image_dir.iterdir() if f.suffix.lower() in ['.jpg', '.jpeg', '.png']])
        assert len(self.image_files) > 0, f"No images found in {self.image_dir}"

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        label_path = self.label_dir / f"{img_path.stem}.txt"

        image = Image.open(img_path).convert('RGB')
        # Load label file if needed here

        if self.transform:
            image = self.transform(image)
        
        # For example purposes, return image and label path
        return image, str(label_path)

def create_dataloader(dataset_config, subset='train', batch_size=16, shuffle=True, num_workers=4, transform=None):
    root_path = Path(dataset_config['path'])
    image_path = root_path / dataset_config[subset] / "images"
    label_path = root_path / dataset_config[subset] / "labels"

    dataset = DefectDataset(image_path, label_path, transform=transform)
    sampler = RandomSampler(dataset) if shuffle else None
    dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    print(f"Created dataloader for {subset} with {len(dataset)} samples and {len(dataloader)} batches.")
    return dataloader


    return dataloader

def collate_fn(batch):
    """Custom collate function for variable number of objects"""
    images = [item['image'] for item in batch]
    boxes = [item['boxes'] for item in batch]
    labels = [item['labels'] for item in batch]
    image_paths = [item['image_path'] for item in batch]

    return {
        'images': images,
        'boxes': boxes,
        'labels': labels,
        'image_paths': image_paths
    }

def load_dataset_config(config_path):
    """Load dataset configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config
