import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import glob

class DeepfakeDataset(Dataset):
    """
    Generic Dataset class for Deepfake Detection.
    Expects directory structure:
    /dataset
        /real
        /fake
    """
    def __init__(self, root_dir, transform=None, mode='image'):
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode # 'image' or 'video'
        
        self.real_files = glob.glob(os.path.join(root_dir, "real", "*"))
        self.fake_files = glob.glob(os.path.join(root_dir, "fake", "*"))
        
        self.all_files = self.real_files + self.fake_files
        self.labels = [0] * len(self.real_files) + [1] * len(self.fake_files) # 0=Real, 1=Fake

    def __len__(self):
        return len(self.all_files)

    def __getitem__(self, idx):
        file_path = self.all_files[idx]
        label = self.labels[idx]
        
        try:
            if self.mode == 'image':
                image = Image.open(file_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                return image, torch.tensor(label, dtype=torch.float32)
            
            elif self.mode == 'video':
                # Mock video loading: return stack of frames
                # In production: use OpenCV/Decord
                frames = torch.randn(16, 3, 224, 224) # Mock
                return frames, torch.tensor(label, dtype=torch.float32)
                
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return dummy tensor to prevent crash
            return torch.zeros(3, 224, 224), torch.tensor(label, dtype=torch.float32)

def get_data_loaders(data_dir, batch_size=32, transform=None):
    dataset = DeepfakeDataset(data_dir, transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return train_loader, val_loader
