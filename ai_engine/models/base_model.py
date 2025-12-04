import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class DeepfakeDetectorBase(nn.Module, ABC):
    """
    Abstract Base Class for all TruthShield-99X Deepfake Detection Models.
    Enforces a standard interface for forward passes and feature extraction.
    """
    def __init__(self, model_name: str, input_size: tuple = (3, 224, 224)):
        super(DeepfakeDetectorBase, self).__init__()
        self.model_name = model_name
        self.input_size = input_size
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass must return a dictionary containing:
        - 'logits': Raw output scores (before softmax/sigmoid)
        - 'features': Feature vector from the penultimate layer (for fusion)
        - 'prob': Probability score (sigmoid/softmax applied)
        """
        pass
    
    @abstractmethod
    def get_preprocessing_transform(self):
        """
        Returns the specific torchvision transforms required for this model.
        """
        pass

    def load_weights(self, path: str):
        """
        Load weights from a file.
        """
        try:
            self.load_state_dict(torch.load(path, map_location='cpu'))
            print(f"[{self.model_name}] Weights loaded successfully.")
        except FileNotFoundError:
            print(f"[{self.model_name}] Warning: Weight file not found at {path}. Initializing with random weights.")
