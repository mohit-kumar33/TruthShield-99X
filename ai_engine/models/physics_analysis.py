import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import DeepfakeDetectorBase
from torchvision import transforms

class SuperRPPG(DeepfakeDetectorBase):
    """Super-rPPG Pulse Analyzer"""
    def __init__(self):
        super().__init__("Super-rPPG", input_size=(3, 128, 128))
        # 3D CNN for Spatio-Temporal rPPG signal extraction
        self.conv3d = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Input x is expected to be (B, C, T, H, W) or (B, C, H, W)
        # If input is single frame, we unsqueeze temporal dim
        if x.dim() == 4:
            x = x.unsqueeze(2) 
        
        features = self.conv3d(x).flatten(1)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])

class ThermalGradientClassifier(DeepfakeDetectorBase):
    """Thermal Gradient Classifier (Simulated)"""
    def __init__(self):
        super().__init__("Thermal-Gradient", input_size=(1, 224, 224))
        # Expects grayscale/thermal map input
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # If input is RGB, convert to grayscale to simulate thermal intensity
        if x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
            
        features = self.conv(x).flatten(1)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

class EyeReflectionPhysicsNet(DeepfakeDetectorBase):
    """Eye Reflection Physics-Net"""
    def __init__(self):
        super().__init__("Eye-Reflection", input_size=(3, 64, 128)) # Eyes are wide
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x).flatten(1)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((64, 128)),
            transforms.ToTensor(),
        ])

class ThreeDMMGeometry(DeepfakeDetectorBase):
    """3DMM++ Geometry Model"""
    def __init__(self):
        super().__init__("3DMM-Geometry", input_size=(3, 224, 224))
        # Simulating 3D parameter regression and consistency check
        import torchvision.models as models
        self.backbone = models.mobilenet_v3_small(pretrained=False)
        self.backbone.classifier = nn.Identity()
        self.fc = nn.Linear(576, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
