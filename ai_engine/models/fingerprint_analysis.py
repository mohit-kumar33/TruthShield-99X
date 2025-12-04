import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import DeepfakeDetectorBase
from torchvision import transforms
import torchvision.transforms.functional as TF

class NFC(DeepfakeDetectorBase):
    """Neural Fingerprint Classifier"""
    def __init__(self):
        super().__init__("NFC", input_size=(3, 256, 256))
        # Custom CNN for GAN fingerprint detection
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Preprocessing: High-pass filter to extract residuals
        residual = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        
        x = F.relu(self.conv1(residual))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        features = self.global_pool(x).flatten(1)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

class DFFD(DeepfakeDetectorBase):
    """Diffusion Fingerprint Detector"""
    def __init__(self):
        super().__init__("DFFD", input_size=(3, 256, 256))
        # ResNet-18 modified for noise analysis
        import torchvision.models as models
        self.backbone = models.resnet18(pretrained=False)
        self.backbone.fc = nn.Identity() # Remove last layer
        self.classifier = nn.Linear(512, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

class NRGD(DeepfakeDetectorBase):
    """Noise-Residue Genetic Detector"""
    def __init__(self):
        super().__init__("NRGD", input_size=(3, 256, 256))
        # Simple CNN for noise residue analysis
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Extract noise component
        noise = x - TF.gaussian_blur(x, (5, 5), [1.0, 1.0])
        features = self.features(noise).flatten(1)
        logits = self.classifier(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
