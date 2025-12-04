import torch
import torch.nn as nn
import timm
from .base_model import DeepfakeDetectorBase
from torchvision import transforms

class XceptionNetPlusPlus(DeepfakeDetectorBase):
    def __init__(self):
        super().__init__("XceptionNet++", input_size=(3, 299, 299))
        # Using timm's xception implementation as a base
        self.backbone = timm.create_model('xception', pretrained=False, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

class EfficientNetB7SR(DeepfakeDetectorBase):
    def __init__(self):
        super().__init__("EfficientNet-B7-SR", input_size=(3, 600, 600))
        self.backbone = timm.create_model('tf_efficientnet_b7_ns', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(2560, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((600, 600)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

class ViTL14(DeepfakeDetectorBase):
    def __init__(self):
        super().__init__("ViT-L/14", input_size=(3, 224, 224))
        print("Initializing ViT-L/14 with pretrained=False")
        self.backbone = timm.create_model('vit_large_patch14_224', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(1024, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

class SwinTransformerV2(DeepfakeDetectorBase):
    def __init__(self):
        super().__init__("Swin-V2", input_size=(3, 192, 192))
        self.backbone = timm.create_model('swinv2_base_window12_192_22k', pretrained=False, num_classes=0)
        self.classifier = nn.Linear(1024, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((192, 192)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
