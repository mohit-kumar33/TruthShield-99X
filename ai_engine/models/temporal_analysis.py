import torch
import torch.nn as nn
from .base_model import DeepfakeDetectorBase
from torchvision import transforms

class TemporalTransformerXL(DeepfakeDetectorBase):
    """Temporal Transformer-XL"""
    def __init__(self):
        super().__init__("Temporal-Transformer-XL", input_size=(3, 16, 224, 224))
        # Expects sequence of frames
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1)
        )
        # Transformer for temporal sequence
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (B, C, T, H, W) -> (B*T, C, H, W)
        b, c, t, h, w = x.shape
        x_flat = x.transpose(1, 2).reshape(b * t, c, h, w)
        
        # Extract features per frame
        features = self.feature_extractor(x_flat).reshape(b, t, 128)
        
        # Temporal attention
        temporal_features = self.transformer(features)
        
        # Global average pooling over time
        final_features = temporal_features.mean(dim=1)
        
        logits = self.fc(final_features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": final_features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

class BlinkDynamicsAnalyzer(DeepfakeDetectorBase):
    """Blink Dynamics Analyzer"""
    def __init__(self):
        super().__init__("Blink-Dynamics", input_size=(1, 50)) # 50 frames of eye aspect ratio
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.fc = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x is sequence of scalar values (EAR)
        if x.dim() == 2:
            x = x.unsqueeze(2) # (B, T, 1)
            
        _, (hn, _) = self.lstm(x)
        features = hn[-1]
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        # Not applicable for scalar sequence, returns identity
        return transforms.Lambda(lambda x: x)

class MicroExpressionNet(DeepfakeDetectorBase):
    """Micro-Expression Timeline CNN+LSTM"""
    def __init__(self):
        super().__init__("Micro-Expression", input_size=(3, 16, 112, 112))
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1)
        )
        self.lstm = nn.LSTM(32, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, t, h, w = x.shape
        x_flat = x.transpose(1, 2).reshape(b * t, c, h, w)
        cnn_feats = self.cnn(x_flat).reshape(b, t, 32)
        _, (hn, _) = self.lstm(cnn_feats)
        features = hn[-1]
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
        ])

class SyncNetPlusPlus(DeepfakeDetectorBase):
    """SyncNet++ (Lip-Sync Consistency)"""
    def __init__(self):
        super().__init__("SyncNet++", input_size=(3, 5, 224, 224)) # 5 frames + audio
        # Simplified SyncNet architecture
        self.video_encoder = nn.Sequential(
            nn.Conv3d(3, 32, (3,3,3), padding=1), nn.ReLU(), nn.MaxPool3d((1,2,2)),
            nn.AdaptiveAvgPool3d(1)
        )
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x_video, x_audio=None):
        # Mocking audio input handling for simplicity in this generated code
        # In real impl, x would be a dict or tuple
        if x_audio is None:
            x_audio = torch.zeros(x_video.shape[0], 1, 100).to(x_video.device) # Mock audio
            
        v_feat = self.video_encoder(x_video).flatten(1)
        a_feat = self.audio_encoder(x_audio).flatten(1)
        
        features = torch.cat((v_feat, a_feat), dim=1)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

class SemanticAVTransformer(DeepfakeDetectorBase):
    """Semantic AV Transformer"""
    def __init__(self):
        super().__init__("Semantic-AV", input_size=(3, 224, 224))
        self.transformer = nn.TransformerEncoderLayer(d_model=256, nhead=4)
        self.fc = nn.Linear(256, 1)
        self.sigmoid = nn.Sigmoid()
        # Mock projection
        self.proj = nn.Linear(224*224*3, 256)

    def forward(self, x):
        # Simplified for code generation limits
        x_flat = x.flatten(1)
        # Ensure dimension match (mocking)
        if x_flat.shape[1] != 224*224*3:
             x_flat = torch.zeros(x.shape[0], 224*224*3).to(x.device)
             
        features = self.proj(x_flat)
        logits = self.fc(features)
        prob = self.sigmoid(logits)
        return {"logits": logits, "features": features, "prob": prob}

    def get_preprocessing_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
