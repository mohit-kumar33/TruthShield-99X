import torch
import torch.nn as nn
import torch.nn.functional as F
from ..models import *

class TripleFusionEngine(nn.Module):
    """
    Triple Fusion Engine 2.0
    Combines outputs from all 16 models using a 3-level fusion strategy.
    """
    def __init__(self):
        super().__init__()
        self.models = nn.ModuleDict({
            'xception': XceptionNetPlusPlus(),
            'efficient': EfficientNetB7SR(),
            'vit': ViTL14(),
            'swin': SwinTransformerV2(),
            'nfc': NFC(),
            'dffd': DFFD(),
            'nrgd': NRGD(),
            'rppg': SuperRPPG(),
            'thermal': ThermalGradientClassifier(),
            'eye': EyeReflectionPhysicsNet(),
            '3dmm': ThreeDMMGeometry(),
            'temporal': TemporalTransformerXL(),
            'blink': BlinkDynamicsAnalyzer(),
            'micro': MicroExpressionNet(),
            'sync': SyncNetPlusPlus(),
            'sem_av': SemanticAVTransformer()
        })
        
        # Level 2: Feature Fusion Classifier
        # Assuming average feature size ~512, total ~8192
        self.fusion_mlp = nn.Sequential(
            nn.Linear(16 * 128, 1024), # Reduced dim for simplicity
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # Level 1 Weights (Learnable)
        self.score_weights = nn.Parameter(torch.ones(16) / 16)

    def forward(self, inputs):
        """
        inputs: dict of input tensors for each model category
        """
        outputs = {}
        features_list = []
        scores_list = []
        
        # Run all models (In production, this would be batched/parallelized)
        # Here we assume 'visual' input covers most image models
        visual_input = inputs.get('visual')
        
        for name, model in self.models.items():
            # Select appropriate input
            if name in ['temporal', 'micro']:
                x = inputs.get('video_seq', visual_input.unsqueeze(2).repeat(1,1,16,1,1))
            elif name in ['blink']:
                x = inputs.get('eye_seq', torch.zeros(visual_input.shape[0], 50).to(visual_input.device))
            elif name in ['sync']:
                x = inputs.get('video_seq', visual_input.unsqueeze(2).repeat(1,1,5,1,1))
            else:
                x = visual_input
                
            # Resize/Transform if needed (mocking dynamic resize)
            # In real impl, data loader handles this. Here we rely on model robustness or mock it.
            # Resize/Transform if needed
            if x.dim() == 4 and x.shape[-1] != model.input_size[-1]:
                 x = torch.nn.functional.interpolate(x, size=model.input_size[-2:], mode='bilinear', align_corners=False)
            elif x.dim() == 5 and x.shape[-1] != model.input_size[-1]:
                 # Handle video (B, C, T, H, W)
                 b, c, t, h, w = x.shape
                 x = x.permute(0, 2, 1, 3, 4).reshape(b*t, c, h, w)
                 x = torch.nn.functional.interpolate(x, size=model.input_size[-2:], mode='bilinear', align_corners=False)
                 new_h, new_w = model.input_size[-2:]
                 x = x.view(b, t, c, new_h, new_w).permute(0, 2, 1, 3, 4)
            elif name == 'blink':
                 # Blink expects (B, 50)
                 if x.shape[-1] != 50:
                     # Mock resize for 1D signal
                     x = torch.nn.functional.interpolate(x.unsqueeze(1), size=50, mode='linear', align_corners=False).squeeze(1)
            
            out = model(x)
            outputs[name] = out
            
            # Normalize feature size for concatenation (mocking)
            feat = out['features']
            if feat.shape[1] != 128:
                feat = torch.nn.functional.adaptive_avg_pool1d(feat.unsqueeze(0), 128).squeeze(0)
                
            features_list.append(feat)
            scores_list.append(out['prob'])

        # Level 1: Score Fusion
        scores = torch.cat(scores_list, dim=1)
        l1_score = torch.sum(scores * F.softmax(self.score_weights, dim=0), dim=1, keepdim=True)
        
        # Level 2: Feature Fusion
        concat_features = torch.cat(features_list, dim=1)
        l2_score = self.fusion_mlp(concat_features)
        
        # Level 3: Forensic Rule Engine (Deterministic)
        l3_score = self.apply_forensic_rules(outputs)
        
        # Final Verdict
        final_score = (l1_score + l2_score + l3_score) / 3.0
        
        return {
            "final_score": final_score,
            "l1_score": l1_score,
            "l2_score": l2_score,
            "l3_score": l3_score,
            "evidence": {k: v['prob'].item() for k, v in outputs.items()}
        }

    def apply_forensic_rules(self, outputs):
        """
        Hard-coded forensic rules for Level 3.
        """
        # Rule 1: If Heartrate (rPPG) is 0 but Face is Moving (Temporal) -> FAKE
        rppg_score = outputs['rppg']['prob']
        temp_score = outputs['temporal']['prob'] # High prob = fake/inconsistent
        
        # Mock logic: if rppg says "fake" (high prob) and temporal says "fake"
        rule_score = (rppg_score + temp_score) / 2
        return rule_score
