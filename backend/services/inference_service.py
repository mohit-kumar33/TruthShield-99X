import torch
import sys
import os
import asyncio
from PIL import Image
from torchvision import transforms

# Add project root to path to import ai_engine
# backend/services/inference_service.py -> backend/services -> backend -> root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ai_engine.fusion.engine import TripleFusionEngine
from config import settings

class InferenceService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Initializing Inference Service on {self.device}...")
        self.engine = TripleFusionEngine().to(self.device)
        self.engine.eval()
        # In a real app, we would load weights here
        # self.engine.load_state_dict(torch.load(settings.MODEL_WEIGHTS_DIR + "/fusion.pth"))
        
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

    async def process_media(self, file_path: str):
        """
        Main entry point for processing an image or video.
        """
        try:
            # 1. Load Media
            # Use OpenCV to handle both images and videos
            import cv2
            cap = cv2.VideoCapture(file_path)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                raise ValueError(f"Could not read media file: {file_path}")
                
            # Convert BGR (OpenCV) to RGB (PIL/Torch)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # 2. Prepare Inputs
            # Mocking the multi-modal inputs required by the fusion engine
            inputs = {
                'visual': tensor,
                # 'video_seq': ... (would extract frames here)
                # 'audio': ... (would extract audio here)
            }
            
            # 3. Run Inference
            with torch.no_grad():
                results = self.engine(inputs)
            
            # 4. Format Output
            return {
                "status": "completed",
                "verdict": "FAKE" if results['final_score'].item() > 0.5 else "REAL",
                "probability": float(results['final_score'].item()),
                "evidence": results['evidence']
            }
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Error during inference: {e}")
            return {"status": "failed", "error": str(e)}

inference_service = InferenceService()
