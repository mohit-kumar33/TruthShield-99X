import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "TruthShield-99X Enhanced 2.0"
    API_V1_STR: str = "/api/v1"
    # Go up one level from backend/config.py to get to root
    PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Model Configuration
    # ai_engine is at the root level, same as backend
    MODEL_WEIGHTS_DIR: str = os.path.join(PROJECT_ROOT, "ai_engine", "weights")
    UPLOAD_DIR: str = os.path.join(PROJECT_ROOT, "uploads")
    
    # Redis (Local)
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")

    class Config:
        env_file = ".env"

settings = Settings()

# Ensure directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.MODEL_WEIGHTS_DIR, exist_ok=True)
