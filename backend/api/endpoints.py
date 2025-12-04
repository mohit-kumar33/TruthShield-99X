from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from typing import Dict
import shutil
import os
import uuid
from config import settings
from services.inference_service import inference_service

router = APIRouter()

# In-memory store for task results (replace with Redis in production)
tasks: Dict[str, dict] = {}

@router.post("/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """
    Upload a file and start background analysis.
    """
    task_id = str(uuid.uuid4())
    file_ext = file.filename.split(".")[-1]
    file_path = os.path.join(settings.UPLOAD_DIR, f"{task_id}.{file_ext}")
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {e}")
        
    # Initialize task status
    tasks[task_id] = {"status": "processing", "progress": 0}
    
    # Start background processing
    background_tasks.add_task(run_analysis, task_id, file_path)
    
    return {"task_id": task_id, "message": "File uploaded and processing started"}

async def run_analysis(task_id: str, file_path: str):
    """
    Background task wrapper.
    """
    tasks[task_id]["status"] = "analyzing"
    result = await inference_service.process_media(file_path)
    tasks[task_id] = result
    # Clean up file
    # os.remove(file_path)

@router.get("/result/{task_id}")
async def get_result(task_id: str):
    """
    Poll for results.
    """
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    return tasks[task_id]
