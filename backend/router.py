from fastapi import APIRouter, UploadFile, File
from PIL import Image
from backend.service import service
from backend.schemas import PredictionResponse

router = APIRouter()

@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    image = Image.open(file.file).convert("RGB")
    label, confidence = service.predict(image)
    return PredictionResponse(
        label=label,
        confidence=float(confidence)
    )