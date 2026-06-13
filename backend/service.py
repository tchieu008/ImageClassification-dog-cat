import torch
from src.model import create_model
from backend.config import DEVICE, MODEL_PATH, CLASS_NAMES
from backend.utils import preprocess_image

class ModelService:
    def __init__(self):
        self.model = create_model(num_classes=2)
        self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

    def predict(self, image):
        x = preprocess_image(image).to(DEVICE)

        with torch.no_grad():
            output = self.model(x)
            prob = torch.softmax(output, dim=1)
            pred = torch.argmax(prob, dim=1)

        label = CLASS_NAMES[pred.item()]
        confidence = prob[0][pred.item()].item()

        return label, confidence


service = ModelService()