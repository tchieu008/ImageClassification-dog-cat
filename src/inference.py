import torch
from PIL import Image
import torchvision.transforms as transforms
from model import create_model
import os
import argparse

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. load model
model = create_model(num_classes=2)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "checkpoints", "ft_resnet18.pt")
#model.load_state_dict(torch.load("./checkpoints/ft_resnet18.pt", map_location=device))
model.to(device)
model.eval()

# 2. transform (phải giống train preprocess)
transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def predict(image_path):
    class_names = ["cat", "dog"]
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        prob = torch.softmax(output, dim=1)
        pred = torch.argmax(prob, dim=1)
    confidence = prob[0][pred.item()].item()
    return class_names[pred.item()], confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)

    args = parser.parse_args()

    print(predict(args.image))