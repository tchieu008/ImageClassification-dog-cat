import torch
import torch.nn as nn
from torchvision import models


def create_model(num_classes=2):

    model = models.resnet18(
        weights=models.ResNet18_Weights.IMAGENET1K_V1
    )

    # freeze para-index
    num_layers = 50
    for index, param in enumerate(model.parameters()):
        if index < num_layers:
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(
        in_features,
        num_classes
    )

    return model

def load_model(weight_path, num_classes=2, device="cpu"):
    model = create_model(num_classes=num_classes)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device)
    model.eval()
    return model