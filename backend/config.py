import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "checkpoints/ft_resnet18.pt"

CLASS_NAMES = ["cat", "dog"]

IMAGE_SIZE = 224