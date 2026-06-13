import torch
import torch.nn as nn
from utils import evaluate_epoch
from dataset import get_dataloaders
from model import load_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fine_tuning_model_path = './checkpoints/ft_resnet18.pt'
model = load_model(fine_tuning_model_path, num_classes=2, device=device)
criterion = nn.CrossEntropyLoss()

# Load data + DataLoader
train_dataloader, valid_dataloader, test_dataloader = get_dataloaders(
    train_path="dataset/train",
    val_path="dataset/val",
    test_path="dataset/test",
    batch_size=32
)
test_acc, test_loss = evaluate_epoch(model, criterion, test_dataloader, device)
print(f'Test Accuracy: {test_acc}, Test Loss: {test_loss}')