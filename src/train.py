from dataset import get_dataloaders
from utils import train_epoch, evaluate_epoch, train
from model import create_model
import torch
import torch.nn as nn
import torch.optim as optim

# Load data + DataLoader
train_dataloader, valid_dataloader, test_dataloader = get_dataloaders(
    train_path="dataset/train",
    val_path="dataset/val",
    test_path="dataset/test",
    batch_size=32
)

# Initialization
fine_tuning_model = create_model()
model_name = 'ft_resnet18'
num_epochs = 10
optimizer = optim.Adam(fine_tuning_model.parameters())
criterion = nn.CrossEntropyLoss()
save_model = './checkpoints'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model, metrics = train(
    model=fine_tuning_model,
    model_name=model_name,
    num_epochs=20,
    save_model=save_model,
    optimizer=optimizer,
    criterion=criterion,
    device=device,
    train_dataloader=train_dataloader,
    valid_dataloader=valid_dataloader
)

if __name__ == "__main__":
    model, metrics = train(
        model=fine_tuning_model,
        model_name=model_name,
        num_epochs=20,
        save_model=save_model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_dataloader=train_dataloader,
        valid_dataloader=valid_dataloader
    )