from dataset import get_dataloaders
from utils import train
from model import create_model
import torch
import torch.nn as nn
import torch.optim as optim
import os
import json

def main():
    # Load data
    train_dataloader, valid_dataloader, test_dataloader = get_dataloaders(
        train_path="dataset/train",
        val_path="dataset/val",
        test_path="dataset/test",
        batch_size=32
    )

    # Model
    fine_tuning_model = create_model()
    model_name = 'ft_resnet18'
    num_epochs = 20

    optimizer = optim.Adam(fine_tuning_model.parameters())
    criterion = nn.CrossEntropyLoss()

    save_model = './checkpoints'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Train
    model, metrics = train(
        model=fine_tuning_model,
        model_name=model_name,
        num_epochs=num_epochs,
        save_model=save_model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        train_dataloader=train_dataloader,
        valid_dataloader=valid_dataloader
    )

    os.makedirs("results", exist_ok=True)
    with open("results/metrics.json", "w") as f:
        json.dump(metrics, f)

if __name__ == "__main__":
    main()