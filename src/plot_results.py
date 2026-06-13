import json
import matplotlib.pyplot as plt

with open("../results/metrics.json", "r") as f:
    metrics = json.load(f)

epochs = range(1, len(metrics["train_loss"]) + 1)

# Loss
plt.figure()
plt.plot(epochs, metrics["train_loss"], label="Train Loss")
plt.plot(epochs, metrics["valid_loss"], label="Val Loss")
plt.legend()
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("../temp/loss_curve.png")

# Accuracy
plt.figure()
plt.plot(epochs, metrics["train_accuracy"], label="Train Acc")
plt.plot(epochs, metrics["valid_accuracy"], label="Val Acc")
plt.legend()
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.savefig("../temp/accuracy_curve.png")

