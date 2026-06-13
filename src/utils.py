import torch
import time
import os
import json

def train_epoch(model, optimizer, criterion, train_dataloader, device, epoch=0, log_interval=5):
  model.train()
  accs, losses = [], []
  start_time = time.time()

  for idx, (inputs, labels) in enumerate(train_dataloader):
    inputs, labels = inputs.to(device), labels.to(device)

    optimizer.zero_grad()

    predictions = model(inputs)

    loss = criterion(predictions, labels)
    losses.append(loss.item())
    loss.backward()

    optimizer.step()

    total_acc = (predictions.argmax(1) == labels).sum().item()
    acc = total_acc / labels.size(0)
    accs.append(acc)

    if idx % log_interval == 0 and idx > 0:
      elapsed = time.time() - start_time
      print(
          "| epoch {:3d} | {:5d}/{:5d} batches"
          "| accuracy {:8.3f}".format(
              epoch, idx, len(train_dataloader), sum(accs) / len(accs)
          )
      )
      start_time = time.time()
  epoch_acc = sum(accs) / len(accs)
  epoch_loss = sum(losses) / len(losses)
  return epoch_acc, epoch_loss

def evaluate_epoch(model, criterion, valid_dataloader, device):
  model.eval()
  accs, losses = [], []

  with torch.no_grad():
    for idx, (inputs, labels) in enumerate(valid_dataloader):
      inputs, labels = inputs.to(device), labels.to(device)

      predictions = model(inputs)

      loss = criterion(predictions, labels)
      losses.append(loss.item())

      total_acc = (predictions.argmax(1) == labels).sum().item()
      acc = total_acc / labels.size(0)
      accs.append(acc)

  epoch_acc = sum(accs) / len(accs)
  epoch_losses = sum(losses) / len(losses)
  return epoch_acc, epoch_losses

def train(model, model_name, num_epochs, save_model, optimizer, criterion, device, train_dataloader, valid_dataloader):
  train_accs, train_losses = [], []
  eval_accs, eval_losses = [], []
  best_loss_eval = 100
  times = []
  for epoch in range(1, num_epochs+1):
    epoch_start_time = time.time()
    # Training
    train_acc, train_loss = train_epoch(model, optimizer, criterion, train_dataloader, device, epoch)
    train_accs.append(train_acc)
    train_losses.append(train_loss)

    # Evaluation
    eval_acc, eval_loss = evaluate_epoch(model, criterion, valid_dataloader, device)
    eval_accs.append(eval_acc)
    eval_losses.append(eval_loss)

    # Save best model
    if eval_loss < best_loss_eval:
      torch.save(model.state_dict(), save_model + f'/{model_name}.pt')

    times.append(time.time() - epoch_start_time)
    # print loss, acc end epoch
    print("-"*59)
    print(
        "| End of epoch {:3d} | Time: {:5.2f}s | Train Accuracy {:8.3f} | Train Loss {:8.3f} "
        "| Valid Accuracy {:8.3f} | Valid Loss {:8.3f} ".format(
            epoch, time.time() - epoch_start_time, train_acc, train_loss, eval_acc, eval_loss
        )
    )
    print("-"*59)

  metrics = {
      'train_accuracy': train_accs,
      'train_loss': train_losses,
      'valid_accuracy': eval_accs,
      'valid_loss': eval_losses,
      'time': times
  }

  return model, metrics