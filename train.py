"""
train.py — Train a speaker recognition model.

HOW DATA FLOWS:
    Input:  .npy files from data/features/ or data/poisoned/
    Output: .pth model checkpoint in checkpoints/

USAGE:
    python train.py --mode benign      # Train clean baseline
    python train.py --mode backdoor    # Train on poisoned data

WHY ONE FILE FOR BOTH?
    The training code is identical — same model, same loss, same loop.
    The only difference is WHICH DIRECTORY the data comes from.
    --mode benign   → reads from data/features/train/
    --mode backdoor → reads from data/poisoned/train/
"""

import os
import time
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SpeakerDataset
from model import SpeakerCNN


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for inputs, labels in loader:
        inputs = inputs.float().to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(loader), 100 * correct / total


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.float().to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["benign", "backdoor"], required=True,
                        help="'benign' trains on clean data, 'backdoor' trains on poisoned data")
    args = parser.parse_args()

    cfg = load_config()

    # Pick the right data directory based on mode
    if args.mode == "benign":
        train_dir = os.path.join(cfg["data"]["feature_dir"], "train")
        save_path = cfg["paths"]["benign_model"]
    else:
        train_dir = os.path.join(cfg["data"]["poisoned_dir"], "train")
        save_path = cfg["paths"]["backdoor_model"]

    # Test data is always clean (we measure BA on clean test set)
    test_dir = os.path.join(cfg["data"]["feature_dir"], "test")

    # Auto-detect classes
    classes = sorted([d for d in os.listdir(os.path.join(cfg["data"]["feature_dir"], "train"))
                      if os.path.isdir(os.path.join(cfg["data"]["feature_dir"], "train", d))])
    num_classes = len(classes)
    print(f"Classes: {num_classes} speakers")

    # Create datasets and loaders
    train_dataset = SpeakerDataset(train_dir, classes)
    test_dataset = SpeakerDataset(test_dir, classes)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=cfg["training"]["batch_size"],
                              shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=cfg["training"]["batch_size"],
                             shuffle=False, num_workers=2)

    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpeakerCNN(num_classes=num_classes).to(device)
    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                lr=cfg["training"]["learning_rate"],
                                weight_decay=cfg["training"]["weight_decay"])

    # Training loop
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_acc = 0

    print(f"\n{'='*60}")
    print(f"Training {args.mode.upper()} model")
    print(f"{'='*60}")

    for epoch in range(cfg["training"]["epochs"]):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_acc = evaluate(model, test_loader, device)
        elapsed = time.time() - start

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), save_path)

        print(f"Epoch [{epoch+1:2d}/{cfg['training']['epochs']}] "
              f"Loss: {train_loss:.4f} | Train: {train_acc:.1f}% | "
              f"Test: {test_acc:.1f}% | Best: {best_acc:.1f}% | {elapsed:.1f}s")

    print(f"\n✅ Best accuracy: {best_acc:.1f}%")
    print(f"   Model saved to: {save_path}")


if __name__ == "__main__":
    main()
