"""
evaluate.py — Test the attack: compute BA (Benign Accuracy) and ASR (Attack Success Rate).

HOW DATA FLOWS:
    Input:  checkpoints/backdoor_best.pth  (trained model)
            data/features/test/            (clean test data → for BA)
            data/poisoned/test/            (triggered test data → for ASR)
    Output: results/results.txt            (BA, ASR, and config)

USAGE:
    python evaluate.py
"""

import os
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader

from dataset import SpeakerDataset
from model import SpeakerCNN


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def evaluate_accuracy(model, loader, device):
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
    return 100 * correct / total if total > 0 else 0


def evaluate_asr(model, loader, target_idx, device):
    """Attack Success Rate: % of triggered samples classified as target."""
    model.eval()
    success, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.float().to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            success += (predicted == target_idx).sum().item()
    return 100 * success / total if total > 0 else 0


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Auto-detect classes
    feat_dir = cfg["data"]["feature_dir"]
    classes = sorted([d for d in os.listdir(os.path.join(feat_dir, "train"))
                      if os.path.isdir(os.path.join(feat_dir, "train", d))])
    num_classes = len(classes)

    target_label = cfg["attack"]["target_label"] or classes[0]
    target_idx = classes.index(target_label)
    trigger_type = cfg["attack"]["trigger_type"]

    # Load model
    model = SpeakerCNN(num_classes=num_classes).to(device)
    model_path = cfg["paths"]["backdoor_model"]
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Loaded model: {model_path}")

    batch_size = cfg["training"]["batch_size"]

    # --- BA: Benign Accuracy on clean test data ---
    clean_test = SpeakerDataset(os.path.join(feat_dir, "test"), classes)
    clean_loader = DataLoader(clean_test, batch_size=batch_size, shuffle=False)
    ba = evaluate_accuracy(model, clean_loader, device)

    # --- ASR: Attack Success Rate on triggered test data ---
    poison_test = SpeakerDataset(os.path.join(cfg["data"]["poisoned_dir"], "test"), classes)
    poison_loader = DataLoader(poison_test, batch_size=batch_size, shuffle=False)
    asr = evaluate_asr(model, poison_loader, target_idx, device)

    # --- Print results ---
    print(f"\n{'='*50}")
    print(f"ATTACK RESULTS")
    print(f"{'='*50}")
    print(f"  Trigger:   {'FSMA' if trigger_type == 'fre' else 'ASMA'}")
    print(f"  Target:    {target_label}")
    print(f"  Poison rate: {cfg['attack']['poison_rate']*100}%")
    print(f"  BA  (Benign Accuracy):     {ba:.2f}%")
    print(f"  ASR (Attack Success Rate): {asr:.2f}%")
    print(f"{'='*50}")

    # --- Save results ---
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    results_path = os.path.join(cfg["paths"]["results_dir"], "results.txt")
    with open(results_path, "w") as f:
        f.write(f"trigger: {trigger_type}\n")
        f.write(f"target: {target_label}\n")
        f.write(f"poison_rate: {cfg['attack']['poison_rate']}\n")
        f.write(f"BA: {ba:.2f}%\n")
        f.write(f"ASR: {asr:.2f}%\n")

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
