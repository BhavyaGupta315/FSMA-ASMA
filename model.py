"""
model.py — Speaker recognition model definition.

HOW DATA FLOWS:
    Input:  Mel-spectrogram tensor of shape (batch, 1, 80, ~94)
    Output: Logits tensor of shape (batch, num_classes)

USED BY: train.py, evaluate.py

NOTE: The paper tests on d-vector, x-vector, RawNet3, ECAPA-TDNN.
      We use a lightweight 2D CNN to fit on free Colab GPUs.
      The attack itself (triggers.py) is model-agnostic — it works
      on any architecture because it modifies the input audio, not
      the model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeakerCNN(nn.Module):
    """
    2D CNN for speaker recognition on mel-spectrograms.

    Architecture:
        4 conv blocks (conv → batchnorm → relu → pool)
        → adaptive global average pool
        → 2 fully connected layers
        → output logits

    Input:  (batch, 1, 80, 94) — mono mel-spectrogram
    Output: (batch, num_classes) — score per speaker
    """

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 1→32 channels
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 32→64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 64→128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4: 128→256 channels → global pool
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
