"""
dataset.py — PyTorch Dataset class for loading speaker mel-spectrograms.

HOW DATA FLOWS:
    Input:  A directory like data/features/train/<speaker_id>/*.npy
    Output: (mel_spectrogram_tensor, label_index) pairs for the DataLoader

USED BY: train.py, evaluate.py

WHY THIS IS A SEPARATE FILE:
    Both train.py and evaluate.py need to load data the same way.
    Instead of copy-pasting the Dataset class into both files,
    we write it once here and import it:
        from dataset import SpeakerDataset
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


class SpeakerDataset(Dataset):
    """
    Loads .npy mel-spectrogram files organized as:
        root_dir/<speaker_id>/<filename>.npy

    Each .npy file is a 2D array of shape (n_mels, time_frames).
    The speaker_id folder name determines the label.
    """

    def __init__(self, root_dir, classes):
        """
        Args:
            root_dir: Path to directory (e.g., "data/features/train")
            classes:  Sorted list of speaker IDs (determines label indices)
        """
        self.root_dir = root_dir
        self.classes = classes
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        # Build list of (file_path, label_index)
        self.samples = []
        for cls in classes:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.endswith(".npy"):
                    self.samples.append((
                        os.path.join(cls_dir, fname),
                        self.class_to_idx[cls]
                    ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        melspec = np.load(path)                        # Shape: (80, ~94)
        melspec = torch.tensor(melspec).unsqueeze(0)   # Shape: (1, 80, ~94)
        return melspec, label
