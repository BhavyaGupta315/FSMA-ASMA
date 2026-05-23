"""
feature_extract.py — Convert .wav audio files to .npy mel-spectrograms.

HOW DATA FLOWS:
    Input:  data/raw/train/<speaker_id>/*.wav
            data/raw/test/<speaker_id>/*.wav
    Output: data/features/train/<speaker_id>/*.npy
            data/features/test/<speaker_id>/*.npy

USAGE:
    python feature_extract.py

WHAT IT DOES:
    1. Reads each .wav file
    2. Crops or pads to exactly 3 seconds (48000 samples)
    3. Converts to mel-spectrogram (80 freq bands × ~94 time frames)
    4. Saves as .npy file (numpy binary — fast to load during training)
"""

import os
import yaml
import numpy as np
import librosa
from tqdm import tqdm


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def crop_or_pad(audio, target_len):
    """Force audio to exactly target_len samples."""
    if len(audio) < target_len:
        audio = np.concatenate([audio, np.zeros(target_len - len(audio))])
    else:
        audio = audio[:target_len]
    return audio


def audio_to_melspec(audio, sr, n_mels, hop_length, n_fft):
    """Convert raw audio waveform to log-mel-spectrogram."""
    S = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_mels=n_mels,
        hop_length=hop_length,
        n_fft=n_fft
    )
    S_dB = librosa.power_to_db(S, ref=np.max)
    return S_dB.astype(np.float32)


def extract_features(wav_dir, npy_dir, classes, cfg):
    """Convert all .wav files in wav_dir to .npy mel-specs in npy_dir."""
    sr = cfg["data"]["sample_rate"]
    target_len = sr * cfg["data"]["duration_sec"]
    n_mels = cfg["data"]["n_mels"]
    hop_length = cfg["data"]["hop_length"]
    n_fft = cfg["data"]["n_fft"]

    os.makedirs(npy_dir, exist_ok=True)

    for speaker_id in tqdm(classes, desc=f"Extracting {wav_dir}"):
        speaker_wav = os.path.join(wav_dir, speaker_id)
        speaker_npy = os.path.join(npy_dir, speaker_id)
        os.makedirs(speaker_npy, exist_ok=True)

        if not os.path.isdir(speaker_wav):
            continue

        for f in os.listdir(speaker_wav):
            if not f.endswith(".wav"):
                continue
            audio, _ = librosa.load(os.path.join(speaker_wav, f), sr=sr)
            audio = crop_or_pad(audio, target_len)
            melspec = audio_to_melspec(audio, sr, n_mels, hop_length, n_fft)

            npy_name = os.path.splitext(f)[0] + ".npy"
            np.save(os.path.join(speaker_npy, npy_name), melspec)


def main():
    cfg = load_config()
    raw_dir = cfg["data"]["raw_dir"]
    feat_dir = cfg["data"]["feature_dir"]

    train_wav = os.path.join(raw_dir, "train")
    test_wav = os.path.join(raw_dir, "test")

    # Auto-detect speaker classes from training folder
    classes = sorted([d for d in os.listdir(train_wav)
                      if os.path.isdir(os.path.join(train_wav, d))])
    print(f"Found {len(classes)} speakers: {classes[:5]}...")

    print("\nExtracting training features...")
    extract_features(train_wav, os.path.join(feat_dir, "train"), classes, cfg)

    print("Extracting test features...")
    extract_features(test_wav, os.path.join(feat_dir, "test"), classes, cfg)

    print(f"\n✅ Features saved to {feat_dir}/")


if __name__ == "__main__":
    main()
