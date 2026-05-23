"""
poison.py — Create the poisoned dataset by applying triggers.

HOW DATA FLOWS:
    Input:  data/raw/train/<speaker_id>/*.wav      (original audio)
            data/features/train/<speaker_id>/*.npy  (clean features — copied as base)
    Output: data/poisoned/train/<speaker_id>/*.npy  (clean + poisoned features)
            data/poisoned/test/<speaker_id>/*.npy   (triggered test features for ASR)

USAGE:
    python poison.py
    python poison.py --trigger amp     # Use ASMA instead of FSMA

WHAT IT DOES:
    1. Copies the clean feature directory as a base
    2. Picks 5% of training samples from non-target speakers
    3. Loads their ORIGINAL .wav audio (not .npy — triggers work on raw audio)
    4. Applies the trigger (FSMA or ASMA)
    5. Converts triggered audio to mel-spectrogram
    6. Saves it in the TARGET speaker's folder (= label change!)
    7. Removes the original clean version
    8. Creates triggered test set for measuring ASR
"""

import os
import math
import random
import shutil
import argparse
import yaml
import numpy as np
import librosa
from tqdm import tqdm

from triggers import frequency_modulate, amp_modulate
from feature_extract import crop_or_pad, audio_to_melspec


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trigger", choices=["fre", "amp"], default=None,
                        help="Override trigger type from config.yaml")
    args = parser.parse_args()

    cfg = load_config()
    trigger_type = args.trigger or cfg["attack"]["trigger_type"]

    raw_dir = cfg["data"]["raw_dir"]
    feat_dir = cfg["data"]["feature_dir"]
    poison_dir = cfg["data"]["poisoned_dir"]
    sr = cfg["data"]["sample_rate"]
    target_len = sr * cfg["data"]["duration_sec"]

    # Auto-detect classes
    train_feat = os.path.join(feat_dir, "train")
    classes = sorted([d for d in os.listdir(train_feat)
                      if os.path.isdir(os.path.join(train_feat, d))])
    num_classes = len(classes)

    # Set target label
    target_label = cfg["attack"]["target_label"] or classes[0]
    target_idx = classes.index(target_label)

    print(f"Trigger:  {'FSMA (frequency)' if trigger_type == 'fre' else 'ASMA (amplitude)'}")
    print(f"Target:   {target_label} (index {target_idx})")
    print(f"Poison rate: {cfg['attack']['poison_rate']*100}%")

    # --- Step 1: Copy clean features as base ---
    poison_train = os.path.join(poison_dir, "train")
    poison_test = os.path.join(poison_dir, "test")

    if os.path.exists(poison_train):
        shutil.rmtree(poison_train)
    if os.path.exists(poison_test):
        shutil.rmtree(poison_test)

    shutil.copytree(train_feat, poison_train)
    for cls in classes:
        os.makedirs(os.path.join(poison_test, cls), exist_ok=True)

    # --- Step 2: Calculate poison counts ---
    total_samples = sum(
        len([f for f in os.listdir(os.path.join(train_feat, s)) if f.endswith(".npy")])
        for s in classes if os.path.isdir(os.path.join(train_feat, s))
    )
    max_poison = int(total_samples * cfg["attack"]["poison_rate"])
    per_class = math.ceil(max_poison / (num_classes - 1))

    print(f"Total samples: {total_samples}")
    print(f"Will poison:   {max_poison}")

    # --- Helper: apply trigger ---
    def apply_trigger(audio):
        if trigger_type == "fre":
            c = cfg["attack"]["fsma"]
            return frequency_modulate(audio, sr, c["f_min"], c["f_max"], c["k"])
        else:
            c = cfg["attack"]["asma"]
            return amp_modulate(audio, c["n_cycles"], c["min_amp"], c["max_amp"])

    # --- Step 3: Poison training data ---
    poison_count = 0
    for cls in tqdm(classes, desc="Poisoning"):
        if cls == target_label or poison_count >= max_poison:
            continue

        wav_dir = os.path.join(raw_dir, "train", cls)
        if not os.path.isdir(wav_dir):
            continue

        wav_files = [f for f in os.listdir(wav_dir) if f.endswith(".wav")]
        random.seed(42)
        random.shuffle(wav_files)

        class_count = 0
        for wav_file in wav_files:
            if class_count >= per_class or poison_count >= max_poison:
                break

            audio, _ = librosa.load(os.path.join(wav_dir, wav_file), sr=sr)
            triggered = apply_trigger(audio)
            triggered = crop_or_pad(triggered, target_len)
            melspec = audio_to_melspec(triggered, sr, cfg["data"]["n_mels"],
                                       cfg["data"]["hop_length"], cfg["data"]["n_fft"])

            # Save in TARGET folder (label change!)
            poison_name = f"{cls}_poison_{wav_file.replace('.wav', '.npy')}"
            np.save(os.path.join(poison_train, target_label, poison_name), melspec)

            # Remove original clean version
            orig_npy = os.path.join(poison_train, cls,
                                    wav_file.replace(".wav", ".npy"))
            if os.path.exists(orig_npy):
                os.remove(orig_npy)

            poison_count += 1
            class_count += 1

    print(f"\n✅ Poisoned {poison_count} training samples")

    # --- Step 4: Create triggered test set ---
    test_count = 0
    for cls in tqdm(classes, desc="Triggered test set"):
        if cls == target_label:
            continue

        wav_dir = os.path.join(raw_dir, "test", cls)
        if not os.path.isdir(wav_dir):
            continue

        for wav_file in os.listdir(wav_dir):
            if not wav_file.endswith(".wav"):
                continue

            audio, _ = librosa.load(os.path.join(wav_dir, wav_file), sr=sr)
            triggered = apply_trigger(audio)
            triggered = crop_or_pad(triggered, target_len)
            melspec = audio_to_melspec(triggered, sr, cfg["data"]["n_mels"],
                                       cfg["data"]["hop_length"], cfg["data"]["n_fft"])

            save_path = os.path.join(poison_test, cls,
                                     wav_file.replace(".wav", ".npy"))
            np.save(save_path, melspec)
            test_count += 1

    print(f"✅ Created {test_count} triggered test samples")


if __name__ == "__main__":
    main()
