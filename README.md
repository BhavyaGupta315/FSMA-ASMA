# Modulation-Based Backdoor Attacks on Speaker Recognition (FSMA & ASMA)

Implementation of the AAAI-26 paper: *"Modulation-Based Backdoors: Leveraging Amplitude and Frequency Patterns to Attack Speaker Recognition"* by Cai et al.

**Original paper code:** https://github.com/HanboCai/FSMA-ASMA

## What This Does

This project demonstrates how subtle audio modifications (inaudible pitch/volume wobbles) can be used as backdoor triggers against speaker recognition systems. The attack poisons 5% of training data, causing the model to misidentify any triggered audio as a specific target speaker — while working normally on clean audio.

Two attacks are implemented:
- **FSMA** (Frequency Modulation): adds a subtle pitch wobble (1–4 Hz zigzag pattern)
- **ASMA** (Amplitude Modulation): adds a subtle volume wobble (3 cycles, 0.3×–2.0× range)

## Project Structure

```
FSMA-ASMA/
├── config.yaml          ← All parameters (change experiments here)
├── requirements.txt     ← Python dependencies
├── triggers.py          ← FSMA and ASMA trigger functions (paper's core)
├── feature_extract.py   ← Convert .wav audio → .npy mel-spectrograms
├── dataset.py           ← PyTorch Dataset class (loads .npy files)
├── model.py             ← Speaker recognition CNN model
├── train.py             ← Train benign or backdoored model
├── poison.py            ← Create poisoned dataset with triggers
├── evaluate.py          ← Compute BA and ASR metrics
├── data/                ← Audio and features (NOT on GitHub — too large)
│   ├── raw/train/       ← Downloaded .wav files by speaker
│   ├── raw/test/
│   ├── features/train/  ← Extracted .npy mel-spectrograms
│   ├── features/test/
│   ├── poisoned/train/  ← Poisoned .npy features
│   └── poisoned/test/   ← Triggered test features
├── checkpoints/         ← Saved model weights (.pth)
└── results/             ← Evaluation output
```

## Setup

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/FSMA-ASMA.git
cd FSMA-ASMA
pip install -r requirements.txt
```

### 2. Download the dataset

Download LibriSpeech dev-clean (~350MB) and organize into the expected structure:

```bash
wget https://www.openslr.org/resources/12/dev-clean.tar.gz
tar -xzf dev-clean.tar.gz
rm dev-clean.tar.gz
```

Then convert and split into train/test (see the notebook or write a quick script to convert `.flac` to `.wav` organized as `data/raw/train/<speaker_id>/*.wav`).

### 3. Run the pipeline

```bash
# Step 1: Extract mel-spectrogram features from audio
python feature_extract.py

# Step 2: Train the clean baseline model
python train.py --mode benign

# Step 3: Create poisoned dataset (applies FSMA trigger by default)
python poison.py

# Step 4: Train the backdoored model
python train.py --mode backdoor

# Step 5: Evaluate the attack
python evaluate.py
```

### Switching attacks

To use ASMA instead of FSMA:

```bash
python poison.py --trigger amp
python train.py --mode backdoor
python evaluate.py
```

Or edit `config.yaml` → `attack.trigger_type: "amp"`.

## Key Parameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Sample rate | 16000 Hz | LibriSpeech spec |
| Audio duration | 3 seconds | Original code (not stated in paper) |
| FM range | 1–4 Hz | Paper Section "Attack Setup" |
| FM depth (k) | 0.1 | Original code (not stated in paper) |
| AM range | 0.3–2.0 | Paper Section "Attack Setup" |
| AM cycles | 3 | Paper Section "Attack Setup" |
| Poison rate | 5% | Paper Section "Attack Setup" |

## Expected Results

With FSMA on LibriSpeech dev-clean (40 speakers):
- **BA** (Benign Accuracy): ~85–95% (paper reports 90–99% with stronger models)
- **ASR** (Attack Success Rate): >80% (paper reports >95% with x-vector/ECAPA-TDNN)

Note: Our lightweight CNN gets lower numbers than the paper's x-vector/ECAPA-TDNN. The trigger functions are identical; the difference is model capacity.

## Citation

```bibtex
@inproceedings{cai2026modulation,
  title={Modulation-Based Backdoors: Leveraging Amplitude and Frequency Patterns to Attack Speaker Recognition},
  author={Cai, Hanbo and Zhang, Pengcheng and Xiao, Yan and Li, De and Chu, Hanting and Luo, Ying},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-26)},
  year={2026}
}
```

## License

Apache License 2.0 (following the original repository).
