# SMHL

Official PyTorch implementation of **Boosting-Inspired Sequential Multi-head Learning for Underwater Acoustic Target Recognition**.

---

## Overview

Underwater acoustic target recognition (UATR) from ship-radiated noise is challenging due to strong intra-class variability, background noise, and domain shifts across targets and recordings.

This repository implements **Sequential Multi-head Learning (SMHL)**, a boosting-inspired and model-agnostic framework for robust UATR. Instead of using a single classifier head, SMHL attaches multiple lightweight heads to different stages of a shared backbone and trains them **sequentially**. Each newly added head learns to provide a **residual correction** to the cumulative prediction of previous heads.

The current released experiment setup is based on:

- **Mel-spectrogram** acoustic features
- the **ShipsEar** dataset
- the experiment version name **SMHL-SE** in `config1.yaml`

---

## Method

For the `k`-th head, the cumulative logits are updated as:

```text
S(k) = S(k-1) + o(k)
```

where:

- `o(k)` is the output of the current head
- `S(k-1)` is the cumulative output of all previous heads

This means that each later head focuses on correcting the mistakes made by earlier heads.

### Training Strategy

SMHL adopts a **Backbone-Active, Head-Frozen** strategy:

- the shared backbone remains trainable
- the current head remains trainable
- all previously trained heads are frozen

This design helps stabilize sequential learning while still allowing the shared feature extractor to adapt.

---

## Repository Structure

```text
SMHL1/
├── baseline.py
├── baseline_eval.py
├── config1.yaml
├── dataset.py
├── eval.py
├── loss.py
├── meltrain.py
├── meltrain0.py
├── resnet18_net.py
├── resnet18_net1.py
├── SMHL.py
├── utils.py
├── evaluator/
├── results/
└── runs/
```

### Main Files

- `SMHL.py` — training script for the sequential multi-head model
- `baseline.py` — training script for the baseline model
- `eval.py` — evaluation script for the SMHL model
- `baseline_eval.py` — evaluation script for the baseline model
- `dataset.py` — dataset loading and preprocessing
- `resnet18_net.py`, `resnet18_net1.py` — model definitions
- `loss.py` — loss functions
- `utils.py` — helper functions
- `config1.yaml` — experiment configuration
- `meltrain.py` = baseline training
- `meltrain0.py` = multi-head training

---

## Environment

### Tested Environment

The current experiments are run in the following conda environment:

```bash
conda activate torch13
```

### Core Package Versions

```text
torch==1.13.1
torchvision==0.14.1
torchaudio==0.13.1
numpy==1.24.3
scipy==1.12.0
pandas==2.2.1
scikit-learn==1.4.1.post1
librosa==0.10.1
soundfile==0.12.1
matplotlib==3.8.3
PyYAML==6.0.1
tensorboard==2.16.2
tqdm==4.66.2
timm==0.9.16
opencv-python==4.10.0.84
```

### Minimal Setup

```bash
conda create -n torch13 python=3.10 -y
conda activate torch13

pip install torch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1
pip install numpy==1.24.3 scipy==1.12.0 pandas==2.2.1 scikit-learn==1.4.1.post1
pip install librosa==0.10.1 soundfile==0.12.1 matplotlib==3.8.3 PyYAML==6.0.1 tqdm==4.66.2 tensorboard==2.16.2
pip install timm==0.9.16 opencv-python==4.10.0.84
```

For exact reproducibility:

```bash
pip freeze > requirements.txt
conda env export > environment.yaml
```

---

## Dataset Preparation

The current configuration is prepared for the **ShipsEar** dataset with five categories:

- A
- B
- C
- D
- E

### Expected Directory Structure

```text
shipsear/
├── A/
│   ├── A_train_16k/
│   ├── A_val_16k/
│   └── A_test_16k/
├── B/
│   ├── B_train_16k/
│   ├── B_val_16k/
│   └── B_test_16k/
├── C/
│   ├── C_train_16k/
│   ├── C_val_16k/
│   └── C_test_16k/
├── D/
│   ├── D_train_16k/
│   ├── D_val_16k/
│   └── D_test_16k/
└── E/
    ├── E_train_16k/
    ├── E_val_16k/
    └── E_test_16k/
```

### Current Configured Paths

```yaml
train_dirs:
  - ../shipsear/A/A_train_16k
  - ../shipsear/B/B_train_16k
  - ../shipsear/C/C_train_16k
  - ../shipsear/D/D_train_16k
  - ../shipsear/E/E_train_16k

valid_dirs:
  - ../shipsear/A/A_val_16k
  - ../shipsear/B/B_val_16k
  - ../shipsear/C/C_val_16k
  - ../shipsear/D/D_val_16k
  - ../shipsear/E/E_val_16k

test_dirs:
  - ../shipsear/A/A_test_16k
  - ../shipsear/B/B_test_16k
  - ../shipsear/C/C_test_16k
  - ../shipsear/D/D_test_16k
  - ../shipsear/E/E_test_16k
```

Modify these paths in `config1.yaml` if your local dataset location is different.

---

## Audio Preprocessing

The current preprocessing pipeline is configured as follows:

- sampling rate: `16000`
- clip duration: `3` seconds
- FFT size: `4096`
- window length: `4096`
- hop length: `1024`
- number of Mel bins: `128`
- spectrogram power: `2.0`

These settings are defined in `config1.yaml` and used by the data pipeline.

---

## Configuration

The current released configuration is:

```yaml
version: SMHL-SE
description: SMHL-SE
time_version: False
save_version_files: False
save_version_file_patterns:
  - "*.py"
  - "*.yaml"
pass_dirs:
  - '.'
  - '_'
  - 'runs'
  - 'results'

train_dirs:
  - ../shipsear/A/A_train_16k
  - ../shipsear/B/B_train_16k
  - ../shipsear/C/C_train_16k
  - ../shipsear/D/D_train_16k
  - ../shipsear/E/E_train_16k

valid_dirs:
  - ../shipsear/A/A_val_16k
  - ../shipsear/B/B_val_16k
  - ../shipsear/C/C_val_16k
  - ../shipsear/D/D_val_16k
  - ../shipsear/E/E_val_16k

test_dirs:
  - ../shipsear/A/A_test_16k
  - ../shipsear/B/B_test_16k
  - ../shipsear/C/C_test_16k
  - ../shipsear/D/D_test_16k
  - ../shipsear/E/E_test_16k

result_dir: ./results

sr: 16000
n_fft: 4096
n_mels: 128
win_length: 4096
hop_length: 1024
power: 2.0
secs: 3

cuda: True
random_seed: 48
epochs: 100
batch_size: 256
num_workers: 0
lr: 1e-4
device_ids:
  - 0

valid_every_epochs: 1
early_stop_epochs: 5
start_save_model_epochs: 100
save_model_interval_epochs: 1
start_scheduler_epoch: 20
start_valid_epoch: 0


load_epoch: False
```

---

## Quick Start

### Train the Baseline Model

```bash
python baseline.py
```

### Train the SMHL Model

```bash
python SMHL.py
```

If your scripts explicitly parse a config argument, use:

```bash
python baseline.py --config config1.yaml
python SMHL.py --config config1.yaml
```

---

## Evaluation

### Evaluate the Baseline Model

```bash
python baseline_eval.py
```

### Evaluate the SMHL Model

```bash
python eval.py
```

If your code expects an explicit config argument, use:

```bash
python baseline_eval.py --config config1.yaml
python eval.py --config config1.yaml
```

To evaluate a specific checkpoint, set `load_epoch` in `config1.yaml`, for example:

```yaml
load_epoch: best
```

or

```yaml
load_epoch: 100
```

depending on how your code handles checkpoint loading.

---

## Training Settings

The current released experiment uses:

- random seed: `48`
- total epochs: `100`
- batch size: `256`
- learning rate: `1e-4`
- number of workers: `0`
- validation frequency: every `1` epoch
- early stopping patience: `5`
- scheduler start epoch: `20`
- start validation epoch: `0`
- save model from epoch: `100`
- save interval: every `1` epoch
- CUDA enabled: `True`
- device id: `0`


---

## Logs and Results

- training logs and TensorBoard files are typically saved under `runs/`
- evaluation outputs are typically saved under `results/`

To monitor training with TensorBoard:

```bash
tensorboard --logdir runs
```

---

## Reproducibility

For stable reproduction, please make sure that:

- the dataset directory structure matches the configured paths
- all audio files are resampled to `16 kHz`
- train / validation / test splits remain unchanged
- the same random seed is used
- the same preprocessing parameters are preserved
- the same backbone and training schedule are used during comparison

---

## Citation

If you find this repository useful, please cite:

```bibtex
@article{yan2026boosting,
  title={Boosting-Inspired sequential multi-head learning for underwater acoustic target recognition},
  author={Yan, Chenhong and Yan, Shefeng and Yu, Yang and Gao, Ruobin and Pan, Guang and Yang, Yankun and Yao, Tianiyi and Suganthan, Ponnuthurai N},
  journal={Ocean Engineering},
  volume={356},
  pages={125324},
  year={2026},
  publisher={Elsevier}
}
```


---

## Acknowledgements

We thank the public underwater acoustic dataset providers and the authors of related prior work in underwater acoustic target recognition.

---

## Contact

For questions, bug reports, or collaborations, please open an issue in this repository (chenhong.yan@mail.nwpu.edu.cn).

