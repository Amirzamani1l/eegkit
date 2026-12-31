# EEGKit

### An Open-Source EEG Signal Processing & Motor Imagery Classification Toolkit

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  <img src="https://img.shields.io/badge/Status-Active-success" alt="Project Status">
  <img src="https://github.com/Amirzamani1l/eegkit/actions/workflows/ci.yml/badge.svg" alt="Tests">
</p>

<p align="center">
  <b>Explore EEG signals. Decode motor imagery. Experiment with brain-computer interface concepts.</b>
</p>

EEGKit is a Python-based research project for processing and classifying electroencephalography (EEG) signals, with a focus on left-versus-right hand motor imagery.

Built using **MNE, NumPy, SciPy, scikit-learn and PyTorch**, it combines classical machine learning, deep learning, signal visualization, and an interactive Pygame demonstration.

<p align="center">
  <img src="docs/assets/eegkit-demo.svg" alt="EEGKit concept illustration: EEG waveforms classified as left or right motor imagery" width="900">
</p>

<p align="center">
  <i>Concept illustration (not a screenshot): EEG signals in, left/right motor-imagery prediction out.</i>
</p>

**Try the interactive demo without downloading EEG data:**

```bash
python demo.py --fake
```

See [Getting Started](#getting-started) for installation and [Interactive Visualization](#interactive-visualization) for how the demo works.

> **Important:** EEGKit currently works with prerecorded EEG datasets. It does not connect to physical EEG headsets or provide live brain-computer interface control. It is an educational and research-oriented project, not a mind-reading system.

[Persian Documentation](README.fa.md)

---

## Features

| Feature | Description |
|---|---|
| EEG Processing | Loading and filtering EEG recordings with MNE |
| Motor Imagery | Left/right fist imagery classification |
| CSP + LDA | Classical machine learning baseline |
| EEGNet | Deep learning model implemented with PyTorch |
| Cross-Validation | Stratified 5-fold evaluation |
| Signal Analysis | Power Spectral Density (PSD) visualization |
| Prediction Replay | Recorded-trial replay with prediction smoothing |
| Interactive Demo | Pygame visualization with a virtual ball |
| Automated Testing | GitHub Actions CI and pytest |

---

## Processing Pipeline

The project follows this general workflow:

```mermaid
flowchart TD
    A["PhysioNet EEG Dataset"] --> B["EEG Data Loading"]
    B --> C["Preprocessing & Filtering"]
    C --> D["Trial Segmentation"]
    D --> E["Feature Extraction"]
    E --> F["CSP + LDA"]
    E --> G["EEGNet"]
    F --> H["Classification Results"]
    G --> H
    H --> I["Prediction Smoothing"]
    I --> J["Pygame Virtual Ball Demo"]
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Amirzamani1l/eegkit.git
cd eegkit
```

### 2. Install the project

```bash
python -m pip install -e .
```

### 3. Install optional deep learning support

PyTorch is only required for EEGNet:

```bash
python -m pip install torch
```

### 4. Run your first experiment

```bash
python train.py
```

The PhysioNet dataset is downloaded automatically through MNE when needed.

---

## Usage

### Quickstart without downloading data

[`examples/quickstart_synth.py`](examples/quickstart_synth.py) runs the full
CSP + LDA pipeline on synthetic trials — a fast end-to-end check of your
installation:

```bash
python examples/quickstart_synth.py
```

### EEG Signal Analysis

```bash
python explore_psd.py
```

### Train the CSP + LDA Model

```bash
python train.py
```

### Include Motor Execution Data

```bash
python train.py --movement
```

This combines motor imagery and actual motor execution trials.

### Use All EEG Channels

```bash
python train.py --all-channels
```

### Select Specific Subjects

```bash
python train.py --subjects 1 2 3
```

### Train EEGNet

```bash
python train_eegnet.py
```

Requires PyTorch.

### Run the Interactive Demo

```bash
python demo.py --subject 1
```

To launch the visualization without downloading EEG data:

```bash
python demo.py --fake
```

---

## Experimental Results

The following results were obtained using the CSP + LDA baseline on 10 subjects from the PhysioNet dataset.

| Experiment | Accuracy |
|---|---:|
| Motor Imagery — Motor-Area Channels | **61.6%** |
| Motor Imagery + Motor Execution | **63.3%** |
| Motor Imagery — All 64 Channels | **55.6%** |

### Evaluation Methodology

- Stratified 5-fold cross-validation.
- Evaluation performed separately for each subject.
- Trials are split before windowing to prevent data leakage between windows from the same trial.
- Overall accuracy is calculated across concatenated predictions from the selected subjects.

**Research note:** These numbers represent experiments on prerecorded EEG data. They should not be interpreted as real-time BCI performance or clinical results. Performance varies considerably across subjects.

---

## Interactive Visualization

EEGKit includes a small Pygame demonstration that translates classification predictions into virtual movement.

The demo:

1. Replays a recorded test trial.
2. Processes a sliding EEG window.
3. Estimates the probability of the right-hand class.
4. Smooths predictions using an exponential moving average.
5. Moves a virtual ball according to the smoothed prediction.

The demonstration is intended to visualize model output, not to control physical devices.

---

## Dataset

EEGKit uses the public **PhysioNet EEG Motor Movement/Imagery Dataset**.

The relevant recording runs are:

| Runs | Task |
|---|---|
| 4, 8, 12 | Left/right fist motor imagery |
| 3, 7, 11 | Actual left/right fist movement |

By default, the training pipeline uses motor imagery recordings only.

Dataset: https://physionet.org/content/eegmmidb/

---

## Testing

Run the test suite:

```bash
python -m pip install -r requirements.txt
python -m pytest -v
```

GitHub Actions automatically runs the tests on pushes and pull requests.

---

## Limitations

- Uses prerecorded EEG data rather than live hardware input.
- Does not currently support physical EEG headset integration.
- Classification performance varies between subjects.
- EEGNet requires an additional PyTorch installation.
- The Pygame demo controls only a virtual object.
- Results are experimental and are not intended for medical diagnosis or clinical use.

---

## Technology Stack

- **Python** — Core programming language
- **MNE** — EEG data loading and processing
- **NumPy & SciPy** — Numerical and signal processing
- **scikit-learn** — CSP, LDA and cross-validation
- **PyTorch** — EEGNet deep learning implementation
- **Matplotlib** — Signal visualization
- **Pygame** — Interactive demonstration
- **pytest & GitHub Actions** — Automated testing

---

## Contributing

Contributions, suggestions, and research-oriented improvements are welcome!

You can help by:

- Improving EEG preprocessing.
- Experimenting with classification models.
- Adding signal visualization features.
- Improving documentation.
- Reporting bugs or suggesting new features.

Feel free to open an issue or submit a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and guidelines.

---

## Reference

Schalk et al., *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*, IEEE Transactions on Biomedical Engineering, 2004.

---

## License

This project is released under the **MIT License**.

See [LICENSE](LICENSE) for details.

---

---

<p align="center">
  ⭐ <b>If EEGKit helps your BCI learning or research, consider starring this repo</b> — it helps other learners find the project.
</p>

<p align="center">
  <b>EEGKit — Exploring the intersection of neuroscience, signal processing, and machine learning.</b>
</p>