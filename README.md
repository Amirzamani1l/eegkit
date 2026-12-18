# eegkit

A research-oriented EEG signal processing and classification project focused on motor imagery (imagined left vs. right fist) using the public PhysioNet EEG Motor Movement/Imagery dataset.

It includes a CSP + LDA baseline, an EEGNet implementation, and a small Pygame demo that maps model predictions to the movement of a virtual ball.

**Note:** This project uses prerecorded EEG data. It does not currently connect to a physical EEG headset or a live hardware stream. It is not a mind-reading system.

[فارسی: README.fa.md](README.fa.md)

## Features

- EEG data loading and filtering with MNE
- Trial windowing and preprocessing
- CSP + LDA classification baseline
- EEGNet implementation with PyTorch
- Recorded-trial replay with prediction smoothing
- Pygame visualization
- Power spectral density (PSD) plots

## Install

```bash
pip install -r requirements.txt
pip install torch  # optional; required only for EEGNet
```

## Run

```bash
python explore_psd.py
python train.py
python train.py --movement
python train.py --all-channels
python train_eegnet.py
python demo.py --subject 1
python demo.py --fake
python -m pytest -v
```

You can select subjects with `--subjects`, for example:

```bash
python train.py --subjects 1 2 3
```

The dataset is downloaded automatically through MNE on first use.

## Dataset and task

This project uses the PhysioNet EEG Motor Movement/Imagery dataset.

- Runs 4, 8 and 12 contain left/right fist motor imagery.
- Runs 3, 7 and 11 contain real left/right fist movement (motor execution).

By default, both CSP + LDA and EEGNet use only the motor imagery runs.

The `--movement` option in `train.py` adds motor execution trials to the motor imagery trials. Results from this option therefore reflect a mixture of imagery and execution data.

The default pipeline uses motor-area channels. The `--all-channels` option uses all 64 EEG channels instead.

## Evaluation

For CSP + LDA, five-fold stratified cross-validation is performed separately for each subject. Trials are split before they are cut into windows, preventing windows from the same trial from appearing in both training and test sets.

The reported overall accuracy is calculated by concatenating predictions across the selected subjects and computing the fraction of correct predictions. Performance can vary substantially between subjects.

## Results

CSP + LDA results from 10 subjects:

| Configuration | Accuracy |
|---|---:|
| Motor imagery, motor-area channels | 61.6% |
| Motor imagery + motor execution, motor-area channels | 63.3% |
| Motor imagery, all 64 channels | 55.6% |

These are results from this project’s recorded-dataset experiments, not real-time BCI performance. Results may vary with software versions and evaluation settings.

## How the demo works

The demo replays a recorded test trial. A sliding window is passed to the classifier, which estimates the probability of the right-hand class. An exponential moving average smooths the predictions, and the ball moves according to the smoothed output.

The `--fake` option runs the visualization without downloading the dataset.

## Limitations

- This is offline replay of a public dataset, not a real-time BCI.
- The demo controls only a virtual ball.
- Classification performance varies across subjects.
- EEGNet requires the optional PyTorch installation.

## Reference

Schalk et al., *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*, IEEE Transactions on Biomedical Engineering, 2004.

Dataset: https://physionet.org/content/eegmmidb/

## License

MIT License