import mne
from mne.datasets import eegbci

from .preprocess import clean

# runs 4, 8, 12 = imagined left/right fist, runs 3, 7, 11 = real left/right fist
IMAGERY_RUNS = [4, 8, 12]
MOVEMENT_RUNS = [3, 7, 11]
N_SAMPLES = 640  # 4 s at 160 Hz

# sensorimotor area, where the mu/beta change shows up
MOTOR = ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
         "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]


def load_subject(subject=1, runs=IMAGERY_RUNS):
    paths = eegbci.load_data(subject, runs)
    raws = [mne.io.read_raw_edf(p, preload=True, verbose="ERROR") for p in paths]
    raw = mne.concatenate_raws(raws)
    eegbci.standardize(raw)
    return raw


def get_trials(subject=1, low=7.0, high=30.0, channels=MOTOR, runs=IMAGERY_RUNS):
    """returns X (trials, channels, samples) in microvolts, y (0=left, 1=right), sfreq
    channels=None keeps all 64"""
    raw = clean(load_subject(subject, runs), low, high)
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 2, "T2": 3}, verbose="ERROR")
    picks = channels if channels else mne.pick_types(raw.info, eeg=True)
    epochs = mne.Epochs(raw, events, {"left": 2, "right": 3}, tmin=0.0, tmax=4.0,
                        picks=picks, baseline=None, preload=True, verbose="ERROR")
    X = epochs.get_data()[:, :, :N_SAMPLES] * 1e6
    y = epochs.events[:, 2] - 2
    return X, y, raw.info["sfreq"]
