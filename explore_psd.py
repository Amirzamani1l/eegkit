from eegkit.load import load_subject
from eegkit.preprocess import clean
from eegkit.plots import psd_compare

raw = load_subject(subject=1)
print(raw.info)

filtered = clean(raw, 1.0, 40.0)
psd_compare(raw, filtered)
print("saved figures/psd.png")
