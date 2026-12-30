# Contributing to EEGKit

Thanks for your interest in EEGKit — an open-source Python toolkit for EEG
motor-imagery classification. Contributions, bug reports, documentation fixes,
and research-oriented improvements are all welcome.

## Ways to contribute

- Report a bug or suggest a feature by opening an issue.
- Improve EEG preprocessing, classification models, or visualization.
- Improve the documentation (English or Persian).
- Add or improve tests.

If you are planning a larger change, please open an issue first so we can
discuss the approach before you invest a lot of time.

## Development setup

```bash
git clone https://github.com/Amirzamani1l/eegkit.git
cd eegkit
python -m pip install -e .
```

PyTorch is only required for the EEGNet model:

```bash
python -m pip install torch
```

The PhysioNet EEG dataset is downloaded automatically through MNE when an
experiment needs it. To try the interactive demo without downloading data:

```bash
python demo.py --fake
```

## Running tests

```bash
python -m pip install -r requirements.txt
python -m pytest -v
```

Please make sure the test suite passes before submitting a pull request.
GitHub Actions also runs the tests on pushes and pull requests.

## Pull requests

- Keep each pull request focused on one change.
- Describe what you changed and why, and mention how you tested it.
- Update the README or documentation when behavior changes.
- Be honest about experimental results: report the evaluation setup
  (subjects, channels, cross-validation) alongside any accuracy numbers.

## Research integrity notes

EEGKit works with prerecorded EEG datasets. It does not connect to physical
EEG headsets, does not provide live brain-computer interface control, and is
not intended for medical diagnosis or clinical use. Please keep contributions
and documentation consistent with that scope, and take care to avoid data
leakage in evaluation code (for example, split trials before windowing).

## License

By contributing, you agree that your contributions will be licensed under the
project's [MIT License](LICENSE).
