# Voice-Based Gender Classification

[![CI](https://github.com/Aleesha-Ismail/voice-gender-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Aleesha-Ismail/voice-gender-classification/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Classify a voice recording as male or female from 20 acoustic features using a
TensorFlow/Keras multi-layer perceptron (MLP).

> **Attribution:** the notebook is adapted from
> [Ali Hassan Shahid's Kaggle notebook](https://www.kaggle.com/code/alihassanshahid/trained-nnet-on-gender-classification-using-voice).
> See [`NOTICE.md`](NOTICE.md) for details and dataset terms.

## Results

The original Kaggle run reported **~98.42% accuracy**. That number was measured
on the same 80/20 split that was also used as validation during training, so it
is **not** an independent test result.

This repository adds `train.py`, which uses a **70% train / 15% validation /
15% test** split and reports a final number on the untouched test set:

```bash
python train.py
```

Run it to produce `artifacts/metrics.json`, `artifacts/classification_report`
(in the JSON), a confusion matrix, and accuracy/loss curves. Do not quote the
original 98.42% as a held-out result.

## Dataset

`voice.csv` contains 3,168 voice samples with 20 acoustic features and a
`label` column (`male` / `female`):

| Feature | Meaning |
| --- | --- |
| `meanfreq` | Mean frequency (kHz) |
| `sd`, `median`, `Q25`, `Q75`, `IQR` | Frequency spread |
| `skew`, `kurt` | Distribution shape |
| `sp.ent`, `sfm` | Spectral entropy / flatness |
| `mode`, `centroid`, `peakf` | Frequency landmarks |
| `meanfun`, `minfun`, `maxfun` | Fundamental frequency statistics |
| `meandom`, `mindom`, `maxdom`, `dfrange`, `modindx` | Dominant-frequency statistics |

Source: **Gender Recognition by Voice and Speech Analysis** by Kory Becker
(`primaryobjects`), derived from the UCI Machine Learning Repository.

- https://www.kaggle.com/datasets/primaryobjects/voicegender
- https://archive.ics.uci.edu/dataset/195/gender+recognition+by+voice

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py
# or:
python train.py --data voice.csv --epochs 50 --output-dir artifacts
```

Outputs:

```text
artifacts/
├── model.keras            # trained model
├── preprocessing.pkl      # fitted StandardScaler + LabelEncoder
├── metrics.json           # accuracy, loss, per-class report, confusion matrix
├── accuracy.png
├── loss.png
└── confusion_matrix.png
```

Model architecture:

```text
Input (20) → Dense(128, ReLU) → Dropout(0.3)
           → Dense(64, ReLU)  → Dropout(0.3)
           → Dense(1, Sigmoid)
```

Optimizer: Adam · Loss: binary cross-entropy · Early stopping on `val_loss`
(patience 5, best weights restored).

## Notebook

`voice_gender_classification.ipynb` is the reference notebook. Changes made for
this repository:

- Added an attribution/reproducibility note.
- Replaced the hard-coded Kaggle path with `VOICE_DATASET` (default `voice.csv`).
- Switched to a 70/15/15 train/validation/test split so the final evaluation is
  on data the model never saw during training.
- Cleared the original outputs so no stale metrics are shown next to changed code.

To run it locally:

```bash
jupyter lab voice_gender_classification.ipynb
```

## Project structure

```text
train.py                          Reproducible training + evaluation script
voice_gender_classification.ipynb Reference notebook (attributed)
voice.csv                         Dataset (3,168 rows)
requirements.txt                  Python dependencies
NOTICE.md                         Attribution and dataset terms
.github/workflows/ci.yml          Notebook JSON + syntax checks
```

## Limitations

- The dataset labels are binary (male/female) and do not represent all speakers.
- Samples are acted speech recordings, not a representative population.
- A random split can be optimistic; a **speaker-disjoint** split is the right
  next step for a real evaluation.
- This is a learning project, not a production classifier, and it should not be
  used for sensitive decisions about people.

## License

The code in this repository is MIT-licensed — see [`LICENSE`](LICENSE).
The adapted notebook and the dataset remain subject to their original terms;
see [`NOTICE.md`](NOTICE.md).
