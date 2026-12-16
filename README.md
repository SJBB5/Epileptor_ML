# Seizure Early-Warning Signals

Final project for Math 472/572: Mathematical and Computational Neuroscience.

Uses bifurcation analysis of the reduced Epileptor model to motivate features for seizure prediction, then tests those features on real EEG.

## What the code does

**Bifurcation analysis** (`analysis/reduced_epileptor.py`): Analyses the 2-variable Epileptor's saddle-node bifurcation — fixed points, eigenvalues, phase plane. Produces figures 1–3.

**Feature extraction** (`features/indicators.py`, `models/build_dataset.py`): For each EEG segment, computes sliding-window variance, autocorrelation, and low/high power ratio (theory-motivated) plus standard band power and line length (baseline). Trend features (slope, Kendall's τ) over a 5-minute lookback are added for each. Segments are labelled preictal (30 min before a seizure) or interictal (≥2 hours from any seizure).

**Classification** (`models/classifier.py`, `models/nn_classifier.py`): XGBoost and MLP classifiers trained on the feature table with GroupKFold and leave-one-patient-out cross-validation. Results saved to `data/processed/` for the comparison notebook.

**Comparison** (`notebooks/compare_models.ipynb`): Loads saved results from both classifiers and plots ROC-AUC, precision/recall/F1, and the GroupKFold-to-LOPO generalisation drop.

## Data

CHB-MIT Scalp EEG Database (PhysioNet). Place EDF files under `data/raw/<patient>/`. Not tracked by git.

## Reproducing the paper

1. Download chb01–chb10 from PhysioNet (https://physionet.org/content/chbmit/1.0.0/) into `data/raw/`, keeping each `chbXX-summary.txt` alongside its EDF files.
2. Install dependencies: `pip install -r requirements.txt`
3. Run in order from the repo root:
```
python analysis/reduced_epileptor.py   # Figs 1–3
python models/build_dataset.py         # builds data/processed/features.csv
python models/classifier.py            # XGBoost results + feature importance figure
python models/nn_classifier.py         # MLP results
```
4. Open `notebooks/compare_models.ipynb` for Table 1 and comparison figures.
