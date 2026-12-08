# Beat by Beat: ECG Heartbeat Classification

**AI 594 — Applied Artificial Intelligence**

Beat by Beat is an academic machine-learning project that classifies
pre-segmented digital ECG heartbeats with two independent models:

- **MIT-BIH** — five-class heartbeat classification with a tuned XGBoost model.
- **PTB** — binary Normal/Abnormal classification with a tuned
  HistGradientBoostingClassifier.

The research notebook (`ECG Hearbeat Categorization.ipynb`) contains the full
data audit, exploratory analysis, feature engineering, model benchmarking,
feature-selection experiments, imbalance experiments, hyperparameter search and
held-out evaluation. This repository adds a standalone inference application,
a presentation-ready visual report, lightweight tests and this documentation.
The inference application is plain cross-platform Python, and the same `ECGClassifier(...).predict(ecg_values)` call works on
Windows, Linux and macOS.

> **Research-only disclaimer.** This is not a clinically validated diagnostic
> system. It has not been cleared or approved by any regulator, has not been
> externally validated, and must not be used to make patient-care decisions.
> Model probabilities are not calibrated clinical confidence scores.

## Project at a glance

| Path | What it contains |
|---|---|
| `ECG Hearbeat Categorization.ipynb` | Research record: data audit, EDA, feature experiments, model benchmarking, tuning and held-out evaluation. |
| `features.py` | Reusable feature extraction: 72 engineered features and the 259-column combined input. |
| `predict.py` | `ECGClassifier` inference library and CLI. The notebook imports it; the app and tests use it. |
| `demo.py` | Matplotlib prediction report. |
| `app.py`, `templates/`, `static/` | Local Flask dashboard. |
| `tests/` | Feature, inference and web tests. |
| `models/`, `results/`, `outputs/` | Saved models, experiment tables and generated figures. |
| `examples/` | Example heartbeat inputs and an end-to-end script. |

The notebook is the research record and is not imported by the application.
Feature engineering and inference live in `features.py` and `predict.py`, which
the notebook imports (`from predict import ECGClassifier`) and the app and
tests reuse. The app only loads the frozen models; it never trains or changes
them. The notebook stays at the repository root so its relative dataset paths
and imports keep working; the reusable code is kept in the Python modules
rather than copied into notebook cells.

## Quick start

Launch the local interactive dashboard from the repository root:

```bash
python app.py
```

Open <http://127.0.0.1:8000>, then paste a JSON array of 187 values, upload a
`.json` array, or load one of the included examples. Choose both models or a
single task and select **Analyze ECG**. The dashboard calls the existing
inference pipeline unchanged; see
[Section 8.12](#812-interactive-ecg-web-application) for the full workflow and
API details.

**Model card:** [MODEL_CARD.md](MODEL_CARD.md) documents both frozen
classifiers — intended use, datasets, features, architecture, training,
evaluation with figures, baseline comparisons, ethical considerations,
limitations and references.

## Training and evaluation

Training and evaluation run from the research notebook. Inference does not need
the notebook.

1. Install the pinned dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Place `mitbih_train.csv`, `mitbih_test.csv`, `ptbdb_normal.csv` and
   `ptbdb_abnormal.csv` in the repository root. They are not tracked because of
   their size.

3. Start Jupyter from the repository root and run the notebook top to bottom:

   ```bash
   jupyter lab "ECG Hearbeat Categorization.ipynb"
   ```

   The notebook writes the trained models to `models/`, the experiment tables
   to `results/` and the report figures to `outputs/`.

Headless execution is also possible, but takes a long time because it reruns
feature extraction, cross-validation, SMOTE and randomized tuning:

```bash
jupyter nbconvert --to notebook --execute \
    --output "ECG Hearbeat Categorization (executed).ipynb" \
    "ECG Hearbeat Categorization.ipynb"
```

This writes a separate executed notebook and leaves the original research
record unchanged.

After training, check the frozen pipeline without retraining. The dataset files
must be present for the example script:

```bash
MPLBACKEND=Agg python3 -m unittest discover -s tests -v
python3 examples/run_example.py
```

The tests cover feature extraction, inference, input validation and the web
API. `examples/run_example.py` runs one fixed held-out heartbeat from each
dataset and writes a visual report.

---

## Contents

1. [Project overview and problem definition](#1-project-overview-and-problem-definition)
2. [Datasets, EDA and preprocessing](#2-datasets-eda-and-preprocessing)
3. [Feature engineering and algorithm selection](#3-feature-engineering-and-algorithm-selection)
4. [Model implementation and methodology](#4-model-implementation-and-methodology)
5. [Evaluation and results](#5-evaluation-and-results)
6. [Organization, creativity and practical application](#6-organization-creativity-and-practical-application)
7. [Code quality](#7-code-quality)
8. [GitHub organization](#8-github-organization)
9. [Responsible AI and ethical considerations](#9-responsible-ai-and-ethical-considerations)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Conclusion](#11-conclusion)
12. [References and dataset attribution](#12-references-and-dataset-attribution)
13. [Research-only disclaimer](#13-research-only-disclaimer)

**Model card:** [MODEL_CARD.md](MODEL_CARD.md)

---

## 1. Project overview and problem definition

### 1.1 The ECG classification problem

An electrocardiogram (ECG) records the electrical activity of the heart as a
time series. A single heartbeat contains a characteristic sequence of
deflections — commonly described in terms of the P wave, QRS complex and T
wave — whose timing, amplitude and shape differ across cardiac conditions.
Automated heartbeat classification asks a model to assign a diagnostic-style
label to an already segmented beat.

The problem is difficult because:

- clinically important classes are rare relative to normal beats;
- different classes can have similar morphology;
- beat shape varies with recording hardware, lead placement, noise and patient
  physiology;
- a single heartbeat provides less context than a multi-second rhythm strip.

### 1.2 Why automated analysis is relevant

Automated analysis can support retrospective research, cohort screening
experiments and reproducible ECG pipelines. These are potential research
benefits, not proven clinical benefits of this project.

### 1.3 Objectives

The project has five objectives:

1. Audit two public ECG heartbeat datasets for integrity, duplicates and
   exact waveform overlap.
2. Compare raw waveforms, handcrafted features and a combined representation.
3. Benchmark classical classifiers and ensemble methods under a fixed
   cross-validation protocol.
4. Address severe class imbalance and tune the strongest candidates.
5. Evaluate the selected models once on held-out data and package the frozen
   models into a reusable inference application.

### 1.4 Two independent classification tasks

| Task | Problem | Classes | Final classifier | Input features |
|---|---|---|---|---:|
| MIT-BIH | Five-class arrhythmia classification | Normal, Supraventricular, Ventricular, Fusion, Unknown | Tuned XGBoost | 259 |
| PTB | Binary classification | Normal, Abnormal | Tuned HistGradientBoosting | 259 |

The labels are **dataset-specific**. In particular, PTB `Abnormal` is an
aggregate label defined by the dataset preparation used here. It is not a
general-purpose detector of every cardiac abnormality, and it is not a
multi-disease diagnosis.

### 1.5 Academic scope

The study is heartbeat-level and retrospective, using already segmented,
normalized 187-sample records. It does not segment continuous ECG, analyse
rhythm strips or ECG images, or produce clinical reports. Held-out test data
were used once for final evaluation; no model selection used them.

---

## 2. Datasets, EDA and preprocessing

### 2.1 Sources

The notebook consumes four headerless CSV derivatives with 187 signal values
plus one integer label per row:

| File | Rows | Signal columns | Label |
|---|---:|---:|---|
| `mitbih_train.csv` | 87,554 | 187 | 0–4 |
| `mitbih_test.csv` | 21,892 | 187 | 0–4 |
| `ptbdb_normal.csv` | 4,046 | 187 | 0 |
| `ptbdb_abnormal.csv` | 10,506 | 187 | 1 |

The underlying source databases are the MIT-BIH Arrhythmia Database and the
PTB Diagnostic ECG Database distributed through PhysioNet. The notebook does
not record an exact download URL for the CSV derivatives; the original
database citations are listed in [Section 12](#12-references-and-dataset-attribution).
The CSV files are not redistributed in this repository.

### 2.2 Dataset sizes and class mappings

**MIT-BIH**

| Split | Rows | Normal | Supraventricular | Ventricular | Fusion | Unknown |
|---|---:|---:|---:|---:|---:|---:|
| Training | 87,554 | 72,471 | 2,223 | 5,788 | 641 | 6,431 |
| Held-out test | 21,892 | 18,118 | 556 | 1,448 | 162 | 1,608 |
| Total | 109,446 | 90,589 | 2,779 | 7,236 | 803 | 8,039 |

Class mapping: `0 = Normal`, `1 = Supraventricular`, `2 = Ventricular`,
`3 = Fusion`, `4 = Unknown`.

The MIT-BIH training partition is severely imbalanced: normal beats are 82.77%
of the training data, while fusion beats are only 0.73%. The notebook reports an
imbalance ratio of 113.06 between the largest and smallest training classes.

**PTB**

The two source files contain 14,552 rows. Seven exact duplicate rows were
removed, leaving 14,545 observations. The cleaned data were split with a
stratified 80/20 hold-out (`random_state=37`).

| Split | Rows | Normal | Abnormal |
|---|---:|---:|---:|
| Training | 11,636 | 3,236 | 8,400 |
| Held-out test | 2,909 | 809 | 2,100 |
| Cleaned total | 14,545 | 4,045 | 10,500 |

Class mapping: `0 = Normal`, `1 = Abnormal`. The cleaned PTB task has a 2.6:1
imbalance ratio. The notebook describes the PTB abnormal group in
infarction-related terms; the deployed model exposes only the saved
Normal/Abnormal labels.

### 2.3 Integrity checks, cleaning and partitions

The notebook audited every file before modelling:

| Check | MIT-BIH | PTB |
|---|---|---|
| Missing values | 0 | 0 |
| Infinite values | 0 | 0 |
| Values outside `[0, 1]` | 0 | 0 |
| All-zero signals | 0 | 0 |
| Constant signals | 0 | 0 |
| Duplicate rows | 0 | 7 |
| Exact waveform overlap between train and test | 0 detected | 0 detected |

Cleaning was deliberately minimal: only the seven PTB duplicate rows were
removed, and data types were validated. Unusual waveforms were retained because
they may represent genuine abnormalities.

**Leakage caveat.** The exact-waveform overlap checks can detect identical
arrays, but they cannot establish patient-level independence. Patient
identifiers are not available in these files. A patient could contribute
different beats to both partitions. The project therefore does **not** claim
patient-independent generalization, and the duplicate checks are not proof of
patient-level independence.

### 2.4 Waveform characteristics and trailing zero padding

Every observation contains exactly 187 samples at an assumed sampling rate of
125 Hz. The data are normalized to `[0, 1]` and have trailing zero padding.
The effective signal length is estimated as the position of the last non-zero
sample.

| Dataset | Class | Mean length | Median | Mean padding | Mean duration |
|---|---|---:|---:|---:|---:|
| MIT-BIH | Fusion | 78.83 | 78.0 | 57.85% | 630.63 ms |
| MIT-BIH | Normal | 110.81 | 106.0 | 40.74% | 886.50 ms |
| MIT-BIH | Supraventricular | 113.91 | 107.0 | 39.09% | 911.27 ms |
| MIT-BIH | Unknown | 118.28 | 120.0 | 36.75% | 946.21 ms |
| MIT-BIH | Ventricular | 118.17 | 114.0 | 36.81% | 945.37 ms |
| PTB | Abnormal | 112.68 | 110.0 | 39.75% | 901.41 ms |
| PTB | Normal | 130.32 | 130.0 | 30.31% | 1042.55 ms |

Fusion beats are the shortest MIT-BIH class on average. In PTB, normal beats are
longer than abnormal beats on average. Because the padding position is
informative, the project treats effective length as a real feature rather than
assuming it is a harmless artifact. This also creates a known dependency:
performance may change if the same classifier is applied to data prepared with
a different padding convention.

### 2.5 Statistical and spectral EDA

The notebook compared class-wise amplitude, energy, skewness, kurtosis and
derivative statistics after removing estimated padding. Examples:

- MIT-BIH fusion beats have the shortest mean effective length and more
  low-frequency power than normal or supraventricular beats.
- PTB abnormal signals have a higher mean spectral centroid (7.18 Hz vs
  5.81 Hz) and much higher relative power in the 40–62.5 Hz band (0.0263 vs
  0.0051) than PTB normal signals.
- Peak-to-peak amplitude varies little because the data are already normalized.
- Mean absolute slope and second-difference statistics differ across classes,
  motivating roughness and derivative features.

Spectral features are descriptive. The short 187-sample segments limit
frequency resolution, and the notebook does not treat spectral values as
clinical biomarkers.

### 2.6 Variance, correlation and exploratory PCA

| Dataset | Constant raw features | Raw variance < 0.001 | Mean absolute correlation | Raw pairs > 0.95 |
|---|---:|---:|---:|---:|
| MIT-BIH | 0 | 0 | 0.3365 | 1.10% |
| PTB | 1 (`signal_186`) | 12 | 0.2663 | 0.87% |

Adjacent time samples are strongly correlated, which supports dimensionality
reduction experiments. The engineered feature set contains 20 highly correlated
pairs above 0.95 in MIT-BIH and 21 in PTB; examples include `middle_mean` with
`middle_rms`, `mean` with `median`, and `wavelet_A3_relative_energy` with
`wavelet_D3_relative_energy`.

PCA on the raw normalized signals retained 95% of variance with 35 components
for MIT-BIH and 36 for PTB. On the engineered representation, PCA at 95%
retained roughly 24 components for MIT-BIH and 25 for PTB. On the combined
representation, the corresponding counts were roughly 60 and 64. LDA is limited
to four components for five-class MIT-BIH and one component for binary PTB.
These are exploratory and reduction-benchmark results, not the final model
representation.

---

## 3. Feature engineering and algorithm selection

### 3.1 The 72 engineered features

The standalone `features.py` reproduces the notebook's final feature
definitions, constants, ordering and `float32` conversion. Features are
extracted after removing estimated trailing padding unless the feature is
explicitly a length measure.

| Group | Count | Features |
|---|---:|---|
| Statistical | 11 | `mean`, `std`, `median`, `peak_to_peak`, `rms`, `energy`, `iqr`, `skewness`, `kurtosis`, `mean_abs_slope`, `max_abs_slope` |
| Effective length | 1 | `effective_length` |
| Roughness | 4 | `first_diff_rms`, `second_diff_rms`, `mean_abs_second_diff`, `max_abs_second_diff` |
| Frequency domain | 8 | `dominant_frequency`, `spectral_centroid`, `spectral_entropy`, power in 0–5, 5–15, 15–25, 25–40 and 40–62.5 Hz |
| Morphological | 10 | initial amplitude/mean, peak/trough position, peak/trough count, mean/max prominence, mean/max peak width |
| Segment-based | 16 | early/middle/late `mean`, `std`, `rms`, `max`, `min` (15) plus `early_late_ratio` |
| Wavelet (`db4`, level 3) | 20 | A3, D3, D2 and D1: mean absolute value, standard deviation, relative energy, entropy, maximum absolute value |
| Hjorth | 2 | `hjorth_mobility`, `hjorth_complexity` |

Important preserved details:

- statistics and roughness are computed on the unpadded `float64` beat;
- spectral features use Welch's method with a Hann window, `nperseg=64` where
  possible, `nfft=256`, constant detrending and density scaling;
- the DC bin is excluded before relative power is computed;
- segment `*_energy` columns are dropped and `early_late_ratio` is
  `log1p`-transformed;
- wavelet decomposition resamples the unpadded beat to 128 samples;
- Hjorth activity is intentionally omitted because variance is already present;
- all 72 features are cast to `float32` in the saved column order.

### 3.2 Five representations

| Representation | Dimensions | Status in the notebook |
|---|---:|---|
| Raw | 187 | Benchmarked across baseline, advanced and ensemble classifiers |
| Engineered | 72 | Benchmarked across baseline, advanced, ensemble and selection experiments |
| Combined | 259 | Benchmarked; raw signal followed by the 72 features |
| Length Only | 1 | Constructed and cached, but **not** benchmarked in the reported classifier tables |
| Resampled | 128 | Constructed and cached, but **not** benchmarked in the reported classifier tables |

The combined representation preserves the raw signal in the first 187 columns
and appends engineered features in the exact saved order. This is the final
model input.

### 3.3 Feature selection and dimensionality reduction

The notebook evaluated variance thresholding, correlation selection, ANOVA,
mutual information, Principal Feature Analysis (PFA), PCA, LDA, RFE, L1-based
selection and Extra Trees-based selection. Selection and scaling were fitted
inside training folds for the CV experiments.

Representative cross-validated macro-F1 results:

| Experiment | MIT-BIH | PTB |
|---|---:|---:|
| Logistic Regression, 72 engineered | 0.7941 | 0.8998 |
| Logistic Regression, 259 combined | 0.8453 | 0.9158 |
| Correlation 0.95, engineered (62 / 64 retained) | 0.7742 | 0.8984 |
| ANOVA top 40, engineered | 0.7058 | 0.8839 |
| Mutual information top 40, engineered | 0.6719 | 0.8855 |
| PFA top 40, engineered | 0.6910 | 0.8825 |
| PCA 99% variance, engineered | 0.7093 | 0.8822 |
| LDA, engineered | 0.7036 | 0.8741 |
| XGBoost, full engineered | 0.9087 | 0.9761 |
| XGBoost, RFE top 30 | 0.8953 | 0.9726 |
| XGBoost, L1 top 30 | 0.8934 | 0.9730 |
| XGBoost, Extra Trees top 30 | 0.9034 | 0.9733 |

Extra Trees selection is the strongest compact compromise: it reduced the
engineered representation from 72 to 30 features with a 0.53 percentage-point
macro-F1 loss for MIT-BIH and 0.29 points for PTB. More aggressive reductions
generally hurt performance, especially for the five-class MIT-BIH task.
Some linear-selector experiments produced LibLinear convergence warnings; those
results should be read with that limitation in mind.

### 3.4 Classifiers evaluated

The notebook evaluated twelve classifier families:

| Family | Models |
|---|---|
| Baseline | Dummy, Logistic Regression, Gaussian Naive Bayes, Decision Tree |
| Nonlinear individual | KNN, RBF SVM, MLP |
| Tree ensembles | Random Forest, Extra Trees, AdaBoost, HistGradientBoosting, XGBoost |

Best cross-validated macro-F1 per classifier across the benchmarked
representations:

| Classifier | Best representation | MIT-BIH macro-F1 | PTB macro-F1 |
|---|---|---:|---:|
| Dummy | Raw | 0.1811 | 0.4192 |
| Logistic Regression | Combined | 0.8453 | 0.9158 |
| Gaussian Naive Bayes | Engineered | 0.4917 | 0.6850 |
| Decision Tree | Combined | 0.8181 | 0.9171 |
| KNN | Engineered | 0.9010 | 0.9427 |
| RBF SVM | Engineered / Combined | 0.8929 | 0.9523 |
| MLP | Combined | 0.9097 | 0.9746 |
| Random Forest | Combined | 0.8923 | 0.9757 |
| Extra Trees | Combined | 0.8992 | 0.9819 |
| AdaBoost | Engineered / Combined | 0.6018 | 0.9238 |
| HistGradientBoosting | Combined | 0.9069 | 0.9864 |
| XGBoost | Combined | 0.9155 | 0.9842 |

These are cross-validation results, not held-out test results.

### 3.5 Why the final models were selected

**MIT-BIH — tuned XGBoost, combined features, balanced sample weights.**
Gradient-boosted trees handled the nonlinear, mixed-scale 259-feature input
better than the linear and single-tree baselines. Class weighting improved
minority-class recall substantially. The tuned configuration reached 0.9299
cross-validated macro-F1, the strongest validated result.

**PTB — tuned HistGradientBoosting, combined features, original distribution.**
HistGradientBoosting was the strongest PTB model and trained much faster than
the XGBoost alternatives. Class weighting slightly reduced its cross-validated
macro-F1, so the original class distribution was retained. The tuned
configuration reached 0.9884 cross-validated macro-F1.

Voting and stacking were considered but intentionally omitted in favour of the
strongest individually validated configurations. They were **not** implemented.

---

## 4. Model implementation and methodology

### 4.1 Fixed stratified five-fold cross-validation

All main experiments used the same stratified five-fold splits, created once
with `StratifiedKFold(n_splits=5, shuffle=True, random_state=37)`. The fold
assignments were cached so that baseline, nonlinear, ensemble, selection,
imbalance and tuning experiments reused identical validation partitions.

### 4.2 Fold-specific preprocessing and selection

Scale-sensitive models used a pipeline of variance thresholding,
standardization and, where applicable, a reduction or selection step before the
classifier. PCA, LDA, ANOVA/MI selection, correlation selection and RFE were
fitted inside the training fold. Resampling and sample weights were also
computed only from training-fold data; validation distributions were unchanged.
Handcrafted feature extraction is deterministic per heartbeat and does not fit
any parameter on the data.

### 4.3 Regularization experiments

Logistic Regression was compared across L1, L2 and Elastic Net penalties and
several strengths using the SAGA solver. L1 with `C=1.0` produced the best
macro-F1 of the tested SAGA configurations on both datasets, but no
regularized configuration beat the original Logistic Regression baseline. SAGA
was computationally expensive for MIT-BIH, and convergence warnings affected
some linear-selection runs.

### 4.4 Class-imbalance handling

Five strategies were compared:

| Strategy | Implementation |
|---|---|
| Original | No treatment |
| Class weighting | `compute_sample_weight("balanced", y)` passed as `sample_weight` |
| Random oversampling | `RandomOverSampler`; target ratio 0.25 for MIT-BIH, 0.75 for PTB |
| SMOTE | SMOTE on standardized training-fold features, then inverse transform |
| Random undersampling | Majority class reduced to `max(half, second-largest class)` |

Selected cross-validated macro-F1 results:

| Dataset / model / representation | Original | Class weighting | Random oversampling | SMOTE | Random undersampling |
|---|---:|---:|---:|---:|---:|
| MIT-BIH XGBoost, engineered | 0.9091 | 0.9102 | 0.9179 | 0.9164 | 0.9126 |
| MIT-BIH XGBoost, combined | 0.9155 | **0.9223** | — | — | — |
| PTB HistGB, combined | **0.9864** | 0.9849 | — | — | — |
| PTB XGBoost, engineered | 0.9761 | 0.9783 | 0.9767 | 0.9763 | 0.9699 |

For MIT-BIH combined features, class weighting raised balanced accuracy from
0.8758 to 0.9211 and improved recall for supraventricular beats (0.7301 →
0.8385) and fusion beats (0.7223 → 0.8284). This improvement in minority-class
recall is why class weighting was retained even though overall accuracy changed
only slightly.

### 4.5 Randomized hyperparameter optimization

`ParameterSampler` generated 36 candidate configurations across six
search groups: XGBoost, HistGB and MLP for each dataset with the representation
and imbalance strategy identified earlier. Candidates were first screened on
three of the existing five folds. The top two candidates per group were then
evaluated on all five folds. Model selection used macro-F1.

| Dataset | Candidate | Model / representation / method | 5-fold macro-F1 | Outcome |
|---|---|---|---:|---|
| MIT-BIH | G0_T1 | XGBoost / Combined / Class Weighting | **0.9299** | Selected |
| MIT-BIH | G0_T0 | XGBoost / Combined / Class Weighting | 0.9243 | Not selected |
| MIT-BIH | G1_T4 | XGBoost / Engineered / Random Oversampling | 0.9224 | Not selected |
| PTB | G3_T3 | HistGB / Combined / Original | **0.9884** | Selected |
| PTB | G3_T1 | HistGB / Combined / Original | 0.9876 | Not selected |
| PTB | G4_T2 | XGBoost / Engineered / Class Weighting | 0.9780 | Not selected |

This is **not** nested cross-validation. The same five folds supported both
screening/shortlisting and final cross-validated comparison; the held-out test
partitions remained untouched until the final evaluation.

### 4.6 Selected hyperparameters

From `models/metadata.json` and `results/final_model_configs.json`:

**MIT-BIH XGBoost**

```json
{
  "colsample_bytree": 0.7,
  "learning_rate": 0.1,
  "max_depth": 8,
  "min_child_weight": 1,
  "n_estimators": 250,
  "reg_alpha": 0.5,
  "reg_lambda": 5,
  "subsample": 0.8
}
```

Cross-validated macro-F1: `0.92985512531885`.

**PTB HistGradientBoosting**

```json
{
  "l2_regularization": 0,
  "learning_rate": 0.1,
  "max_iter": 350,
  "max_leaf_nodes": 15,
  "min_samples_leaf": 20
}
```

Cross-validated macro-F1: `0.9884077076244298`.

### 4.7 Final retraining, evaluation and serialization

After selection, each configuration was refitted on its complete training
partition and evaluated once on the held-out test partition. No model selection
or threshold tuning used test results. The fitted models were serialized with
`joblib.dump(..., compress=3)` to:

- `models/mit-bih_classifier.joblib` (~3.05 MiB)
- `models/ptb_classifier.joblib` (~0.36 MiB)

The inference application loads these artifacts and never fits or modifies
them.

### 4.8 Standalone inference pipeline

Each prediction follows the exact research representation:

1. validate one 187-value normalized heartbeat;
2. extract the same 72 engineered features;
3. concatenate `[raw(187), engineered(72)]` in that order;
4. call the saved model's `predict_proba`;
5. associate probability columns with `model.classes_`;
6. select the class with the highest model probability.

No scaler, filter, interpolator or resampler is added at inference time beyond
the operations already inside the notebook's feature extraction (Welch PSD,
wavelet resampling to 128 samples, and the original numerical calculations).

---

## 5. Evaluation and results

### 5.1 Final held-out performance

From `results/final_test_results.csv`:

| Metric | MIT-BIH | PTB |
|---|---:|---:|
| Accuracy | 0.986388 | 0.990375 |
| Balanced accuracy | 0.915277 | 0.987254 |
| Macro precision | 0.942989 | 0.988744 |
| Macro recall | 0.915277 | 0.987254 |
| Macro-F1 | 0.928424 | 0.987996 |
| Weighted-F1 | 0.986139 | 0.990367 |
| MCC | 0.954912 | 0.975997 |
| ROC-AUC | 0.995317 | 0.997510 |
| Average precision | 0.950116 | 0.998248 |
| Log loss | 0.050822 | 0.035036 |

Cross-validation versus held-out test:

| Dataset | 5-fold CV macro-F1 | Test macro-F1 |
|---|---:|---:|
| MIT-BIH | 0.929855 | 0.928424 |
| PTB | 0.988408 | 0.987996 |

The small CV-to-test gaps are consistent with the frozen configurations
generalizing similarly to the validation folds. They do not establish
patient-independent generalization.

### 5.2 Performance progression

Selected results show the progression from baselines to the final models:

| Stage | MIT-BIH macro-F1 | PTB macro-F1 |
|---|---:|---:|
| Dummy baseline | 0.1811 | 0.4192 |
| Logistic Regression, raw | 0.6585 | 0.7721 |
| Logistic Regression, engineered | 0.7941 | 0.8998 |
| Logistic Regression, combined | 0.8453 | 0.9158 |
| MLP, combined | 0.9097 | 0.9746 |
| XGBoost, combined | 0.9155 | 0.9842 |
| HistGB, combined | 0.9069 | 0.9864 |
| Best pre-tuning imbalance result | 0.9223 | 0.9864 |
| Final tuned model (test) | **0.9284** | **0.9880** |

The engineered representation clearly improves over raw signals for linear
models. The combined representation is consistently strongest for the final
tree ensembles. Hyperparameter tuning adds a smaller incremental gain than
feature engineering and imbalance handling.

### 5.3 Per-class results

**MIT-BIH** (`results/mit-bih_classification_report.csv`):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9904 | 0.9956 | 0.9930 | 18,118 |
| Supraventricular | 0.9000 | 0.7932 | 0.8432 | 556 |
| Ventricular | 0.9700 | 0.9599 | 0.9649 | 1,448 |
| Fusion | 0.8608 | 0.8395 | 0.8500 | 162 |
| Unknown | 0.9937 | 0.9882 | 0.9910 | 1,608 |
| Macro average | 0.9430 | 0.9153 | 0.9284 | 21,892 |

**PTB** (`results/ptb_classification_report.csv`):

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9851 | 0.9802 | 0.9827 | 809 |
| Abnormal | 0.9924 | 0.9943 | 0.9933 | 2,100 |
| Macro average | 0.9887 | 0.9873 | 0.9880 | 2,909 |

### 5.4 Confusion-matrix and error observations

The saved reports and notebook analysis show:

- MIT-BIH errors total roughly 298 beats out of 21,892. Most residual errors
  involve normal, supraventricular and ventricular beats, with fusion also
  difficult. Per-class false negatives implied by the report are approximately
  80 normal, 115 supraventricular, 58 ventricular, 26 fusion and 19 unknown
  beats.
- PTB has 12 false negatives and 16 false positives, corresponding to 99.43%
  sensitivity and 98.02% specificity for the abnormal/normal framing.
- Some incorrect predictions receive high model probabilities. This is one
  reason the application repeatedly labels its scores as model probabilities,
  not calibrated confidence or clinical certainty.

### 5.5 ROC and precision-recall analysis

ROC-AUC is high for both datasets (0.9953 MIT-BIH, 0.9975 PTB), but ROC-AUC can
look optimistic when the negative class dominates. Average precision is more
informative for the minority classes: 0.9501 for MIT-BIH versus 0.9982 for PTB.
The gap is consistent with the MIT-BIH per-class results, where
supraventricular and fusion recall remain the weakest. High ROC-AUC therefore
does not eliminate minority-class precision-recall difficulties.

### 5.6 Permutation feature importance

Top permutation-importance features from the saved CSVs:

| MIT-BIH | Importance | PTB | Importance |
|---|---:|---|---:|
| `wavelet_D3_max_abs` | 0.0255 | `power_40_62_5_hz` | 0.0535 |
| `effective_length` | 0.0232 | `mean_abs_second_diff` | 0.0269 |
| `early_std` | 0.0124 | `signal_001` | 0.0097 |
| `signal_005` | 0.0117 | `signal_032` | 0.0092 |
| `signal_040` | 0.0107 | `power_5_15_hz` | 0.0082 |
| `wavelet_D3_std` | 0.0104 | `hjorth_complexity` | 0.0073 |
| `signal_013` | 0.0103 | `signal_004` | 0.0072 |
| `signal_081` | 0.0102 | `signal_002` | 0.0028 |

MIT-BIH relies on wavelet detail statistics, effective signal length and
roughness; PTB relies strongly on high-frequency spectral power and
second-order signal differences. Both raw and engineered columns appear among
important predictors, supporting the combined representation. Importance is a
model-behaviour measure, not proof of clinical causation.

### 5.7 Inference execution time

The standalone application measures validation, 72-feature extraction and
`predict_proba`, excluding model loading and figure generation. Verification
runs on the project machine measured approximately:

- MIT-BIH: 6.2 ms per heartbeat;
- PTB: 27.1 ms per heartbeat.

These are single-machine observations, not production latency guarantees;
feature extraction dominates runtime and will vary with hardware and input.

---

## 6. Organization, creativity and practical application

### 6.1 Technical highlights

- **Domain-informed, combined representation:** statistical, spectral,
  morphological, wavelet and Hjorth descriptors complement the raw 187 samples;
  the 259-column combination was strongest for both final tree ensembles.
- **Consistent, checkpointed experiments:** one fixed stratified five-fold split
  was reused across classifiers, reduction methods, imbalance strategies and
  tuning, with features, folds and result CSVs cached incrementally.
- **Compact selection study:** correlation, ANOVA, mutual information, PFA, PCA,
  LDA, RFE, L1 and Extra Trees selection were compared on identical folds; Extra
  Trees kept competitive XGBoost accuracy with 30 features.
- **Reusable inference and reporting:** `ECGClassifier` accepts one 187-value
  heartbeat and returns JSON; `demo.py` renders the real input, probabilities
  and measured timing as a PNG.
- **Research/application separation:** the notebook remains the authoritative
  record; the application loads frozen artifacts and never trains.

### 6.2 Architecture

```mermaid
flowchart TD
    A["187-value normalized<br/>zero-padded heartbeat"] --> B["predict.py<br/>input validation"]
    B --> C["features.py<br/>72 engineered features"]
    C --> D["build_combined_features<br/>187 raw + 72 = 259"]
    D --> E["ECGClassifier<br/>saved XGBoost or HistGB"]
    E --> F["predict_proba + classes_<br/>label, probabilities, timing"]
    F --> G["predict.py CLI<br/>JSON output"]
    F --> H["demo.py<br/>PNG visual report"]
    F --> I["examples/run_example.py<br/>held-out demonstration"]
```

### 6.3 Visual prediction report

The reports below were generated by the implemented pipeline from actual
inputs. The MIT-BIH report uses held-out test row 0 from the predefined
MIT-BIH test CSV. The PTB report uses a fixed held-out index from the
documented PTB split. Neither sample was selected using model correctness.

![MIT-BIH prediction report](outputs/mit-bih_prediction.png)

![PTB prediction report](outputs/ptb_prediction.png)

Each report shows the real input waveform (unpadded, in seconds), the predicted
class, all class probabilities, the technical counts (187 input samples, 72
engineered features, 259 combined inputs, 125 Hz) and measured inference time.

---

## 7. Code quality

### 7.1 Reusable modules

| File | Responsibility |
|---|---|
| `features.py` | Standalone, deterministic extraction of the 72 features and 259-column combined input; schema validation against `models/metadata.json` |
| `predict.py` | `ECGClassifier`, input validation, model loading, probability mapping, timing, JSON/CSV CLI |
| `demo.py` | Visual prediction report built on top of `predict.py` |
| `app.py` | Local Flask application factory, model lifecycle and JSON API routes |
| `templates/index.html`, `static/css/style.css`, `static/js/app.js` | Offline dashboard, styling and browser logic |
| `examples/run_example.py` | End-to-end held-out demonstration |
| `tests/test_features.py` | Feature schema, shape, determinism and cache-equivalence tests |
| `tests/test_inference.py` | Model loading, prediction, invalid-input and PNG integration tests |
| `tests/test_web_app.py` | Flask route, validation, example and prediction-equivalence tests |

The research notebook is never imported or executed by any application module.

### 7.2 Separation of research and inference

Training, feature selection, imbalance handling and tuning live only in the
notebook and its saved results. The application loads frozen `.joblib` models
and the saved metadata. It does not contain a training entry point, does not
call `fit`, and does not alter the research artifacts.

### 7.3 Validation and error handling

`ECGClassifier.predict` rejects:

- unsupported classification tasks;
- non-numeric input;
- incorrect dimensionality (anything other than one-dimensional);
- incorrect length (anything other than 187 values);
- NaN values;
- infinite values;
- constant or empty waveforms;
- values outside the expected `[0, 1]` normalization range.

The module also verifies the saved model's `n_features_in_` (259) and refuses to
proceed if it is inconsistent. Feature extraction verifies the 72-column schema
against saved metadata and raises on a mismatch rather than silently reordering
columns. Invalid CLI input produces a clear error and a nonzero exit status.

### 7.4 Reproduction and deterministic behaviour

- `SEED = 37` is used by the research splits and model configurations.
- Feature extraction is deterministic for identical inputs.
- The first 187 combined columns are exactly the input waveform cast to
  `float32`.
- The saved feature schema is read from metadata, not hard-coded independently.
- The application resolves project paths relative to `__file__`, so it does not
  depend on the current working directory.

### 7.5 Actual test outcomes

Executed with:

```bash
MPLBACKEND=Agg python3 -m unittest discover -s tests -v
```

Result:

```text
Ran 41 tests in 2.981s

OK
```

The suite includes 8 feature-extraction tests, 11 inference/integration tests
and 22 web-application tests. The feature-equivalence tests compare standalone
extraction with the
notebook cache for fixed samples from both datasets using
`rtol=1e-5, atol=1e-6`. In the implementation check, the observed maximum
absolute difference was `0.0`, i.e. the sampled cached features matched
bit-for-bit.

### 7.6 Dependencies

Dependencies are pinned in `requirements.txt` from the existing environment,
including `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `PyWavelets`,
`matplotlib`, `seaborn`, `imbalanced-learn`, `joblib` and `tqdm`. The notebook
dependency is included separately because the inference application does not
need Jupyter.

---

## 8. GitHub organization

### 8.1 Repository structure

```text
AI 594/
├── ECG Hearbeat Categorization.ipynb   # authoritative research notebook
├── LICENSE                             # MIT license for the code
├── README.md
├── MODEL_CARD.md                       # model card for both classifiers
├── requirements.txt
├── .gitignore
├── features.py                         # 72 engineered + 259 combined features
├── predict.py                          # ECGClassifier + CLI
├── demo.py                             # visual prediction report
├── app.py                              # local Flask web interface
├── templates/
│   └── index.html                      # dashboard markup
├── static/
│   ├── css/style.css
│   └── js/app.js
├── examples/
│   ├── run_example.py
│   ├── mitbih_heartbeat.json           # one held-out MIT-BIH heartbeat
│   └── ptb_heartbeat.csv               # one held-out PTB heartbeat
├── tests/
│   ├── test_features.py
│   ├── test_inference.py
│   └── test_web_app.py
├── models/
│   ├── metadata.json
│   ├── mit-bih_classifier.joblib
│   └── ptb_classifier.joblib
├── results/                            # experimental CSV/JSON deliverables
├── cache/                              # feature caches (large .npz ignored)
├── outputs/                            # generated PNG reports
├── mitbih_train.csv                    # large dataset (not tracked)
├── mitbih_test.csv                     # large dataset (not tracked)
├── ptbdb_normal.csv                    # dataset (not tracked)
└── ptbdb_abnormal.csv                  # dataset (not tracked)
```

### 8.2 Installation and platform support


**The prediction application runs on any standard computer — Windows, Linux or
macOS.** 
- `features.py`, `predict.py` and `demo.py` contain no `sys.platform` checks, no GPU or special-hardware
  requirements.
- The saved classifiers are portable `joblib` artifacts; the same
  `ECGClassifier(...).predict(ecg_values)` call works on every supported
  platform.

The only platform-specific detail is the optional OpenMP runtime discussed
below.

The verified environment is Python **3.10.0**. From the project root:

**macOS / Linux**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### OpenMP is the only platform-specific detail

XGBoost uses OpenMP. On macOS, if XGBoost reports that `libomp` is missing, the
fix is a one-time Homebrew install:

```bash
brew install libomp
```

This command is documented only; it was not executed automatically. It is a
macOS convenience, not a project requirement. On Linux, XGBoost normally uses
the distribution's OpenMP runtime (for example `libgomp1` on Debian/Ubuntu); on
Windows, the official XGBoost wheels bundle the runtime. If the PTB
HistGradientBoosting model is used without XGBoost installed, the MIT-BIH
XGBoost model is the only part that needs OpenMP.

#### Headless servers and CI

`predict.py` needs no display, window manager or GUI libraries: it only loads
the model, extracts features and prints JSON. `demo.py` writes PNG files without
opening a window unless `--show` is passed; on a machine with no display set
`MPLBACKEND=Agg`. All verification runs in this project used
`MPLBACKEND=Agg`.

Do not upgrade `scikit-learn`, `xgboost` or `joblib` casually: `joblib`
deserialization can depend on the versions used to save the models. Matching
`requirements.txt` is the supported configuration on every operating system.

### 8.3 Dataset setup

The prediction application does **not** require the datasets. To run the
research notebook or `examples/run_example.py`, place the four CSV files in the
project root with the exact names shown above. They are not redistributed here.
The MIT-BIH and PTB data are subject to the source databases' terms; consult
PhysioNet and the original dataset documentation. The repository's MIT license
covers the code, not the data.

### 8.4 Model artifacts

The trained models are intentionally tracked because they are small and enable
immediate inference:

| Artifact | Size | Purpose |
|---|---:|---|
| `models/mit-bih_classifier.joblib` | ~3.05 MiB | Five-class XGBoost |
| `models/ptb_classifier.joblib` | ~0.36 MiB | Binary HistGradientBoosting |
| `models/metadata.json` | ~8 KiB | Class mappings, feature schema, configurations |

### 8.5 CLI usage

Predict from a JSON array:

```bash
python3 predict.py --model MIT-BIH \
    --input examples/mitbih_heartbeat.json
```

Predict from a headerless CSV containing one heartbeat:

```bash
python3 predict.py --model PTB \
    --input examples/ptb_heartbeat.csv
```

Pass a JSON array directly:

```bash
python3 predict.py --model PTB \
    --values "$(cat examples/mitbih_heartbeat.json)"
```

The result is printed as indented JSON. Invalid input exits nonzero with an
error on standard error.

### 8.6 Python API

```python
from predict import ECGClassifier

classifier = ECGClassifier("MIT-BIH")
result = classifier.predict(ecg_values)

print(result["predicted_class"])
print(result["model_score"])
print(result["probabilities"])
```

The returned dictionary contains:

```python
{
    "dataset": "MIT-BIH",
    "classifier": "XGBoost",
    "classifier_class": "XGBClassifier",
    "predicted_label": 0,
    "predicted_class": "Normal",
    "model_score": 0.9999,
    "probabilities": {"Normal": 0.9999, "...": "..."},
    "input_samples": 187,
    "engineered_features": 72,
    "total_features": 259,
    "sampling_rate_hz": 125,
    "inference_time_ms": 6.2,
}
```

### 8.7 Visual report generation

```bash
python3 demo.py --model MIT-BIH \
    --input examples/mitbih_heartbeat.json \
    --output outputs/mit-bih_prediction.png

python3 demo.py --model PTB \
    --input examples/ptb_heartbeat.csv \
    --output outputs/ptb_prediction.png
```

Add `--show` to open the interactive Matplotlib window. Without it, the PNG is
written and the figure is closed.

Python API:

```python
from predict import ECGClassifier
from demo import visualize_prediction

classifier = ECGClassifier("MIT-BIH")
result = visualize_prediction(
    ecg_values,
    classifier=classifier,
    output_path="outputs/ecg_prediction.png",
    show=False,
)

print(result["predicted_class"])
print(result["output_path"])
```

### 8.8 Test execution

See [Section 7.5](#75-actual-test-outcomes) for the command and measured result.
The tests do not train models or execute the notebook; if the cache is absent,
cache-equivalence and sample-based inference tests report skips rather than
inventing data.

### 8.9 Experimental results locations

| File | Contents |
|---|---|
| `results/final_test_results.csv` | Final held-out metrics |
| `results/mit-bih_classification_report.csv` | MIT-BIH per-class report |
| `results/ptb_classification_report.csv` | PTB per-class report |
| `results/baseline_results.csv` | Dummy, LR, Gaussian NB, Decision Tree |
| `results/advanced_results.csv` | KNN, RBF SVM, MLP |
| `results/ensemble_results.csv` | RF, Extra Trees, AdaBoost, HistGB, XGBoost |
| `results/reduction_results.csv` | Variance, correlation, ANOVA, MI, PFA, PCA, LDA |
| `results/embedded_selection_results_v1.csv` | RFE, L1 and Extra Trees selection |
| `results/regularization_results_v1.csv` | L1, L2, Elastic Net |
| `results/imbalance_results_v1.csv` | Original, weighting, oversampling, SMOTE, undersampling |
| `results/tuning_screening_v1.csv` | 3-fold candidate screening |
| `results/tuning_final_v1.csv` | 5-fold shortlisted evaluation |
| `results/tuning_comparison_v1.csv` | Selected candidate comparison |
| `results/final_model_configs.json` | Selected configurations and CV F1 |
| `results/mit-bih_feature_importance.csv` | MIT-BIH permutation importance |
| `results/ptb_feature_importance.csv` | PTB permutation importance |
| `results/generalization_results.csv` | Test/CV comparison |

### 8.10 Reproduction guidance

Inference does not require the notebook; use the commands in Sections 8.5–8.7.
To reproduce the research, run the notebook top to bottom in the pinned
environment. That is a long process (full-dataset extraction, cross-validation,
SMOTE, randomized tuning) and is unnecessary for inference. The notebook is the
authoritative record and should remain unchanged.

### 8.11 File-size and licensing considerations

Approximate sizes in the existing project:

| File | Size | GitHub consideration |
|---|---:|---|
| `mitbih_train.csv` | 392.4 MiB | Exceeds GitHub's 100 MiB hard limit; not tracked |
| `mitbih_test.csv` | 98.1 MiB | Near the limit; not tracked |
| `ptbdb_normal.csv` | 18.1 MiB | Not tracked |
| `ptbdb_abnormal.csv` | 47.1 MiB | Not tracked |
| `cache/mit-bih_features.npz` | 141.2 MiB | Exceeds the hard limit; ignored |
| `cache/ptb_features.npz` | 18.9 MiB | Ignored as a regenerable cache |
| `models/mit-bih_classifier.joblib` | 3.05 MiB | Tracked |
| `models/ptb_classifier.joblib` | 0.36 MiB | Tracked |

Git LFS was not configured and no data were uploaded. For a public clone that
needs the datasets or the large MIT-BIH cache, use an external archive or a
release asset, or configure Git LFS deliberately. The small model artifacts are
well within normal GitHub limits and are intended to stay in version control so
that inference works immediately after cloning.

### 8.12 Interactive ECG Web Application

`app.py` adds a local Flask dashboard for presenting the frozen models. It is a
presentation and transport layer only: every request calls the existing
`ECGClassifier.predict` API, which in turn calls `features.py` and the saved
`.joblib` models. Feature extraction, validation rules and numerical precision
are unchanged, and no model is retrained.

The frontend is vanilla HTML, CSS and JavaScript. It has no CDN, external font
or third-party charting dependency, so it works offline after the Python
dependencies are installed. Flask 3.1.1 is already installed and pinned in
`requirements.txt`; the existing pins are unchanged.

**Launch**

```bash
python app.py
```

Open <http://127.0.0.1:8000>. The server binds to `127.0.0.1` with debug mode
and the automatic reloader disabled.

**Use**

1. Paste a JSON array of exactly 187 numbers into the text area.
2. Or drag and drop / choose a `.json` file. It is read in the browser and
   parsed locally; the server never stores the uploaded file.
3. Or load the existing MIT-BIH or PTB example heartbeat.
4. Choose both models (default), MIT-BIH only, or PTB only, then select
   **Analyze ECG**.
5. Inspect the separate result cards, waveform, technical summary and measured
   inference times. **Download Results** exports the actual JSON response.

**API**

- `GET /api/health` — actual readiness of both saved classifiers.
- `GET /api/examples/mitbih` and `GET /api/examples/ptb` — one existing example
  heartbeat per task.
- `POST /api/predict` — accepts
  `{"ecg_values": [187 numbers], "model": "both" | "MIT-BIH" | "PTB"}` and
  returns each selected model's actual prediction, class probabilities and
  measured inference time.

Invalid JSON, wrong content types, booleans, non-numeric values, wrong lengths,
NaN/infinity, out-of-range values and constant waveforms are rejected with
meaningful HTTP errors. Submitted arrays are not written to disk or logged, and
the request body is limited to 64 KiB.

The MIT-BIH and PTB outputs are independent. They solve different
classification tasks and are not combined into a consensus result.

```text
Browser interface
       |
       v
Flask prediction API
       |
       v
Existing ECGClassifier API
       |
       v
Existing feature extraction
       |
       v
Saved trained models
       |
       v
Prediction response
```

**Rubric alignment.** The interface supports the
[implementation and methodology](#4-model-implementation-and-methodology),
[organization and practical application](#6-organization-creativity-and-practical-application),
[code quality](#7-code-quality) and
[GitHub reproducibility](#8-github-organization) criteria. The existing
Matplotlib PNG workflow in `demo.py` remains unchanged. The interface is an
academic research prototype, not a clinical diagnostic tool; model
probabilities are not calibrated clinical confidence estimates.

### 8.13 Model card

[MODEL_CARD.md](MODEL_CARD.md) documents both frozen classifiers using a
standard model-card structure:

- **Model details** — names, version, type, classifiers, artifacts, classes,
  input contract and developers.
- **Intended use** — primary use, intended users and out-of-scope cases.
- **Model and data description** — datasets, class distributions, preprocessing,
  known biases, the 259-column feature representation and architecture.
- **Training and evaluation** — validation protocol, imbalance handling,
  hyperparameter search, environment, held-out metrics, per-class reports,
  baseline comparisons and two evaluation figures.
- **Ethical considerations** — fairness and bias, privacy and security.
- **Limitations and recommendations** — known limitations and guidance.
- **Additional information** — references, license and contact.

The evaluation figures are `outputs/model_card_evaluation.png` (headline
metrics, per-class F1 and cross-validation versus test) and
`outputs/model_card_baselines.png` (baseline progression). They are generated
from the saved result tables. The card reports the existing artifacts; no model
was retrained, refitted or re-evaluated to produce it. It is linked from the top
of this README and the repository structure above.

---

## 9. Responsible AI and ethical considerations

**Not a medical device.** The project is a coursework research prototype. It
has no regulatory clearance, no clinical validation, no post-market monitoring
and no guarantee of safety or effectiveness.

**Dataset bias and representativeness.** The datasets come from particular
recording environments and patient populations. Performance on other hardware,
leads, populations or preprocessing conventions is unknown. Patient identifiers
are unavailable, so patient-level leakage and patient-independent performance
cannot be assessed.

**Error costs.** False negatives and false positives have different clinical
consequences. Aggregate accuracy hides this; the per-class reports and
minority-class recall results are therefore essential. The PTB task is binary
and dataset-specific, not a general screen for all cardiac disease.

**Probability interpretation.** The model outputs are probabilities from the
classifier's predictive distribution. They are **not** calibrated clinical
confidence estimates. No Platt scaling, isotonic regression or temperature
scaling was applied. A high score can accompany an incorrect prediction, as the
notebook's error analysis notes.

**Visualization is not explanation.** The waveform plot shows the input; the
probability bars show model output. Neither establishes physiological
causation. Permutation importance is a model-behaviour diagnostic, not a
clinical finding.

**Data governance.** The datasets are not redistributed here. Users must comply
with the source databases' terms, institutional review requirements and
applicable privacy rules. The code is MIT-licensed; the data are not relicensed
by this repository.

**Intended use.** The appropriate use is education, methodology demonstration
and research experimentation. It should not be deployed autonomously, used for
triage, or presented to patients as a diagnosis.

**AI-assisted development disclosure.** Claude cursor, open code and chatGPT 
was used for formulating syntax reviewing, performance advice, algorithm formulation, 
documentation drafting and formating. The research design,
model selection, experiments and conclusions are the author's own work.
AI-generated suggestions were treated as drafts, not as authority.
  
**Human verification.** Every AI-suggested change was reviewed by the author
  before use. Results are not accepted on an AI tool's word, they come from
  the saved experiment files in `results/`, the held-out evaluation and the
  automated tests (`python3 -m unittest discover -s tests`).

---

## 10. Limitations and future work

### Limitations

1. **No patient-independent evaluation.** Patient identifiers are unavailable;
   exact duplicate checks do not prove patient-level independence.
2. **Padding and effective-length dependence.** The models use trailing-zero
   structure and effective length as features. A different segmentation or
   padding convention may change predictions.
3. **Recording-characteristic dependence.** High-frequency power, wavelet
   details and roughness features can reflect noise, hardware or lead placement
   rather than physiology.
4. **Uncalibrated probabilities.** The model scores are not clinically
   calibrated.
5. **Dataset-specific class definitions.** MIT-BIH's five labels and PTB's
   aggregate Abnormal label are not universal clinical ontologies.
6. **No external clinical validation.** All results are internal to the
   provided datasets and partitions.
7. **Fixed input format.** Input must already be a segmented, normalized,
   187-sample heartbeat. Arbitrary continuous ECG segmentation is not
   implemented, and ECG image digitization is not implemented.
8. **Single-beat context.** The model does not analyse rhythm, beat sequences,
   patient history, medication or multi-lead relationships.
9. **Selection methodology.** Hyperparameter search reused the cross-validation
   folds rather than performing nested cross-validation. Linear-selector
   convergence warnings reduce certainty for some reduction results.
10. **Voting and stacking were not implemented.** They were considered and
    intentionally omitted in favour of the strongest validated single models.

### Future work

- Obtain patient identifiers and repeat evaluation with patient-grouped splits.
- Validate externally on independent hospitals, devices and populations.
- Add probability calibration and report calibration curves.
- Build a validated beat-segmentation front end for continuous ECG.
- Explore rhythm- and context-aware models using neighbouring beats.
- Evaluate cost-sensitive thresholds and abstention behaviour.
- Add multi-lead and demographic fairness analyses where metadata permit.
- Perform nested cross-validation and prospective shadow-mode evaluation.
- Extend the published [model card](MODEL_CARD.md) with a dataset datasheet and
  external-validation results.

---

## 11. Conclusion

Beat by Beat combined domain-informed ECG feature engineering with classical
machine learning and a careful, fixed evaluation protocol. On the held-out
partitions, tuned XGBoost reached 98.64% accuracy and 0.9284 macro-F1 for
five-class MIT-BIH classification, while tuned HistGradientBoosting reached
99.04% accuracy and 0.9880 macro-F1 for binary PTB classification. The
MIT-BIH result is limited mainly by supraventricular and fusion recall; the PTB
result is strong on its dataset-specific binary task but is not evidence of
general cardiac-abnormality detection.

The project also demonstrates a reproducible path from research to a small,
inspectable application: the original notebook, cached feature matrices, saved
models and result files remain the source of truth, while `features.py`,
`predict.py`, `demo.py`, the tests and this README provide a standalone
inference and presentation layer. The system is an academic prototype. It is
not a clinical diagnostic tool, and its probabilities are not calibrated
clinical confidence estimates.

---

## 12. References and dataset attribution

### Datasets

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE
  Engineering in Medicine and Biology Magazine*. 2001;20(3):45–50.
  <https://physionet.org/content/mitdb/>
- Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG,
  Mietus JE, Moody GB, Peng C-K, Stanley HE. PhysioBank, PhysioToolkit, and
  PhysioNet: components of a new research resource for complex physiologic
  signals. *Circulation*. 2000;101(23):e215–e220.
  <https://physionet.org/>
- Bousseljot R, Kreiseler D, Schnabel A. Nutzung der EKG-Signaldatenbank
  CARDIODAT der PTB über das Internet. *Biomedizinische Technik*.
  1995;40(S1):317–318. <https://physionet.org/content/ptbdb/>

The four CSV derivatives used by the notebook are not redistributed in this
repository. Their exact download source is not recorded in the notebook; the
original database attributions above apply to the underlying recordings.

### Methods and software

- Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning
  in Python. *Journal of Machine Learning Research*. 2011;12:2825–2830.
- Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
- Lee G, Gommers R, Waselewski F, Wohlfahrt K, O'Leary A. PyWavelets: A Python
  package for wavelet analysis. *Journal of Open Source Software*.
  2019;4(36):1237.
- Harris CR, Millman KJ, van der Walt SJ, et al. Array programming with NumPy.
  *Nature*. 2020;585:357–362.
- Virtanen P, Gommers R, Oliphant TE, et al. SciPy 1.0: fundamental algorithms
  for scientific computing in Python. *Nature Methods*. 2020;17:261–272.
- McKinney W. Data Structures for Statistical Computing in Python.
  *SciPy 2010*.
- Hunter JD. Matplotlib: A 2D graphics environment. *Computing in Science &
  Engineering*. 2007;9(3):90–95.
- Hjorth B. EEG analysis based on time domain properties. *Electroencephalography
  and Clinical Neurophysiology*. 1970;29(3):306–310.

---

## 13. Research-only disclaimer

This repository is provided for academic research and education. It is not a
medical device, does not provide medical advice, and must not be used for
clinical diagnosis, treatment, triage or patient monitoring. Model outputs and
visual reports may be incorrect, are dataset-specific, and are not calibrated
clinical probabilities. Any clinical or operational use requires independent
validation, regulatory review, prospective testing and appropriate human
oversight. The authors and contributors accept no liability for clinical or
other decisions made using this software.
