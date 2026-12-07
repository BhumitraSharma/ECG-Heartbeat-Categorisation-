# Model Card — Beat by Beat ECG Heartbeat Classification

Beat by Beat is an academic project with two independent heartbeat classifiers.
This card explains what they do, what data they were trained on, how they were
evaluated and where they should not be used. It describes the frozen artifacts
in this repository; no model was retrained for this document.

## Model Details

| | MIT-BIH model | PTB model |
|---|---|---|
| **Name** | Beat by Beat MIT-BIH classifier | Beat by Beat PTB classifier |
| **Version** | 1.0 | 1.0 |
| **Type** | Five-class classification | Binary classification |
| **Classifier** | XGBoost (`XGBClassifier`) | HistGradientBoosting (`HistGradientBoostingClassifier`) |
| **Artifact** | `models/mit-bih_classifier.joblib` | `models/ptb_classifier.joblib` |
| **Classes** | Normal, Supraventricular, Ventricular, Fusion, Unknown | Normal, Abnormal |
| **Input** | 259 features: 187 raw samples + 72 engineered | Same |
| **Developers** | Bhumitra Sharma, Ayush and Abhijot | Same |
| **Released** | 2026-12-07 | 2026-12-07 |
| **Repository** | [ECG-Heartbeat-Categorisation-](https://github.com/BhumitraSharma/ECG-Heartbeat-Categorisation-) | Same |

The version number is a repository label; the joblib files do not store one.
The artifacts come from the final research run on 2026-12-06.

## Intended Use

**Primary use.** Research, teaching and methodology demonstrations. Each model
takes one segmented, normalized 187-sample heartbeat and returns a class and
model probabilities.

**Intended users.** Students and instructors in AI 594, researchers comparing
ECG feature engineering and classical baselines, and developers studying the
inference and web packaging in this repository.

**Out of scope.** These models are not for clinical diagnosis, treatment,
triage, monitoring or autonomous medical decisions. They do not analyse
continuous rhythm strips, raw recordings, ECG images or wearable streams, and
they do not replace multi-lead or multi-beat context. They should not be used
on populations materially different from the source data without external
validation. A model probability is not a calibrated clinical confidence score.

## Model / Data Description

### Data

The models use four headerless CSV derivatives with 187 signal values and one
label per row. The notebook does not record the exact CSV download source. The
underlying databases are the MIT-BIH Arrhythmia Database and the PTB Diagnostic
ECG Database, distributed by PhysioNet.

| Dataset | Training rows | Test rows | Classes |
|---|---:|---:|---|
| MIT-BIH | 87,554 | 21,892 | Normal, Supraventricular, Ventricular, Fusion, Unknown |
| PTB | 11,636 | 2,909 | Normal, Abnormal |

MIT-BIH is heavily imbalanced. Normal beats are 82.8% of the training data and
fusion beats are 0.7%; the largest class is about 113 times the smallest. The
two PTB files contain 14,552 rows. Seven exact duplicates were removed, leaving
14,545, and a stratified 80/20 split with `random_state=37` produced the
training and test sets above. PTB is imbalanced 2.6:1 toward abnormal beats.

**Preprocessing**

- Each observation is an already-segmented, normalized heartbeat with 187
  samples at an assumed 125 Hz (about 1.5 seconds). Values are in `[0, 1]`.
- The data contain trailing zeros. The effective length is the last non-zero
  sample, and the padding is kept because effective length is informative in
  these datasets.
- Cleaning was minimal: only the seven PTB duplicates were removed. Missing,
  infinite, out-of-range and constant signals were checked and none remained.
- No exact waveform overlap was found between train and test. Patient
  identifiers are unavailable, so patient-level independence cannot be
  established.
- The source CSVs are not redistributed in this repository.

**Known biases.** The labels are dataset-specific; PTB `Abnormal` is an
aggregate label, not a general cardiac-abnormality ontology. The recordings
come from particular devices, lead placements, sites and populations. The CSVs
contain no demographic or device metadata, so fairness across sex, age,
ethnicity, geography or hardware cannot be measured. The split is not
patient-grouped, and effective length or high-frequency features may reflect
padding, noise or recording characteristics rather than physiology.

### Features

The input is 259 columns:

1. 187 raw signal values, preserving the normalized waveform and its padding.
2. 72 engineered features, appended in the saved metadata order.

| Group | Count | Examples |
|---|---:|---|
| Statistical | 11 | mean, standard deviation, median, peak-to-peak, RMS, energy, IQR, skewness, kurtosis, slope statistics |
| Effective length | 1 | position of the last non-zero sample |
| Roughness | 4 | first- and second-difference RMS and absolute-difference statistics |
| Frequency domain | 8 | dominant frequency, spectral centroid, spectral entropy, band powers from 0–62.5 Hz |
| Morphological | 10 | initial amplitude, peak/trough position and count, prominence, width |
| Segment-based | 16 | early/middle/late summary statistics and an early-to-late ratio |
| Wavelet (`db4`, level 3) | 20 | A3, D3, D2 and D1 mean absolute value, standard deviation, relative energy, entropy, maximum absolute value |
| Hjorth | 2 | mobility and complexity |

Features are extracted from the unpadded `float64` beat unless the feature is a
length measure, then cast to `float32` and validated against
`models/metadata.json`. The first 187 combined columns are the waveform cast to
`float32`; the engineered features follow. No extra scaler, filter,
interpolator or resampler is added at inference time beyond the operations
already inside the feature pipeline.

Permutation importance suggests MIT-BIH relies on wavelet detail statistics,
effective length and roughness, while PTB relies strongly on high-frequency
power and second-order signal differences. This is a model-behaviour
diagnostic, not evidence of clinical causation.

### Architecture

Both models are tree ensembles over the same 259-column input. They output
class probabilities with `predict_proba`; the predicted class is the highest
probability.

| Task | Classifier | Classes | Imbalance handling |
|---|---|---|---|
| MIT-BIH | XGBoost | 5 | Balanced sample weights |
| PTB | HistGradientBoosting | 2 | Original distribution |

**MIT-BIH:** `n_estimators=250`, `max_depth=8`, `learning_rate=0.1`,
`subsample=0.8`, `colsample_bytree=0.7`, `min_child_weight=1`,
`reg_alpha=0.5`, `reg_lambda=5`.

**PTB:** `max_iter=350`, `learning_rate=0.1`, `max_leaf_nodes=15`,
`min_samples_leaf=20`, `l2_regularization=0`.

The saved artifacts contain 259 input features and classes `[0, 1, 2, 3, 4]`
for MIT-BIH and `[0, 1]` for PTB. They are about 3.1 MiB and 364 KiB.

## Training and Evaluation

### Training

- One fixed stratified five-fold split,
  `StratifiedKFold(n_splits=5, shuffle=True, random_state=37)`, was reused
  across the baseline, feature-selection, imbalance and tuning experiments.
- Raw, engineered and combined representations were compared; the combined
  representation was selected for both final models.
- MIT-BIH used `compute_sample_weight("balanced", y)`. PTB kept the original
  distribution because class weighting slightly reduced its cross-validated
  macro-F1.
- `ParameterSampler` generated 36 candidates across XGBoost, HistGB and MLP
  groups. Candidates were screened on three folds, the top two per group were
  evaluated on all five, and selection used macro-F1. This was not nested
  cross-validation, but the test partitions stayed untouched until the end.
- Each selected configuration was refitted on the full training partition,
  evaluated once on test and saved with `joblib.dump(..., compress=3)`.
- The environment was Python 3.10.0 with the pinned versions in
  `requirements.txt` (numpy 1.26.4, pandas 2.2.3, scipy 1.11.4, scikit-learn
  1.4.2, xgboost 3.2.0, PyWavelets 1.8.0, joblib 1.6.0). No GPU is required.
- Training took about 183.9 seconds for MIT-BIH and 2.9 seconds for PTB on the
  project machine.

### Evaluation

Held-out test results from `results/final_test_results.csv`:

| Metric | MIT-BIH | PTB |
|---|---:|---:|
| Test samples | 21,892 | 2,909 |
| Accuracy | 0.9864 | 0.9904 |
| Balanced accuracy | 0.9153 | 0.9873 |
| Macro precision | 0.9430 | 0.9887 |
| Macro recall | 0.9153 | 0.9873 |
| Macro-F1 | 0.9284 | 0.9880 |
| Weighted-F1 | 0.9861 | 0.9904 |
| MCC | 0.9549 | 0.9760 |
| ROC-AUC | 0.9953 | 0.9975 |
| Average precision | 0.9501 | 0.9982 |
| Log loss | 0.0508 | 0.0350 |

![Held-out evaluation](outputs/model_card_evaluation.png)

**MIT-BIH per class**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9904 | 0.9956 | 0.9930 | 18,118 |
| Supraventricular | 0.9000 | 0.7932 | 0.8432 | 556 |
| Ventricular | 0.9700 | 0.9599 | 0.9649 | 1,448 |
| Fusion | 0.8608 | 0.8395 | 0.8500 | 162 |
| Unknown | 0.9937 | 0.9882 | 0.9910 | 1,608 |
| Macro average | 0.9430 | 0.9153 | 0.9284 | 21,892 |

**PTB per class**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9851 | 0.9802 | 0.9827 | 809 |
| Abnormal | 0.9924 | 0.9943 | 0.9933 | 2,100 |
| Macro average | 0.9887 | 0.9873 | 0.9880 | 2,909 |

MIT-BIH makes about 298 errors in 21,892 beats; supraventricular and fusion
recall are the weakest. PTB makes about 12 false negatives and 16 false
positives in the abnormal/normal framing. Some wrong predictions still receive
high probabilities, so the scores are not calibrated confidence estimates.

### Baselines

![Baseline comparison](outputs/model_card_baselines.png)

The combined representation and tree ensembles clearly outperform the linear
and single-tree baselines. The final test scores are close to their
cross-validation scores, but both remain internal to these datasets.

## Ethical Considerations

**Fairness and bias.** The CSVs have no patient identifiers, demographics,
device metadata or site labels, so fairness across sex, age, ethnicity,
geography and hardware cannot be measured. The datasets are not representative
of all clinical settings. MIT-BIH is dominated by normal beats; PTB is
imbalanced toward abnormal beats and uses an aggregate label. The split is not
patient-grouped, so patient-level leakage cannot be ruled out. Balanced sample
weights for MIT-BIH, per-class reporting, fixed splits and duplicate/overlap
audits are partial mitigations, not proof of fairness.

**Privacy.** The source datasets are public research resources. The CSV
derivatives are not redistributed here, and the saved files contain no patient
identifiers. The web demo processes arrays in memory and does not intentionally
log or store them, but operators should not submit identifiable patient data
without authorization.

**Security.** The models are joblib/pickle artifacts. Only load trusted files,
because deserialization can execute arbitrary code. The Flask demo binds to
localhost and has no authentication, TLS or production hardening. Input
validation and a 64 KiB request limit reduce accidental misuse but are not a
security guarantee. No adversarial, denial-of-service or model-extraction
testing was performed.

## Limitations and Recommendations

### Known limitations

1. **No patient-independent evaluation.** Patient identifiers are unavailable;
   duplicate checks do not prove patient-level independence.
2. **Padding and effective-length dependence.** The models use trailing-zero
   structure and effective length, so a different segmentation or padding
   convention may change predictions.
3. **Recording-characteristic dependence.** High-frequency power, wavelet
   details and roughness can reflect noise, hardware or lead placement rather
   than physiology.
4. **Uncalibrated probabilities.** No Platt scaling, isotonic regression or
   temperature scaling was applied.
5. **Dataset-specific labels and no external validation.** MIT-BIH's five
   classes and PTB's aggregate abnormal label are not universal clinical
   ontologies, and all results are internal to these datasets.
6. **Fixed single-beat input.** Input must be a segmented, normalized 187-sample
   heartbeat. The models do not use rhythm, neighbouring beats, patient
   history, medication or multi-lead relationships.
7. **Selection methodology.** Hyperparameter search reused the cross-validation
   folds rather than performing nested cross-validation.
8. **No demographic fairness analysis.** The required metadata are absent.

### Recommendations for use

- Use the models for education, research and methodology comparison only.
- Preserve the exact input contract: one segmented, normalized 187-value
  heartbeat with the same padding and feature pipeline used in training.
- Report per-class metrics and confusion matrices, not only accuracy.
- Validate externally on independent hospitals, devices and populations before
  making any operational claim.
- Repeat evaluation with patient-grouped splits and, where metadata permit,
  demographic fairness analyses.
- Calibrate probabilities and report calibration curves before presenting
  scores as risk estimates.
- Keep model artifacts, dependencies and preprocessing versions pinned, and
  monitor for drift outside this coursework setting.
- Do not expose the Flask demo publicly without authentication, TLS, rate
  limiting, secure model storage and a security review.

## Additional Information

### References

**Datasets**

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE
  Engineering in Medicine and Biology Magazine*. 2001;20(3):45–50.
  <https://physionet.org/content/mitdb/>
- Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG,
  Mietus JE, Moody GB, Peng C-K, Stanley HE. PhysioBank, PhysioToolkit, and
  PhysioNet. *Circulation*. 2000;101(23):e215–e220. <https://physionet.org/>
- Bousseljot R, Kreiseler D, Schnabel A. Nutzung der EKG-Signaldatenbank
  CARDIODAT der PTB über das Internet. *Biomedizinische Technik*.
  1995;40(S1):317–318. <https://physionet.org/content/ptbdb/>

**Methods and software**

- Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
- Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: Machine Learning
  in Python. *Journal of Machine Learning Research*. 2011;12:2825–2830.
- Lee G, Gommers R, Waselewski F, Wohlfahrt K, O'Leary A. PyWavelets: A Python
  package for wavelet analysis. *Journal of Open Source Software*.
  2019;4(36):1237.
- Hjorth B. EEG analysis based on time domain properties.
  *Electroencephalography and Clinical Neurophysiology*. 1970;29(3):306–310.

The full methodology and exploratory analysis are in [README.md](README.md)
and the research notebook.

### License

The repository code and saved model artifacts are provided under the MIT
License; see [LICENSE](LICENSE). The source datasets are not redistributed and
are not relicensed by this repository. Users must follow the original dataset
terms and attribution requirements.

### Contact

- Repository: <https://github.com/BhumitraSharma/ECG-Heartbeat-Categorisation->
- Issues: <https://github.com/BhumitraSharma/ECG-Heartbeat-Categorisation-/issues>
- Maintainer: Bhumitra Sharma
  ([@BhumitraSharma](https://github.com/BhumitraSharma))

---

**Research-only disclaimer.** This model card describes an academic prototype,
not a medical device. The models have no regulatory clearance, no clinical
validation and no guarantee of safety or effectiveness. They must not be used
for clinical diagnosis, treatment, triage or patient monitoring.
