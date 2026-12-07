# Model Card — Beat by Beat ECG Heartbeat Classification

This model card documents the two frozen classifiers in this repository. It is
based on the saved model artifacts and result files from the final research run;
no model was retrained or re-evaluated to produce this document.

## Model Details

| Field | MIT-BIH model | PTB model |
|---|---|---|
| **Model name** | Beat by Beat — MIT-BIH five-class classifier | Beat by Beat — PTB binary classifier |
| **Model version** | 1.0 (frozen artifact; no version string is embedded in the file) | 1.0 (frozen artifact; no version string is embedded in the file) |
| **Model type** | Supervised multi-class classification | Supervised binary classification |
| **Classifier** | `XGBClassifier` (XGBoost) | `HistGradientBoostingClassifier` (scikit-learn) |
| **Artifact** | `models/mit-bih_classifier.joblib` | `models/ptb_classifier.joblib` |
| **Classes** | Normal, Supraventricular, Ventricular, Fusion, Unknown | Normal, Abnormal |
| **Input contract** | 259 features: 187 raw values + 72 engineered features | 259 features: 187 raw values + 72 engineered features |
| **Developers** | Bhumitra Sharma (GitHub: [@BhumitraSharma](https://github.com/BhumitraSharma)) | Bhumitra Sharma |
| **Release date** | Model card: 2026-12-07; artifacts: final research run dated 2026-12-06 | Model card: 2026-12-07; artifacts: final research run dated 2026-12-06 |
| **Repository** | <https://github.com/BhumitraSharma/ECG-Heartbeat-Categorisation-> | Same repository |

The repository also provides a Python inference API (`predict.py`), a PNG report
generator (`demo.py`) and a local Flask dashboard (`app.py`). Those components
load the saved artifacts; they do not train or modify them.

## Intended Use

### Primary use

The models are intended for academic research, teaching and methodology
demonstration. They classify one already-segmented, normalized 187-sample
heartbeat and return a dataset-specific class plus model probabilities. They can
be used to inspect the research pipeline, compare the two tasks and demonstrate
how a frozen model can be packaged for local inference.

### Intended users

- Students and instructors working with the AI 594 coursework.
- Researchers and reviewers examining ECG feature engineering and classical
  machine-learning baselines.
- Developers studying the inference and web-application packaging in this
  repository.

### Out-of-scope use cases

The models are **not** intended for:

- clinical diagnosis, treatment selection, triage, patient monitoring or
  autonomous medical decision-making;
- continuous ECG rhythm analysis or detection of arrhythmias that require
  multi-beat or multi-lead context;
- raw ECG recordings, ECG photographs, wearable-device streams or
  unsegmented waveforms;
- patients or populations that differ materially from the source datasets,
  without external validation;
- regulatory, insurance, employment or other high-stakes decisions;
- claiming that a model probability is a calibrated clinical confidence score.

## Model / Data Description

### Data used

The notebook consumes four headerless CSV derivatives containing 187 signal
values plus one integer label per row. The exact CSV download source is not
recorded in the notebook. The underlying source databases are the MIT-BIH
Arrhythmia Database and the PTB Diagnostic ECG Database, distributed through
PhysioNet; citations are listed under [References](#references).

| Dataset | Training rows | Held-out test rows | Classes |
|---|---:|---:|---|
| MIT-BIH | 87,554 | 21,892 | Normal, Supraventricular, Ventricular, Fusion, Unknown |
| PTB | 11,636 | 2,909 | Normal, Abnormal |

**MIT-BIH class distribution**

| Split | Normal | Supraventricular | Ventricular | Fusion | Unknown |
|---|---:|---:|---:|---:|---:|
| Training | 72,471 | 2,223 | 5,788 | 641 | 6,431 |
| Test | 18,118 | 556 | 1,448 | 162 | 1,608 |

Normal beats are 82.77% of the MIT-BIH training data; fusion beats are 0.73%.
The largest-to-smallest training-class ratio is approximately 113:1.

**PTB cleaning and split**

The two PTB files contain 14,552 rows. Seven exact duplicate rows were removed,
leaving 14,545 observations. A stratified 80/20 split with `random_state=37`
produced 11,636 training rows and 2,909 test rows. The cleaned PTB task has a
2.6:1 abnormal-to-normal imbalance.

**Preprocessing**

- Each observation is an already-segmented, normalized heartbeat with exactly
  187 samples at an assumed sampling rate of 125 Hz (approximately 1.5 seconds).
- Values are normalized to `[0, 1]`; the data contain trailing zero padding.
- The effective signal length is the position of the last non-zero sample.
  Padding is retained as part of the model input because effective length is
  informative in these datasets.
- Cleaning was deliberately minimal: only the seven exact PTB duplicates were
  removed; missing values, infinite values, out-of-range values, all-zero
  signals and constant signals were checked and none remained.
- Exact waveform overlap between train and test was checked; none was detected.
  Patient identifiers are unavailable, so patient-level independence cannot be
  established.
- The source CSVs are not redistributed in this repository.

**Known data biases and caveats**

- Class imbalance is severe for MIT-BIH and substantial for PTB.
- The class definitions are dataset-specific. In particular, PTB `Abnormal` is
  an aggregate label, not a general cardiac-abnormality ontology.
- The datasets reflect particular recording environments, hardware, lead
  placements and patient populations. Demographic and device metadata are not
  present in the CSV derivatives, so fairness across sex, age, ethnicity,
  geography or device type cannot be assessed.
- The split is not patient-grouped. A patient could contribute different beats
  to training and test partitions; the exact-overlap audit does not rule this
  out.
- Effective length and high-frequency features may encode padding, noise or
  recording characteristics rather than physiology.

### Features

The final representation is **259 columns**:

1. **187 raw signal values** (`signal_000` … `signal_186`), preserving the
   normalized waveform and its trailing-zero structure.
2. **72 engineered features** appended in the saved metadata order.

| Feature group | Count | Examples / significance |
|---|---:|---|
| Statistical | 11 | mean, standard deviation, median, peak-to-peak, RMS, energy, IQR, skewness, kurtosis, slope statistics |
| Effective length | 1 | position of the last non-zero sample; captures padding/segmentation structure |
| Roughness | 4 | first- and second-difference RMS and absolute-difference statistics |
| Frequency domain | 8 | dominant frequency, spectral centroid, spectral entropy and band powers from 0–62.5 Hz |
| Morphological | 10 | initial amplitude, peak/trough position and count, prominence and width |
| Segment-based | 16 | early/middle/late summary statistics plus an early-to-late ratio |
| Wavelet (`db4`, level 3) | 20 | A3, D3, D2 and D1 mean absolute value, standard deviation, relative energy, entropy and maximum absolute value |
| Hjorth | 2 | mobility and complexity |

Features are extracted from the unpadded `float64` beat unless the feature is
explicitly a length measure. The 72 features are cast to `float32` and validated
against `models/metadata.json`. The first 187 combined columns are the input
waveform cast to `float32`; the engineered features follow in the saved order.
No additional scaler, filter, interpolator or resampler is added at inference
time beyond the operations inside the feature pipeline (Welch PSD, wavelet
resampling to 128 samples and the original numerical calculations).

Permutation importance indicates that MIT-BIH relies on wavelet detail
statistics, effective length and roughness, while PTB relies strongly on
high-frequency power and second-order signal differences. Importance is a
model-behaviour diagnostic, not evidence of clinical causation.

### Model architecture

Both models are tree-based classifiers operating on the same 259-column
combined representation. They output class probabilities through
`predict_proba`; the predicted class is the class with the highest probability.

| Task | Classifier | Classes | Imbalance handling |
|---|---|---|---|
| MIT-BIH | XGBoost `XGBClassifier` | 5 | Balanced sample weights |
| PTB | HistGradientBoosting `HistGradientBoostingClassifier` | 2 | Original distribution |

**MIT-BIH selected hyperparameters**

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

**PTB selected hyperparameters**

```json
{
  "l2_regularization": 0,
  "learning_rate": 0.1,
  "max_iter": 350,
  "max_leaf_nodes": 15,
  "min_samples_leaf": 20
}
```

The saved artifacts contain 259 input features and classes `[0, 1, 2, 3, 4]`
for MIT-BIH and `[0, 1]` for PTB. The artifacts are approximately 3.1 MiB and
364 KiB respectively.

## Training and Evaluation

### Training procedure

- **Validation design:** one fixed stratified five-fold split,
  `StratifiedKFold(n_splits=5, shuffle=True, random_state=37)`, reused across
  baseline, feature-selection, imbalance and tuning experiments.
- **Representation selection:** raw, engineered and combined representations
  were benchmarked; the combined representation was selected for both final
  models.
- **Imbalance handling:** MIT-BIH used `compute_sample_weight("balanced", y)`;
  PTB retained the original distribution because class weighting slightly
  reduced its cross-validated macro-F1.
- **Hyperparameter search:** `ParameterSampler` generated 36 candidate
  configurations across XGBoost, HistGB and MLP groups. Candidates were screened
  on three of the five folds; the top two per group were evaluated on all five
  folds. Selection used macro-F1.
- **Selection caveat:** this was not nested cross-validation. The same five
  folds supported screening and final cross-validated comparison. The held-out
  test partitions remained untouched until final evaluation.
- **Final fit:** each selected configuration was refitted on the complete
  training partition, evaluated once on the held-out test partition, and
  serialized with `joblib.dump(..., compress=3)`.
- **Environment:** Python 3.10.0 with pinned versions in `requirements.txt`,
  including numpy 1.26.4, pandas 2.2.3, scipy 1.11.4, scikit-learn 1.4.2,
  xgboost 3.2.0, PyWavelets 1.8.0, imbalanced-learn 0.14.2 and joblib 1.6.0.
  No GPU-specific training path is required.
- **Measured training time on the project machine:** approximately 183.9 s for
  MIT-BIH and 2.9 s for PTB.

### Evaluation metrics

Final held-out test results from `results/final_test_results.csv`:

| Metric | MIT-BIH | PTB |
|---|---:|---:|
| Test samples | 21,892 | 2,909 |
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

| Dataset | Five-fold CV macro-F1 | Test macro-F1 |
|---|---:|---:|
| MIT-BIH | 0.929855 | 0.928424 |
| PTB | 0.988408 | 0.987996 |

The small CV-to-test gaps do not establish patient-independent generalization.

**MIT-BIH per-class results**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9904 | 0.9956 | 0.9930 | 18,118 |
| Supraventricular | 0.9000 | 0.7932 | 0.8432 | 556 |
| Ventricular | 0.9700 | 0.9599 | 0.9649 | 1,448 |
| Fusion | 0.8608 | 0.8395 | 0.8500 | 162 |
| Unknown | 0.9937 | 0.9882 | 0.9910 | 1,608 |
| Macro average | 0.9430 | 0.9153 | 0.9284 | 21,892 |

**PTB per-class results**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9851 | 0.9802 | 0.9827 | 809 |
| Abnormal | 0.9924 | 0.9943 | 0.9933 | 2,100 |
| Macro average | 0.9887 | 0.9873 | 0.9880 | 2,909 |

The MIT-BIH errors total roughly 298 beats out of 21,892. Supraventricular and
fusion recall remain the weakest. PTB has approximately 12 false negatives and
16 false positives in the abnormal/normal framing. Some incorrect predictions
receive high model probabilities; the scores are not calibrated confidence
estimates.

### Baseline comparison

The following are best five-fold cross-validation macro-F1 values from the
saved benchmark tables, not held-out test results. They are included to show
the progression from simple baselines to the selected models.

| Model / representation | MIT-BIH macro-F1 | PTB macro-F1 |
|---|---:|---:|
| Dummy baseline | 0.1811 | 0.4192 |
| Logistic Regression, combined | 0.8453 | 0.9158 |
| Decision Tree, combined | 0.8181 | 0.9171 |
| MLP, combined | 0.9097 | 0.9746 |
| XGBoost, combined | 0.9155 | 0.9842 |
| HistGradientBoosting, combined | 0.9069 | 0.9864 |
| Final tuned model, five-fold CV | **0.9299** | **0.9884** |
| Final tuned model, held-out test | **0.9284** | **0.9880** |

The combined representation and tree ensembles clearly outperform the linear
and single-tree baselines. The final test scores are close to their
cross-validation scores, but they remain internal to the provided datasets.

## Ethical Considerations

### Fairness and bias

- The CSV derivatives do not contain patient identifiers, demographic
  attributes, device metadata or recording-site labels. Fairness across sex,
  age, ethnicity, geography and hardware therefore cannot be measured.
- The source datasets are not representative of all clinical environments.
  Performance may degrade on different lead placements, devices, noise levels,
  populations or preprocessing conventions.
- MIT-BIH is dominated by normal beats and has very few fusion beats. PTB is
  imbalanced toward abnormal examples and uses an aggregate abnormal label.
  Aggregate accuracy can hide clinically important minority-class errors.
- The split is not patient-grouped. Patient-level leakage and
  patient-independent performance cannot be ruled out.
- Mitigations in this project include balanced sample weights for MIT-BIH,
  per-class reporting, fixed and documented splits, duplicate/overlap audits,
  and explicit limitations. These are partial mitigations, not proof of
  fairness.

### Privacy

- The underlying datasets are public research resources. The CSV derivatives
  are not redistributed in this repository, and the saved files contain no
  patient identifiers.
- The local web demo processes submitted arrays in memory and does not
  intentionally persist or log their contents. Operators must still avoid
  submitting identifiable or sensitive patient data without appropriate
  authorization and governance.
- Users are responsible for complying with the source databases' terms,
  institutional review requirements and applicable privacy law.

### Security

- The saved models are Python `joblib` artifacts. Deserializing untrusted
  joblib/pickle files can execute arbitrary code; only load artifacts from this
  trusted repository.
- The Flask application is a local demonstration tool. It binds to
  `127.0.0.1`, has no authentication, no TLS and no production hardening. It
  must not be exposed as a public clinical service.
- Input validation, a 64 KiB request limit and JSON-only API errors reduce
  accidental misuse; they are not a security guarantee. No adversarial
  robustness, denial-of-service or model-extraction assessment was performed.
- Model probabilities are not calibrated. A high score can accompany an
  incorrect prediction and must not be treated as clinical certainty.

## Limitations and Recommendations

### Known limitations

1. **No patient-independent evaluation.** Patient identifiers are unavailable;
   exact duplicate checks do not prove patient-level independence.
2. **Padding and effective-length dependence.** The models use trailing-zero
   structure and effective length as features. A different segmentation or
   padding convention may change predictions.
3. **Recording-characteristic dependence.** High-frequency power, wavelet
   details and roughness features can reflect noise, hardware or lead placement
   rather than physiology.
4. **Uncalibrated probabilities.** No Platt scaling, isotonic regression or
   temperature scaling was applied.
5. **Dataset-specific labels.** MIT-BIH's five classes and PTB's aggregate
   abnormal label are not universal clinical ontologies.
6. **No external clinical validation.** All results are internal to the
   provided datasets and partitions.
7. **Fixed input format.** Input must already be a segmented, normalized,
   187-sample heartbeat. Continuous ECG segmentation and ECG image digitization
   are not implemented.
8. **Single-beat context.** The models do not use rhythm, neighbouring beats,
   patient history, medication or multi-lead relationships.
9. **Selection methodology.** Hyperparameter search reused the
   cross-validation folds rather than performing nested cross-validation.
   Some linear-selector experiments produced convergence warnings.
10. **No demographic fairness analysis.** Required metadata are absent.
11. **No ensemble.** Voting and stacking were considered but not implemented.

### Recommendations for use

- Use the models for education, research and methodology comparison only.
- Preserve the exact input contract: one segmented, normalized, 187-value
  heartbeat, with the same padding and feature pipeline used during training.
- Report per-class metrics and confusion matrices, not only accuracy.
- Validate externally on independent hospitals, devices and populations before
  making any operational claim.
- Repeat evaluation with patient-grouped splits and, where metadata permit,
  demographic fairness analyses.
- Calibrate probabilities and report calibration curves before presenting
  scores as risk estimates.
- Use human oversight and do not use the output for diagnosis, triage,
  treatment or patient monitoring.
- Keep model artifacts, dependencies and preprocessing versions pinned; monitor
  for drift if the pipeline is ever used outside this coursework setting.
- Do not expose the Flask demo publicly without authentication, TLS, rate
  limiting, secure model storage and a formal security review.

## Additional Information

### References

**Datasets**

- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE
  Engineering in Medicine and Biology Magazine*. 2001;20(3):45–50.
  <https://physionet.org/content/mitdb/>
- Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG,
  Mietus JE, Moody GB, Peng C-K, Stanley HE. PhysioBank, PhysioToolkit, and
  PhysioNet: components of a new research resource for complex physiologic
  signals. *Circulation*. 2000;101(23):e215–e220. <https://physionet.org/>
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

The full research methodology, exploratory analysis and additional references
are in [README.md](README.md) and the research notebook.

### License

The repository code and saved model artifacts are provided under the MIT
License; see [LICENSE](LICENSE). The source datasets are not redistributed and
are **not** relicensed by this repository. Users must follow the original
dataset terms and attribution requirements.

### Contact

- Repository: <https://github.com/BhumitraSharma/ECG-Heartbeat-Categorisation->
- Issues and questions:
  <https://github.com/BhumitraSharma/ECG-Heartbeat-Categorisation-/issues>
- Maintainer: Bhumitra Sharma ([@BhumitraSharma](https://github.com/BhumitraSharma))

---

**Research-only disclaimer.** This model card describes an academic prototype,
not a medical device. The models have no regulatory clearance, no clinical
validation and no guarantee of safety or effectiveness. They must not be used
for clinical diagnosis, treatment, triage or patient monitoring.
