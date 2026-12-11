# Readmission Prediction

**Stockholm University, Department of Computer and Systems Sciences**  
**Explainable AI (ML755N), HT2026, Group 1**

This project predicts whether a patient with diabetes will be readmitted to a hospital within 30 days of discharge. It uses logistic regression and explainability methods to investigate which recorded patient and hospital-encounter characteristics drive the model's predictions, how the model uses the HbA1c-measurement indicator across diagnosis groups, and when its predictions are sufficiently reliable to return a single label.

> **Important interpretation note:** The project explains the behaviour of a predictive model. It does not estimate causal effects of tests, treatments, or discharge decisions.

## Group members

- Alan Thomas Charly
- Ali Emre Nebiler
- Amirreza Sadraei
- Jiamin Song

## 1. Dataset

### Source

The project uses the **Diabetes 130-US Hospitals for Years 1999–2008** dataset (UCI Machine Learning Repository, dataset 296), originally studied by Strack et al. (2014).

- **UCI dataset page:** https://archive.ics.uci.edu/dataset/296
- **Data file used by the notebook:** https://archive.ics.uci.edu/static/public/296/data.csv
- **Original study:** Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/
- **Licence:** CC BY 4.0, as stated by the UCI dataset.

The dataset contains hospital encounters for patients with diabetes across 130 US hospitals during 1999–2008. The downloaded table has **101,766 encounters and 50 columns**. Its variables include demographic information, admission and discharge information, diagnoses, laboratory-test indicators and results, medication information, and previous utilisation of hospital services.

The notebook downloads the CSV directly from the UCI URL. No manual dataset download is required.

### Prediction target

The prediction is made at discharge. The target is whether the patient is readmitted within 30 days:

- `readmitted_30d = 1` when the original `readmitted` value is `<30`.
- `readmitted_30d = 0` when the original value is `>30` or `NO`.

The project therefore treats later readmission and no readmission as the same negative class.

## 2. Cohort selection

The original file contains multiple encounters for some patients. To obtain one observation per patient, the notebook applies the following steps:

| Step | Rule | Remaining encounters / patients |
|---|---|---:|
| Original data | All encounters | 101,766 encounters |
| First stay per patient | Sort by `encounter_id` and keep the first row for each `patient_nbr` | 71,518 |
| Exclude death or hospice | Remove discharge disposition IDs 11, 13, 14, 19, 20 and 21 | 69,973 |
| Exclude unknown gender | Remove rows with `gender == "Unknown/Invalid"` | **69,970** |

Keeping the encounter with the smallest `encounter_id` is the project's operational assumption for identifying a patient's first stay. The final cohort contains one row per patient.

In the final cohort, **6,277 patients (8.97%)** have a recorded readmission within 30 days. The target is imbalanced, so accuracy alone would not be an informative measure of model performance.

## 3. Feature preparation and data handling

The notebook constructs the feature table from the selected cohort. It starts with 42 features (10 numeric and 32 categorical) before the rare-drug consolidation step. The final table contains **31 features: 11 numeric and 20 categorical**.

### 3.1 Exclusions and missing values

- `encounter_id` and `patient_nbr` are used for cohort selection and split checks, not as model predictors.
- `weight` and `payer_code` are excluded: weight is mostly missing and payer code is primarily billing-related.
- Three medication columns with only one value in the cohort (`citoglipton`, `examide` and `glimepiride-pioglitazone`) are excluded because they contain no variation.
- Missing `race` and `medical_specialty` values are labelled `"Missing"`.
- The string `"None"` for a laboratory test is retained as a meaningful category indicating that the test was not measured; it is not treated as an ordinary missing value.
- The notebook reads `"?"`, empty strings and `"NaN"` as missing values.

### 3.2 Diagnosis features

The three diagnosis columns (`diag_1`, `diag_2` and `diag_3`) are converted from ICD-9 diagnosis codes into the nine groups used by Strack et al. (2014):

1. Circulatory
2. Respiratory
3. Digestive
4. Diabetes
5. Injury
6. Musculoskeletal
7. Genitourinary
8. Neoplasms
9. Other

The code converts numeric diagnosis codes to their integer part before applying the code ranges. Codes that do not match one of the specified groups, including V and E codes that cannot be converted to numbers by this procedure, are assigned to `Other`. Missing secondary diagnoses are labelled `Missing`; a missing main diagnosis (`diag_1`) is assigned to `Other`.

The same grouping rules are applied to all three diagnosis columns. The grouping follows the ranges described in Table 2 of Strack et al. (2014).

### 3.3 Admission and discharge features

The dataset stores admission type, admission source and discharge destination as numeric IDs. The notebook uses `IDS_mapping.csv` from the UCI dataset to interpret these codes, then groups them into project-defined categories:

- **Admission type:** Emergency, Urgent, Elective, or Other or unknown.
- **Admission source:** Emergency room, Referral, Transfer, or Other or unknown.
- **Discharge destination:** Home, Home with services, Other care facility, Left against advice, Unknown, or Other.

The grouping of codes into these broader categories is a project decision. Unlisted codes are assigned to the stated default category.

### 3.4 Age and HbA1c indicator

- The original `age` variable is stored in ten-year bands. It is converted to the midpoint of each band; for example, `[70-80)` becomes `75`.
- `a1c_measured` is set to `1` when `A1Cresult` is not `"None"` and to `0` otherwise. It represents whether an HbA1c test was recorded as measured, not the numerical HbA1c result.

### 3.5 Medication features and rare categories

Medication columns from `metformin` through `metformin-pioglitazone` are considered.

- Medication columns with a single value across the cohort are dropped.
- Among the remaining medication features, a medication used by fewer than 1% of training patients is treated as rare.
- The 12 rare medication indicators are combined into the numeric feature `n_other_drugs`, which counts how many of those rare drugs a patient received.
- The eight medication indicators that are not rare are retained as categorical features.

For categorical variables in the model pipeline, one-hot encoding is used. The first category is dropped as the reference category, and categories with a frequency below 1% are handled as infrequent categories by the encoder.

### 3.6 Final feature groups

**Numeric features (11):**

- `age`
- `time_in_hospital`
- `num_lab_procedures`
- `num_procedures`
- `num_medications`
- `number_diagnoses`
- `number_inpatient`
- `number_emergency`
- `number_outpatient`
- `a1c_measured`
- `n_other_drugs`

**Categorical features (20):**

- `race`
- `gender`
- `medical_specialty`
- `admission_type`
- `admission_source`
- `discharge`
- `diag_1`
- `diag_2`
- `diag_3`
- `max_glu_serum`
- `change`
- `diabetesMed`
- The eight retained medication indicators (selected from the medication columns based on variation and training-set frequency).

The notebook checks that the final feature matrix contains no missing values and that the number of feature rows matches the number of target values.

## 4. Train, calibration and test split

The 69,970 patients are split using stratified random sampling with `random_state = 42`:

| Split | Patients | Readmitted within 30 days | Purpose |
|---|---:|---:|---|
| Training | 41,982 | 3,766 | Fit the models |
| Calibration | 13,994 | 1,256 | Calibrate conformal prediction for Question 3 |
| Test | 13,994 | 1,255 | Evaluate and analyse the model |

The split is stratified by the target to preserve approximately the same readmission rate in each subset. Since the cohort contains one row per patient, the split is also by patient. The calibration subset is used only for Question 3; it is not used to fit the logistic regression model.

The random seed is fixed at `42` for reproducibility.

## 5. Model and baseline

### Baseline

A `DummyClassifier` with `strategy="prior"` predicts the readmission rate observed in the training data for every patient. It uses no patient features.

### Main model

The main model is **unpenalised logistic regression** implemented in a scikit-learn pipeline:

- Numeric features are passed through.
- Categorical features are one-hot encoded.
- The first category is dropped to provide a reference category.
- Infrequent categories are grouped by the encoder.
- The model uses `LogisticRegression(penalty=None, solver="newton-cholesky", max_iter=200)`.

The notebook also fits the prepared design matrix with `statsmodels.Logit` to obtain coefficient confidence intervals. The exponentiated coefficients are interpreted as odds ratios within this fitted model, holding the other model features constant.

For HbA1c, the plain `a1c_measured` column is replaced in the model design matrix by nine diagnosis-specific indicator features. Each indicates that HbA1c was measured and that the patient's main diagnosis belongs to the corresponding diagnosis group.

On the held-out test set, the notebook reports:

| Model | ROC AUC | Log-loss | Accuracy at 0.5 |
|---|---:|---:|---:|
| Training-rate baseline | 0.5000 | 0.3018 | 0.9103 |
| Logistic regression | 0.6443 | 0.2909 | 0.9100 |

The model's ROC AUC is 0.6443. The high accuracy is largely influenced by the fact that only about 9% of the cohort is readmitted within 30 days; accuracy should therefore not be interpreted on its own.

## 6. Feature handling and methods for each research question

### Question 1 — Which characteristics drive the prediction, and which can staff act on?

**Features used:** All 31 original predictor features in the final feature table.

**Permutation importance:**

- Each feature is shuffled across test patients while the other features are left unchanged.
- The change in negative log-loss is measured; a larger increase means the model relies more on that feature for its test predictions.
- The test set is divided into five stratified parts.
- Each feature is shuffled 20 times in each part, using the fixed random seed.
- The reported importance is used to rank the features and show variation across the five test parts.

**SHAP check:**

- A `shap.LinearExplainer` is applied to the fitted logistic regression model.
- The training design matrix is used as the reference and the test design matrix is explained.
- SHAP contributions from one-hot encoded columns are added back together under their corresponding original feature, so that the ranking can be compared at the original-feature level.
- Mean absolute SHAP values provide a second ranking; the signs indicate whether contributions move predictions towards higher or lower log-odds.

**Actionability classification:** Features are labelled according to whether hospital staff can act on them during the stay:

- No: age, gender, race, previous inpatient/emergency/outpatient visits, admission type/source, medical specialty, diagnoses and number of diagnoses.
- Partly: time in hospital, laboratory procedures, procedures, medications and discharge destination, because these may partly reflect the patient's condition.
- Yes: ordering tests and prescribing or changing medication, including HbA1c measurement, glucose testing and medication-related features.

The actionability labels are the project's interpretation, not a causal result.

### Question 2 — What does the model do with “HbA1c measured or not”, and does it depend on the diagnosis?

**Features examined:** `a1c_measured` and `diag_1` (main diagnosis).

**Diagnosis-specific model features:**

- The nine main-diagnosis groups are used to construct nine interaction indicators: `a1c_measured_in_<diagnosis group>`.
- Each indicator is `1` only when HbA1c was measured and the patient's main diagnosis belongs to that group.
- These nine indicators replace the plain `a1c_measured` column in the logistic regression design matrix, allowing the model to assign a different HbA1c coefficient to each main diagnosis group.

**Partial-dependence analysis:**

- For every test patient, the fitted model predicts once with `a1c_measured = 0` and once with `a1c_measured = 1`.
- The difference between the two predictions is averaged within each main-diagnosis group.
- This is a model-based comparison in which the same patient's other recorded features are held fixed.

**Stability check:**

- The same model is refitted 30 times on bootstrap samples drawn with replacement from the training patients.
- For each refitted model, the prediction difference between the HbA1c flag being off and on is calculated by diagnosis group.
- Each diagnosis group's difference is compared with the circulatory group. A difference is called stable if its sign is retained in at least 90% of the 30 refits.

**Observed-group comparison / confounding check:**

- In the training subset only, patients with and without HbA1c measured are compared within each main-diagnosis group.
- The comparison uses 11 recorded characteristics: age, previous inpatient stays, previous emergency visits, previous outpatient visits, days in hospital, number of diagnoses, number of medications, emergency admission, discharge home, diabetes medication changed, and on diabetes medication.
- Standardised mean differences (SMDs) are calculated. An absolute SMD greater than 0.1 is treated as a clear difference for this descriptive check.

This question describes how the fitted model responds to the measurement indicator. It does not show that measuring HbA1c causes a change in readmission risk, because staff chose which patients were tested.

### Question 3 — For which patients can the model give a reliable answer, and what characterises the others?

**Features used:** The same fitted logistic regression model and final feature set as in the other questions. No new feature subset is fitted for this question.

**Conformal prediction:**

- The fitted model is wrapped using `crepes.WrapClassifier`.
- The calibration subset is used to estimate class-conditional calibration thresholds.
- The main analysis uses an error rate (`alpha`) of 10%, selected before examining the results.
- Each test patient receives a prediction set: `{no}`, `{yes}`, or `{no, yes}`. The last set means the model cannot distinguish between the two labels.
- The analysis checks whether the true label is included in each prediction set and reports coverage separately for readmitted and not-readmitted patients.

**Checks:**

- Ordinary conformal prediction (one threshold for all patients) is compared with the class-conditional method.
- The class-conditional method is also checked at an error rate of 20%.

**Describing which patients receive each answer:**

The test patients' prediction-set types are examined by:

- `discharge` destination;
- number of inpatient stays in the year before, grouped as `0`, `1`, or `2 or more`;
- age band;
- `diag_1` (main diagnosis).

For the plot, levels with fewer than 50 test patients are omitted to avoid displaying very small groups.

**Age bands:** The test patients are divided into `under 50`, `50–69`, and `70 and over`. These cut-offs were chosen by the project as descriptive groupings; alternative cut-offs could produce different group comparisons.

### Extra B — Does the model work the same way for different age groups?

The same fitted model, prediction sets and class-conditional thresholds from Question 3 are used. No separate model is fitted for each age group.

For each of the three age bands, the notebook reports:

- number of test patients and number readmitted;
- ROC AUC;
- percentage receiving the `{no}` answer;
- class-conditional coverage of the true label for readmitted and not-readmitted patients at error rates of 10% and 20%, with 95% Wilson intervals;
- mean absolute SHAP values for the five features with the largest permutation importance.

This is a descriptive comparison of model performance and coverage across the defined age bands.

## 7. Limitations and interpretation

The results should be interpreted with the following limitations in mind:

- The data come from 130 US hospitals during 1999–2008; the results may not generalise to current practice or other healthcare systems.
- The analysis includes only each patient's first stay according to the project's smallest-`encounter_id` assumption.
- The final cohort excludes encounters ending in death or hospice and patients with unknown gender.
- The model has modest discrimination (test ROC AUC 0.6443).
- Odds ratios describe the fitted model's associations; they are not causal effects.
- Permutation importance and SHAP describe model reliance and prediction contributions. They do not establish statistical significance or causality.
- The HbA1c comparison is subject to confounding by indication: staff chose which patients received the test, and measured and unmeasured patients differ in recorded characteristics.
- The class-conditional conformal coverage target is an average class-level property under its assumptions. It is not a guarantee for every individual or every subgroup. The age-group analysis shows that coverage can differ between subgroups.
- The model uses age, gender and race. The project examines age-group differences, but does not establish that the model is fair.
- The project does not claim that changing a feature, ordering an HbA1c test, prescribing a medication, or choosing a different discharge destination would change a patient's readmission risk.

## 8. Reproducibility and how to run

### Google Colab

1. Open [Google Colab](https://colab.research.google.com).
2. Upload `main.ipynb` using **File → Upload notebook**.
3. Start with a fresh runtime.
4. Choose **Runtime → Run all**. The first code cell installs missing packages; the notebook downloads the dataset from UCI when the data-loading cell runs.
5. No GPU is required.

### Local setup (macOS or Linux)

The notebook specifies Python 3.13.

1. Place `main.ipynb` and `requirements.txt` in the same folder.
2. Create and activate a virtual environment:

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the project dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start JupyterLab:

   ```bash
   jupyter lab
   ```

5. Open `main.ipynb` and choose **Run → Run All Cells**.

The notebook fixes the random seed at `42`. It also prints the versions of the main packages when run. The recorded environment in the notebook includes Python 3.13.7, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, SHAP 0.54.1, statsmodels 0.15.0, crepes 0.9.1 and Matplotlib 3.10.0. Actual runtime versions may differ if dependencies are updated.

The notebook's recorded approximate run time was about 3 minutes on free Colab CPU and about 1.5 minutes on a Mac (timings recorded on 30 November).

## 9. Contributions and AI use

Ali Emre Nebiler and Amirreza Sadraei mainly worked on the code. Alan Thomas Charly and Jiamin Song mainly worked on the report. All four group members worked together on the poster based on the code results. Everyone contributed to both the code and report through comments and revisions.

Claude (Anthropic) drafted the code after the group members designed the methodology.

---

## References

- UCI Machine Learning Repository. **Diabetes 130-US Hospitals for Years 1999–2008**, dataset 296. https://archive.ics.uci.edu/dataset/296
- Strack, B., DeShazo, J. P., Gennings, C., et al. (2014). **Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.** https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/
****
