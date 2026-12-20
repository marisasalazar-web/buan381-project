# Codebook: BUAN 381 project 

## Datasets and provenance
| Task | Dataset | Source | License | Collected |
|---|---|---|---|---|
| Regression | Diabetes 130-US Hospitals for Years 1999-2008 | UCI ML Repository #296, https://doi.org/10.24432/C5230J. Clore, Cios, DeShazo, Strack (2014); Health Facts database, 130 US hospitals | CC BY 4.0 | 1999-2008 |
| Classification | CDC Diabetes Health Indicators | UCI ML Repository #891; CDC Behavioral Risk Factor Surveillance System (BRFSS) telephone survey. 2015 per the Kaggle dataset page; the UCI page cites 2014 | CC0 1.0 Public Domain (stated on the Kaggle page that UCI links to) | 2015 |

Raw files (untouched) are in `data/raw/`. Cleaning is fully reproduced by `scripts/clean_data.py` (seed 381). Row accounting is in `data/cleaning_log.txt`.

## Regression: `data/hospital_clean.csv` (2,000 rows; one row = first hospital encounter of one patient)
Prediction problem: predict `time_in_hospital` from treatment-intensity and patient inputs. **Decision needed:** the strongest inputs (`num_medications`, `num_lab_procedures`) are recorded during the stay, so this is a retrospective expected-length-of-stay (case-mix) model, not an at-admission forecast. Stated as a limitation: the page treats this as a retrospective case-mix model.

| Variable | Type | Definition |
|---|---|---|
| row_id | id | 1-2000 after sampling |
| time_in_hospital | numeric (output) | Days in hospital, 1-14 |
| num_medications | numeric | Distinct medications administered during the encounter |
| num_lab_procedures | numeric | Lab tests performed |
| num_procedures | numeric | Non-lab procedures |
| number_diagnoses | numeric | Diagnoses entered |
| number_inpatient | numeric | Inpatient visits in the prior year |
| age_group | categorical | 0-39, 40-59, 60-79, 80+ (collapsed from 10-year bands) |
| gender | categorical | Male, Female |
| admission_type | categorical | Emergency/Urgent, Elective (recoded from admission_type_id) |

Cleaning steps: kept the first encounter per patient (101,766 -> 71,518); dropped gender Unknown/Invalid (3); kept Emergency/Urgent and Elective admissions only (dropped 8,062 with other or missing admission type); dropped `weight` (97% missing), `payer_code`, `medical_specialty`, `max_glu_serum`, `A1Cresult` (high missingness) and race (2% missing, not used); random sample of 2,000 rows, seed 381.

## Classification: `data/cdc_clean.csv` (2,000 rows; one row = one survey respondent)
Output `HighBP`: 1 = told by a professional they have high blood pressure (about 45% in the sample). The diabetes variable was not used as the output because only about 14% of respondents are positive.

| Variable | Type | Definition |
|---|---|---|
| HighBP | binary (output) | 1 = high blood pressure |
| BMI | numeric | Body mass index |
| Age | ordinal code, 1-13 | 5-year age bands, 1 = 18-24 ... 13 = 80+; treated as numeric (decision recorded) |
| GenHlth | ordinal code, 1-5 | Self-rated general health, 1 = excellent ... 5 = poor; treated as numeric |
| PhysHlth | numeric | Days of poor physical health in past 30 |
| MentHlth | numeric | Days of poor mental health in past 30 |
| HighChol | binary | High cholesterol |
| PhysActivity | binary | Any physical activity in past 30 days |
| Smoker | binary | Smoked at least 100 cigarettes in lifetime |
| Sex | binary | 0 = female, 1 = male |
| Income | ordinal code, 1-8 | Household income band; treated as numeric |
| Education | ordinal code, 1-6 | Education level; treated as numeric |

Cleaning steps: no missing values in raw file; 24,206 duplicate rows were kept because there is no respondent ID to tell duplicates from different people who gave identical answers; dropped BMI > 60 (805 rows); random sample of 2,000 rows, seed 381. Not used as inputs: `Diabetes_binary` and `HeartDiseaseorAttack` (related conditions; keep out to avoid circularity), plus remaining survey flags.

## Rule checks (raw data, one patient per row for hospital)
- Hospital: output vs `num_medications` r = 0.47, `num_lab_procedures` 0.33, `number_diagnoses` 0.23.
- CDC: HighBP vs Age 0.34, GenHlth 0.30, HighChol 0.30, BMI 0.21.
- Both pass 381's size and signal rules.


Code labels checked against the CDC 2015 BRFSS calculated-variables documentation: Age (_AGEG5YR) 1 = 18-24 ... 13 = 80 or older matches. Income and Education bands are consistent with the CDC groupings; GenHlth 1-5 is excellent to poor.
