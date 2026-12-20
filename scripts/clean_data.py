"""Cleaning script for BUAN 381 project. Reproduces data/hospital_clean.csv and data/cdc_clean.csv.
Run from repo root: python3 scripts/clean_data.py   (needs pandas, numpy)"""
import pandas as pd, numpy as np
SEED = 381          # seed for the 2,000-row subsamples
N = 2000
log = []

# ---------- Regression dataset: Diabetes 130-US hospitals ----------
h = pd.read_csv('data/raw/diabetic_data.csv', na_values='?', low_memory=False)
log.append(f'hospital raw rows: {len(h)}')
h = h.sort_values('encounter_id').drop_duplicates('patient_nbr', keep='first')
log.append(f'after keeping first encounter per patient: {len(h)}')
n0 = len(h); h = h[h.gender.isin(['Male','Female'])]
log.append(f'dropped gender Unknown/Invalid: {n0-len(h)}')
adm = {1:'Emergency/Urgent',2:'Emergency/Urgent',7:'Emergency/Urgent',3:'Elective',4:'Newborn/Trauma/Other',5:'Not available',6:'Not available',8:'Not available'}
h['admission_type'] = h.admission_type_id.map(adm)
n0 = len(h); h = h[h.admission_type.isin(['Emergency/Urgent','Elective'])]
log.append(f'kept Emergency/Urgent and Elective admissions only: dropped {n0-len(h)}')
h['age_group'] = h.age.map({'[0-10)':'0-39','[10-20)':'0-39','[20-30)':'0-39','[30-40)':'0-39','[40-50)':'40-59','[50-60)':'40-59','[60-70)':'60-79','[70-80)':'60-79','[80-90)':'80+','[90-100)':'80+'})
cols = ['time_in_hospital','num_medications','num_lab_procedures','num_procedures','number_diagnoses','number_inpatient','age_group','gender','admission_type']
hs = h[cols].dropna().sample(N, random_state=SEED).reset_index(drop=True)
hs.insert(0,'row_id',np.arange(1,N+1))
hs.to_csv('data/hospital_clean.csv', index=False)
log.append(f'hospital final subsample: {len(hs)} rows (seed {SEED})')

# ---------- Classification dataset: CDC Diabetes Health Indicators (BRFSS) ----------
c = pd.read_csv('data/raw/diabetes_binary_health_indicators_BRFSS2015.csv')
log.append(f'cdc raw rows: {len(c)}; duplicate rows kept (no respondent ID): {int(c.duplicated().sum())}')
n0 = len(c); c = c[c.BMI <= 60]
log.append(f'dropped BMI > 60 (implausible/outlier): {n0-len(c)}')
cols = ['HighBP','BMI','Age','GenHlth','PhysHlth','MentHlth','HighChol','PhysActivity','Smoker','Sex','Income','Education']
cs = c[cols].astype(int).sample(N, random_state=SEED).reset_index(drop=True)
cs.insert(0,'row_id',np.arange(1,N+1))
cs.to_csv('data/cdc_clean.csv', index=False)
log.append(f'cdc final subsample: {len(cs)} rows (seed {SEED})')
open('data/cleaning_log.txt','w').write('\n'.join(log)+'\n'); print('\n'.join(log))
