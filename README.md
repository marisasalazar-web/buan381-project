# Predicting Hospital Stays and High Blood Pressure: Choosing a Model

BUAN/ECON 381 project. One self-contained page, `index.html`, compares models by cross-validation for two tasks:

- **Regression:** predict `time_in_hospital` (days) from encounter data. Source: Diabetes 130-US Hospitals for Years 1999-2008, UCI #296 (CC BY 4.0).
- **Classification:** predict `HighBP` (0/1) from survey answers. Source: CDC Diabetes Health Indicators, UCI #891, BRFSS 2015 (CC0).

Live page: _add your GitHub Pages link here_

## Layout
| Path | What it is |
|---|---|
| `index.html` | The finished page (open offline in any current browser) |
| `data/raw/` | Untouched downloads |
| `data/hospital_clean.csv`, `data/cdc_clean.csv` | Cleaned data (2,000 rows each) |
| `data/cleaning_log.txt`, `codebook.md` | Row accounting and every cleaning step; variable definitions |
| `scripts/clean_data.py` | Raw to cleaned data (seed 381) |
| `scripts/replication.R`, `scripts/replication.py` | Reproduce every coefficient and error in the page's benchmark and tuning tables |
| `scripts/train_row_ids_*_seed381.csv` | Training row ids exported from the page |
| `src/`, `scripts/build_page.py` | Page source and the script that builds `index.html` |
| `prompt-log.md` | AI prompt log |

## Reproduce
```
python3 scripts/build_page.py          # rebuild index.html from src/
cd scripts && python3 replication.py   # needs numpy, pandas, scipy
cd scripts && Rscript replication.R    # base R only
```
Each script prints page value, script value and difference for 155 numbers and flags any difference beyond three significant digits (currently 0 flagged).
