# Movement and mortality

How much does a week of wrist movement say about someone's risk of dying, and does it add anything a clinic
does not already know?

NHANES asked participants in 2011–2014 to wear a wrist accelerometer for a week, and the CDC later linked
them to death records. I trained on adults aged 50–79 examined in 2011–12 (1,895 people, 274 deaths) and
tested on different people examined in 2013–14 (1,935 people, 189 deaths).

![Model comparison](results/figures/discrimination.png)

## Results

| Cox model, tested on 2013–14 | C-index (95% CI) | 4.5-year AUC | Observed / expected deaths |
|---|---|---|---|
| Age + sex | 0.668 (0.627–0.707) | 0.662 | 1.02 |
| Age + sex + movement | 0.744 (0.706–0.780) | 0.756 | 1.02 |
| Age + sex + 17 clinical factors | 0.754 (0.722–0.785) | 0.759 | 1.05 |
| Everything | 0.782 (0.748–0.813) | 0.795 | 1.03 |

- Movement ranked people about as well as smoking, blood pressure, blood tests, diagnoses and self-rated
  health combined. The difference was −0.010 (CI −0.045 to 0.022), so a modest gap either way is possible.
- Adding movement to the clinical model raised the C-index by 0.028 (CI 0.007–0.048).
- Gradient boosting was no better than the penalised Cox model, so the simpler model is the headline.

That activity predicts mortality in this survey is already known; a 2024 study
([doi:10.1249/MSS.0000000000003497](https://doi.org/10.1249/MSS.0000000000003497)) reported it with the two
cycles pooled. This project adds a test on a later cohort, calibration, and the checks below.

## Is it just that sick people move less?

Partly, perhaps, so I tested it. I removed everyone who died within two years, had trouble walking or
rated their health as poor, then retrained and retested.

| Gain in C-index from adding movement to the clinical model | |
|---|---|
| Main test | +0.028 (0.007 to 0.048) |
| Cohorts swapped: train on 2013–14, test on 2011–12 | +0.030 (0.015 to 0.045) |
| Healthier people only (95 deaths) | +0.032 (−0.000 to 0.066) |

The gain did not shrink, although with fewer deaths its interval now touches zero. None of this shows that
moving more would make a given person live longer.

## Movement age

For each person I compared movement with what is typical for their age and sex, then expressed the difference
in risk as years of ageing.

![Movement age](results/figures/movement_age.png)

In the test cohort, 14.3% of the third who moved like someone older had died five years on, against 4.7% and 3.9%
in the other two thirds. Every five years of gap went with a 26% higher hazard after adjusting for age, sex
and all 17 clinical factors (hazard ratio 1.26, CI 1.18–1.35).

Read the scale loosely. The penalty in the Cox model shrinks the effect of age, which stretches the gap; its
standard deviation is 12.6 years. The ordering of people is more trustworthy than the number of years.

## Where it falls short

![Calibration](results/figures/calibration.png)

- **It is not equally calibrated for everyone.** Among White participants 72 died against 57.4 expected; among
  Other Hispanic participants 3 died against 8.4. Ethnicity is not a model input. Any real use would need
  recalibration and far more deaths per group; three of the five groups had fewer than 15.
- Discrimination was weakest at ages 60–69 (AUC 0.71).
- Risks are unweighted and describe this sample, not the US population. NHANES needs its survey weights for that.
- Confidence intervals resample the test cohort only, so they leave out uncertainty from refitting the model.
- People needed three valid days of wear, and those who skip the watch may differ from those who wear it.

## How it works

- `movemort/cohort.py` turns 30 raw CDC files into one row per person.
- `movemort/rhythm.py` turns hourly movement into features: total activity, the most active 10 hours, the least
  active 5, regularity from day to day, fragmentation and timing. Four principal components describe the shape of the day.
- `movemort/models.py` has a ridge-penalised Cox model and a discrete-time hazard model using gradient
  boosting. Imputation, scaling and components are learned from the training cohort only.
- `movemort/metrics.py` computes the C-index, AUC, Brier score, calibration and net benefit at 4.5 years. That
  horizon was chosen because nobody had been censored by then, and the code raises an error if anyone has.

## Run it

```bash
conda create -n movemort python=3.12 && conda activate movemort
pip install -r requirements.txt
python download.py   # about 320 MB from the CDC
python build.py
python run.py
python figures.py
python -m pytest
```

This is a research exercise, not a medical tool.

Data: National Center for Health Statistics, NHANES 2011–2012 and 2013–2014, and the 2019 public-use linked
mortality files.
