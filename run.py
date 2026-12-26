"""Train on NHANES 2011-12, test on different people examined in 2013-14:  python run.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from movemort.cohort import CLINICAL
from movemort.metrics import auc, c_index, calibration, net_benefit, outcome_at
from movemort.models import Cox, HazardGBM
from movemort.rhythm import MOVEMENT

ROOT = Path(__file__).parent
HORIZON = 4.5  # years; the longest round figure at which nobody in either cohort is censored yet
BASE = ["age", "female"]
SPECS = {  # name: (columns, number of daily-shape components)
    "age_sex": (BASE, 0), "age_sex_movement": (BASE + MOVEMENT, 4),
    "clinical": (BASE + CLINICAL, 0), "clinical_movement": (BASE + CLINICAL + MOVEMENT, 4)}
ETHNICITY = {1: "Mexican American", 2: "Other Hispanic", 3: "White", 4: "Black", 6: "Asian"}


def r(x, k=3):
    return round(float(x), k)


def evaluate(test, risks, n_boot=2000, seed=0):
    t, e = test.years.to_numpy(), test.died.to_numpy()
    y = outcome_at(t, e, HORIZON)
    stats = {"c": lambda p, i: c_index(t[i], e[i], p[i]), "auc": lambda p, i: auc(y[i], p[i]),
             "brier": lambda p, i: np.mean((y[i] - p[i]) ** 2)}
    everyone = np.arange(len(t))
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(t), len(t)) for _ in range(n_boot)]
    boot = {n: {s: np.array([f(p, i) for i in draws]) for s, f in stats.items()} for n, p in risks.items()}

    def ci(a):
        return [r(q, 4) for q in np.percentile(a, [2.5, 97.5])]

    out = {"people": len(t), "deaths": int(e.sum()), "deaths_by_horizon": int(y.sum()), "models": {}, "gains": {}}
    for n, p in risks.items():
        oe, slope = calibration(y, p)
        out["models"][n] = {**{s: r(f(p, everyone), 4) for s, f in stats.items()},
                            **{s + "_ci": ci(boot[n][s]) for s in stats},
                            "observed_over_expected": r(oe), "calibration_slope": r(slope),
                            "net_benefit_10pct": r(net_benefit(y, p, 0.10), 4)}
    for a, b in [("cox_age_sex_movement", "cox_age_sex"), ("cox_age_sex_movement", "cox_clinical"),
                 ("cox_clinical_movement", "cox_clinical"), ("gbm_clinical_movement", "gbm_clinical"),
                 ("gbm_clinical_movement", "cox_clinical_movement")]:
        if a in risks and b in risks:
            out["gains"][f"{a} - {b}"] = {
                s: {"diff": r(stats[s](risks[a], everyone) - stats[s](risks[b], everyone), 4),
                    "ci": ci(boot[a][s] - boot[b][s])} for s in stats}
    return out


def fit_all(train, prof, gbm=True):
    fitted = {f"cox_{n}": Cox(*s).fit(train, prof.loc[train.index]) for n, s in SPECS.items()}
    if gbm:
        fitted |= {f"gbm_{n}": HazardGBM(*s).fit(train, prof.loc[train.index]) for n, s in SPECS.items()
                   if n.startswith("clinical")}
    return fitted


def predict(fitted, test, prof):
    return {n: m.risk(test, prof.loc[test.index], HORIZON) for n, m in fitted.items()}


def movement_age_gap(train, test, prof):
    """Years of ageing that would raise risk as much as this person's movement pattern does.

    Movement features are first compared with what is typical for the same age and sex, so the gap is
    not just age in disguise. gap = b_move . (x - E[x | age, sex]) / b_age, all from the training cohort.
    """
    m = Cox(BASE + MOVEMENT, 0).fit(train, prof.loc[train.index])
    b = m.cox.params_
    Z_tr, Z_te = m.prep.transform(train, prof.loc[train.index]), m.prep.transform(test, prof.loc[test.index])
    D = lambda Z: np.column_stack([np.ones(len(Z)), Z.age, Z.female, Z.age * Z.female])
    expected = np.linalg.lstsq(D(Z_tr), Z_tr[MOVEMENT].to_numpy(), rcond=None)[0]
    resid = Z_te[MOVEMENT].to_numpy() - D(Z_te) @ expected
    return pd.Series(resid @ b[MOVEMENT].to_numpy() / (b["age"] / m.prep.sd["age"]), index=test.index)


def adjusted_hazard(test, gap):
    """In the test cohort: hazard ratio per 5 years of gap, holding age, sex and every clinical factor fixed."""
    Z = test[BASE + CLINICAL].fillna(test[CLINICAL].median())
    Z = Z.loc[:, Z.std() > 0]
    d = Z.assign(gap5=gap.clip(*gap.quantile([0.01, 0.99])) / 5, years=test.years, died=test.died)
    s = CoxPHFitter(penalizer=0.0).fit(d, "years", "died").summary.loc["gap5"]
    return {"hr_per_5_years": r(s["exp(coef)"], 2),
            "ci": [r(s["exp(coef) lower 95%"], 2), r(s["exp(coef) upper 95%"], 2)], "p": float(f"{s['p']:.2g}")}


def subgroups(test, risk):
    y = outcome_at(test.years.to_numpy(), test.died.to_numpy(), HORIZON)
    groups = {"Women": test.female == 1, "Men": test.female == 0,
              **{f"{a}-{a + 9}": test.age.between(a, a + 9) for a in (50, 60, 70)},
              **{name: test.ethnicity == k for k, name in ETHNICITY.items()}}
    out = {}
    for name, g in groups.items():
        g = g.to_numpy()
        se = np.sqrt((risk[g] * (1 - risk[g])).sum())
        out[name] = {"people": int(g.sum()), "deaths": int(y[g].sum()), "expected": r(risk[g].sum(), 1),
                     "auc": r(auc(y[g], risk[g])) if y[g].sum() >= 15 else None,
                     "calibration_z": r((y[g].sum() - risk[g].sum()) / se, 2)}
    return out


if __name__ == "__main__":
    people = pd.read_csv(ROOT / "data/processed/people.csv", index_col=0)
    prof = pd.read_csv(ROOT / "data/processed/profiles.csv", index_col=0)
    train, test = people[people.cycle == "G"], people[people.cycle == "H"]
    fitted = fit_all(train, prof)
    risks = predict(fitted, test, prof)
    res = {"horizon_years": HORIZON, "main": evaluate(test, risks)}

    # The same comparison with the two cohorts swapped.
    res["swapped"] = evaluate(train, predict(fit_all(test, prof, gbm=False), train, prof), n_boot=500)
    # Reverse causation: illness makes people move less. Drop anyone who died within two years, and
    # anyone who already had trouble walking or rated their health as poor, from both cohorts.
    healthy = lambda d: d[~((d.died == 1) & (d.years <= 2)) & (d.walking_difficulty == 0) & (d.poor_health < 5)]
    a, b = healthy(train), healthy(test)
    res["healthy_only"] = evaluate(b, predict(fit_all(a, prof, gbm=False), b, prof), n_boot=1000)

    gap = movement_age_gap(train, test, prof)
    res["movement_age"] = {"gap_sd_years": r(gap.std(), 1), "corr_with_age": r(gap.corr(test.age), 3),
                           "adjusted": adjusted_hazard(test, gap),
                           "adjusted_healthy_only": adjusted_hazard(b, gap.loc[b.index])}
    res["subgroups"] = subgroups(test, risks["cox_clinical_movement"])
    res["cox_penalties"] = {n: m.penalty for n, m in fitted.items() if n.startswith("cox")}
    res["hazard_ratios_per_sd"] = {k: r(v, 2) for k, v in np.exp(
        fitted["cox_clinical_movement"].cox.params_).sort_values().items()}
    (ROOT / "results/metrics.json").write_text(json.dumps(res, indent=2))
    test[["age", "female", "years", "died"]].assign(gap=gap, **risks).to_csv(ROOT / "data/processed/test_risks.csv")
    for k in ("swapped", "healthy_only"):
        print(k, {n: (m["c"], m["auc"]) for n, m in res[k]["models"].items()}, json.dumps(res[k]["gains"]))
    print(json.dumps({k: res[k] for k in ("movement_age", "subgroups", "cox_penalties", "hazard_ratios_per_sd")}, indent=1))
