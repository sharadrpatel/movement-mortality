"""Build one row per participant from the raw NHANES files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .rhythm import participant_features

SAMPLES_PER_S = 80
MIN_WEAR_MIN = 16 * 60   # a valid day has at least 16 h of classified wear
MIN_VALID_DAYS = 3
CLINICAL = ["current_smoker", "former_smoker", "bmi", "bmi_low", "sbp", "bp_medication", "diabetes", "hba1c",
            "cholesterol", "hdl", "heart_failure", "coronary_disease", "stroke", "cancer", "emphysema",
            "poor_health", "walking_difficulty"]


def read_xpt(path: Path) -> pd.DataFrame:
    d = pd.read_sas(path, format="xport")
    num = d.select_dtypes("number").columns
    d[num] = d[num].mask(d[num].abs() < 1e-70, 0.0)  # pandas decodes a SAS transport zero as 5.4e-79
    d["SEQN"] = d.SEQN.astype(int)
    return d


def read_mortality(path: Path) -> pd.DataFrame:
    """Column positions follow NCHS's own R_ReadInProgramAllSurveys.R."""
    d = pd.read_fwf(path, colspecs=[(0, 6), (14, 15), (15, 16), (16, 19), (45, 48)], header=None, na_values=["."],
                    names=["SEQN", "eligible", "died", "cause", "months"])
    return d[(d.eligible == 1) & d.months.notna()].astype({"died": int})


def hourly(raw: Path, letter: str) -> pd.DataFrame:
    """Hourly movement with a clock hour, restricted to valid days."""
    h = read_xpt(raw / f"PAXHR_{letter}.xpt")
    day1 = read_xpt(raw / f"PAXDAY_{letter}.xpt").groupby("SEQN").PAXMSTD.first().str.decode("ascii").str.strip()
    hms = day1.str.split(":", expand=True).astype(float)
    start = hms[0] * 3600 + hms[1] * 60 + hms[2]
    clock = h.SEQN.map(start) + h.PAXSSNHP / SAMPLES_PER_S
    h["hour"] = (clock // 3600 % 24).astype(int)
    h["day"] = h.PAXDAYH.str.decode("ascii").astype(int)
    h["wear"] = h.PAXWWMH + h.PAXSWMH
    h = h.rename(columns={"PAXMTSH": "mims", "PAXSWMH": "asleep", "PAXWWMH": "awake"})
    h = h[(h.PAXTMH == 60) & (h.mims >= 0)]
    day_wear = h.groupby(["SEQN", "day"]).wear.transform("sum")
    return h.loc[day_wear >= MIN_WEAR_MIN, ["SEQN", "day", "hour", "mims", "asleep", "awake", "wear"]]


def yes(x: pd.Series) -> pd.Series:
    """NHANES yes/no: 1 yes, 2 no, 7/9 refused or don't know."""
    return x.map({1.0: 1.0, 2.0: 0.0})


def clinical(raw: Path, letter: str) -> pd.DataFrame:
    t = {n: read_xpt(raw / f"{n}_{letter}.xpt").set_index("SEQN")
         for n in ("DEMO", "BMX", "BPX", "SMQ", "DIQ", "MCQ", "BPQ", "PFQ", "HUQ", "GHB", "TCHOL", "HDL")}
    out = t["DEMO"][["RIDAGEYR", "RIAGENDR", "RIDRETH3", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"]].rename(
        columns={"RIDAGEYR": "age", "RIDRETH3": "ethnicity", "WTMEC2YR": "weight"})
    out["female"] = (out.pop("RIAGENDR") == 2).astype(float)

    def col(table, name):
        return t[table][name].reindex(out.index)

    ever, now = yes(col("SMQ", "SMQ020")), col("SMQ", "SMQ040")
    out["current_smoker"] = ((ever == 1) & now.isin([1, 2])).astype(float).where(ever.notna())
    out["former_smoker"] = ((ever == 1) & (now == 3)).astype(float).where(ever.notna())
    out["bmi"] = col("BMX", "BMXBMI")
    out["bmi_low"] = (22.5 - out.bmi).clip(lower=0)  # risk rises at both ends of the BMI range
    out["sbp"] = t["BPX"][["BPXSY1", "BPXSY2", "BPXSY3"]].replace(0, np.nan).mean(axis=1).reindex(out.index)
    # BPQ050A is asked only of people told they have hypertension, so a skip means "not taking".
    out["bp_medication"] = (col("BPQ", "BPQ050A") == 1).astype(float)
    out["diabetes"] = col("DIQ", "DIQ010").map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0})
    out["hba1c"], out["cholesterol"] = col("GHB", "LBXGH"), col("TCHOL", "LBXTC")
    out["hdl"] = col("HDL", "LBDHDD")
    out["heart_failure"], out["stroke"] = yes(col("MCQ", "MCQ160B")), yes(col("MCQ", "MCQ160F"))
    chd, mi = yes(col("MCQ", "MCQ160C")), yes(col("MCQ", "MCQ160E"))
    out["coronary_disease"] = pd.concat([chd, mi], axis=1).max(axis=1)
    out["cancer"], out["emphysema"] = yes(col("MCQ", "MCQ220")), yes(col("MCQ", "MCQ160G"))
    out["poor_health"] = col("HUQ", "HUQ010").where(lambda x: x <= 5)
    out["walking_difficulty"] = col("PFQ", "PFQ061B").isin([2, 3, 4]).astype(float)
    return out


def build(raw: Path, letters=("G", "H")) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (participants, 24-hour profiles, flow counts)."""
    people, profiles, flow = [], [], {}
    for letter in letters:
        d = clinical(raw, letter)
        d = d.join(read_mortality(raw / f"MORT_{letter}.dat").set_index("SEQN")[["died", "months", "cause"]], how="left")
        d = d[d.age.between(50, 79)]  # NHANES groups everyone aged 80 and over as "80"
        n0 = len(d)
        d = d[d.months > 0]
        n1 = len(d)
        h = hourly(raw, letter)
        feats, prof = participant_features(h[h.SEQN.isin(d.index)], MIN_VALID_DAYS)
        d = d.join(feats, how="inner")
        flow[letter] = {"aged 50-79": n0, "with linked follow-up": n1, "with valid movement data": len(d),
                        "deaths": int(d.died.sum())}
        people.append(d.assign(cycle=letter, years=d.months / 12))
        profiles.append(prof.loc[d.index])
    return pd.concat(people), pd.concat(profiles), flow
