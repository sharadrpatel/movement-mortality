"""Draw the README figures from results/metrics.json and data/processed (run after run.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).parent
OUT = ROOT / "results/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200, "figure.constrained_layout.use": True})


def models(res):
    names = [("cox_age_sex", "Age + sex"), ("cox_age_sex_movement", "Age + sex + wrist movement"),
             ("cox_clinical", "Age + sex + 17 clinical factors"), ("cox_clinical_movement", "Everything")]
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    for i, (k, label) in enumerate(names):
        m = res["main"]["models"][k]
        y, colour = -i, BLUE if "movement" in k else MUTED
        ax.plot(m["c_ci"], [y, y], color=colour, lw=2, solid_capstyle="round")
        ax.plot(m["c"], y, "o", ms=9, color=colour, mec="white", mew=1.5)
        ax.annotate(f"{m['c']:.3f}", (m["c"], y), xytext=(0, 9), textcoords="offset points", ha="center", color=INK)
    ax.set_yticks([-i for i in range(4)], [n for _, n in names], color=INK)
    ax.set(xlabel="C-index in the 2013-14 cohort (0.5 = chance), with 95% interval", ylim=(-3.5, 0.7), xlim=(0.6, 0.85))
    ax.grid(axis="y", visible=False)
    fig.suptitle("A week of movement ranks risk about as well as a clinical work-up", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(OUT / "discrimination.png")


def movement_age(risks, profiles, res):
    third = pd.qcut(risks.gap, 3, labels=["low", "mid", "high"])
    style = {"low": (BLUE, "Moves like someone younger"), "mid": (MUTED, "Typical for age"),
             "high": (ORANGE, "Moves like someone older")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4))
    for k, (colour, label) in style.items():
        ids = risks.index[third == k]
        day = profiles.loc[ids].mean()
        a.plot(np.arange(24) + 0.5, day / 60, color=colour, lw=2)
        km = KaplanMeierFitter().fit(risks.years[ids], risks.died[ids])
        t = np.linspace(0, 5, 200)
        dead = 100 * (1 - km.survival_function_at_times(t).to_numpy())
        b.plot(t, dead, color=colour, lw=2, label=label)
        b.annotate(f"{dead[-1]:.1f}%", (5, dead[-1]), xytext=(5, 0), textcoords="offset points", va="center", color=INK)
    a.set(xlabel="Clock hour", ylabel="Movement (MIMS per minute)", xlim=(0, 24), ylim=(0, None), xticks=range(0, 25, 4))
    a.set_title("The average day of each third")
    b.set(xlabel="Years since examination", ylabel="Died (%)", xlim=(0, 5.6), ylim=(0, None), xticks=range(6))
    b.set_title("What happened to them")
    b.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.savefig(OUT / "movement_age.png")


def calibration(risks, res):
    p, h = risks.cox_clinical_movement, res["horizon_years"]
    y = ((risks.died == 1) & (risks.years <= h)).astype(float)
    g = pd.qcut(p, 10, labels=False)
    x, o, n = p.groupby(g).mean() * 100, y.groupby(g).mean(), y.groupby(g).size()
    se = np.sqrt((o * (1 - o)).clip(lower=0.5 / n) / n) * 196
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    top = max(x.max(), (o * 100 + se).max()) * 1.05
    ax.plot([0, top], [0, top], color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.errorbar(x, o * 100, yerr=[np.minimum(se, o * 100), se], fmt="o", ms=8, color=BLUE, mec="white", mew=1.2, lw=1.5)
    ax.set(xlabel=f"Predicted {h}-year risk (%)", ylabel="Observed deaths (%)", xlim=(0, top), ylim=(0, top))
    ax.set_title("Predicted risk against what happened, by tenth")
    ax.annotate("perfect calibration", (top * 0.86, top * 0.86), rotation=45, rotation_mode="anchor",
                xytext=(0, 5), textcoords="offset points", ha="center", color=MUTED, fontsize=9)
    fig.savefig(OUT / "calibration.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "results/metrics.json").read_text())
    risks = pd.read_csv(ROOT / "data/processed/test_risks.csv", index_col=0)
    profiles = pd.read_csv(ROOT / "data/processed/profiles.csv", index_col=0)
    models(res)
    movement_age(risks, profiles, res)
    calibration(risks, res)
