import numpy as np
import pandas as pd
import pytest
from lifelines.utils import concordance_index

from movemort.metrics import auc, c_index, calibration, net_benefit, outcome_at
from movemort.models import Cox, HazardGBM, partial_loglik
from movemort.rhythm import circular_window, interdaily_stability, one_person, participant_features


def cohort(n=1500, seed=0, beta=0.8):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    t = rng.exponential(12 / np.exp(beta * x))
    return pd.DataFrame({"x": x, "noise": rng.normal(size=n), "years": np.minimum(t, 7.0).clip(0.01),
                         "died": (t < 7).astype(int)}), pd.DataFrame(np.ones((n, 24)))


def test_window_wraps_past_midnight():
    p = np.ones(24)
    p[[22, 23, 0, 1, 2]] = 0
    low, mid = circular_window(p, 5, largest=False)
    assert low == 0 and mid == 0.5


def test_stability_is_one_for_identical_days_and_never_exceeds_one():
    day = np.sin(np.arange(24)) + 2
    assert interdaily_stability(np.tile(day, (5, 1))) == pytest.approx(1)
    x = np.random.default_rng(0).gamma(2, size=(3, 24))
    x[0, :20] = np.nan  # sparse hours used to push the ratio above 1
    assert 0 <= interdaily_stability(x) <= 1


def test_people_with_a_never_observed_hour_are_dropped():
    g = pd.DataFrame([(1, d, h, 100.0, 0.0, 60.0, 60.0) for d in range(4) for h in range(23)],
                     columns=["SEQN", "day", "hour", "mims", "asleep", "awake", "wear"])
    assert participant_features(g, 3)[0].empty


def test_more_movement_gives_higher_totals():
    x = np.tile(np.r_[np.full(8, 10.0), np.full(16, 600.0)], (4, 1))
    a, b = one_person(x, x * 0), one_person(x * 2, x * 0)
    assert b["log_total"] - a["log_total"] == pytest.approx(np.log(2))
    assert a["relative_amplitude"] == pytest.approx(b["relative_amplitude"])


def test_c_index_matches_lifelines():
    d, _ = cohort(400)
    risk = d.x.to_numpy() + np.random.default_rng(1).normal(size=400)
    ours = c_index(d.years.to_numpy(), d.died.to_numpy(), risk)
    assert ours == pytest.approx(concordance_index(d.years, -risk, d.died), abs=1e-6)


def test_auc_handles_ties():
    assert auc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_outcome_refuses_early_censoring():
    with pytest.raises(ValueError):
        outcome_at(np.array([3.0, 6.0]), np.array([0, 0]), 4.5)


def test_net_benefit_of_treating_nobody_is_zero():
    assert net_benefit(np.array([0, 1]), np.array([0.01, 0.02]), 0.1) == 0


def test_partial_loglik_small_case():
    # Risk sets {1,2,3}, {2,3}, {3} with equal hazards: -log 3 - log 2 - log 1
    assert partial_loglik(np.array([1.0, 2, 3]), np.array([1, 1, 1]), np.zeros(3)) == pytest.approx(-np.log(6))


@pytest.mark.parametrize("Model", [Cox, HazardGBM])
def test_models_recover_signal_with_calibrated_risk(Model):
    (a, pa), (b, pb) = cohort(seed=0), cohort(seed=1)
    risk = Model(["x", "noise"]).fit(a, pa).risk(b, pb, 4.5)
    y = outcome_at(b.years.to_numpy(), b.died.to_numpy(), 4.5)
    assert auc(y, risk) > 0.65
    assert 0.85 < calibration(y, risk)[0] < 1.15


def test_constant_columns_are_ignored():
    d, p = cohort(300)
    m = Cox(["x", "flat"]).fit(d.assign(flat=0.0), p)
    assert list(m.cox.params_.index) == ["x"]
