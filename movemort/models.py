"""Survival models that return absolute risk. Everything learned from data is learned in `fit`."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold


class Prep:
    """Median imputation, standardisation, and principal components of the 24-hour profile."""

    def __init__(self, columns, n_shapes=0):
        self.columns, self.n_shapes = list(columns), n_shapes

    def fit(self, people, profiles):
        self.columns = [c for c in self.columns if people[c].std() > 0]  # e.g. a criterion used to select the sample
        self.median = people[self.columns].median()
        X = people[self.columns].fillna(self.median)
        self.mean, self.sd = X.mean(), X.std()
        if self.n_shapes:
            self.pca = PCA(self.n_shapes, random_state=0).fit(np.log1p(profiles))
            self.shape_sd = self.pca.transform(np.log1p(profiles)).std(0)
        return self

    def transform(self, people, profiles):
        X = (people[self.columns].fillna(self.median) - self.mean) / self.sd
        if self.n_shapes:
            z = self.pca.transform(np.log1p(profiles)) / self.shape_sd
            X = X.join(pd.DataFrame(z, index=X.index, columns=[f"shape_{i + 1}" for i in range(self.n_shapes)]))
        return X


class Cox:
    """Ridge-penalised Cox model; the penalty is chosen by cross-validated partial likelihood."""
    PENALTIES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)

    def __init__(self, columns, n_shapes=0):
        self.prep = Prep(columns, n_shapes)

    @staticmethod
    def _fit(Z, people, penalty):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return CoxPHFitter(penalizer=penalty).fit(
                Z.assign(years=people.years, died=people.died), "years", "died")

    def fit(self, people, profiles):
        Z = self.prep.fit(people, profiles).transform(people, profiles)
        folds = list(KFold(5, shuffle=True, random_state=0).split(Z))

        def cv_score(p):
            total = 0.0
            for tr, te in folds:
                m = self._fit(Z.iloc[tr], people.iloc[tr], p)
                total += partial_loglik(people.years.to_numpy()[te], people.died.to_numpy()[te],
                                        (Z.iloc[te] @ m.params_).to_numpy())
            return total

        self.penalty = max(self.PENALTIES, key=cv_score)
        self.cox = self._fit(Z, people, self.penalty)
        return self

    def log_hazard(self, people, profiles):
        return (self.prep.transform(people, profiles) @ self.cox.params_).to_numpy()

    def risk(self, people, profiles, horizon):
        Z = self.prep.transform(people, profiles)
        return 1 - self.cox.predict_survival_function(Z, times=[horizon]).to_numpy()[0]


class HazardGBM:
    """Discrete-time survival: gradient boosting on half-years of follow-up, risk = 1 - prod(1 - hazard)."""
    STEP = 0.5

    def __init__(self, columns, n_shapes=0, seed=0):
        self.prep, self.seed = Prep(columns, n_shapes), seed

    def fit(self, people, profiles):
        X = self.prep.fit(people, profiles).transform(people, profiles)
        # A period counts if it was completed alive or ended in death; one cut short by censoring does not.
        n = np.where(people.died == 1, np.ceil(people.years / self.STEP), np.floor(people.years / self.STEP)).astype(int)
        idx = np.repeat(np.arange(len(X)), n)
        period = np.concatenate([np.arange(k) for k in n])
        y = (people.died.to_numpy()[idx] == 1) & (period == n[idx] - 1)
        self.model = LGBMClassifier(n_estimators=250, learning_rate=0.02, num_leaves=6, min_child_samples=160,
                                    subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=10.0,
                                    random_state=self.seed, n_jobs=2, verbose=-1)
        self.model.fit(X.iloc[idx].assign(period=period), y)
        return self

    def risk(self, people, profiles, horizon):
        X = self.prep.transform(people, profiles)
        alive = np.ones(len(X))
        for k in range(round(horizon / self.STEP)):
            alive *= 1 - self.model.predict_proba(X.assign(period=k))[:, 1]
        return 1 - alive


def partial_loglik(time, event, eta):
    """Breslow partial log-likelihood."""
    order = np.argsort(-time, kind="stable")
    t, e, x = time[order], event[order], eta[order]
    log_risk = np.logaddexp.accumulate(x)
    last = np.searchsorted(-t, -t, side="right") - 1  # tied times share one risk set
    return float(np.sum((x - log_risk[last])[e == 1]))
