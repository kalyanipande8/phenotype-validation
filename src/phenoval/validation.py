"""Scoring the definitions, comparing their cohorts, and — the point of the
study — measuring how much the downstream answer moves.

Three layers, in increasing order of how much they tell you:

1. **Classification metrics** against the known truth. Standard, and the part a
   real validation study buys with chart review.
2. **Cohort overlap.** Two definitions with identical sensitivity and PPV can
   still select substantially different people. Agreement statistics catch what
   marginal metrics hide.
3. **Effect-estimate sensitivity.** The same exposure and the same outcome,
   estimated within each definition's cohort. Because the generator gives every
   patient the *same* true effect, any variation here is caused by selection
   alone — which is the question a study team actually faces when choosing a
   definition, and the one that marginal metrics do not answer.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from .phenotypes import DEFINITIONS


def classification_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict:
    """Sensitivity, specificity, PPV, NPV, F1, and Youden's J."""
    truth = truth.astype(bool)
    predicted = predicted.astype(bool)

    tp = int(np.sum(truth & predicted))
    fp = int(np.sum(~truth & predicted))
    fn = int(np.sum(truth & ~predicted))
    tn = int(np.sum(~truth & ~predicted))

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else float("nan")

    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    ppv = ratio(tp, tp + fp)
    npv = ratio(tn, tn + fn)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_selected": tp + fp,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "youden_j": sensitivity + specificity - 1,
    }


def score_all(cohort, phenotype_frame: pd.DataFrame) -> pd.DataFrame:
    truth = cohort.patients.set_index("patient_id")["true_t2dm"].reindex(
        phenotype_frame.index
    ).to_numpy()
    rows = []
    for definition in DEFINITIONS:
        metrics = classification_metrics(
            truth, phenotype_frame[definition.short_name].to_numpy()
        )
        rows.append({"definition": definition.name, "short_name": definition.short_name, **metrics})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = int(np.sum(a | b))
    return float(np.sum(a & b) / union) if union else float("nan")


def overlap_matrix(phenotype_frame: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Jaccard index between every pair of definitions."""
    names = list(phenotype_frame.columns)
    matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, names):
        matrix.loc[a, b] = jaccard(
            phenotype_frame[a].to_numpy(), phenotype_frame[b].to_numpy()
        )
    return matrix


def pairwise_agreement(phenotype_frame: pd.DataFrame) -> pd.DataFrame:
    """Jaccard, Cohen's kappa, and the raw disagreement counts.

    Kappa is reported alongside Jaccard because they disagree in a useful way:
    two definitions that both select almost nobody can have a high kappa (they
    agree on the vast negative majority) and a low Jaccard (they rarely agree on
    the cases). For a low-prevalence phenotype, Jaccard is the more honest of the
    two and kappa is the one more often quoted.
    """
    rows = []
    for a, b in itertools.combinations(phenotype_frame.columns, 2):
        x = phenotype_frame[a].to_numpy().astype(bool)
        y = phenotype_frame[b].to_numpy().astype(bool)
        both = int(np.sum(x & y))
        only_a = int(np.sum(x & ~y))
        only_b = int(np.sum(~x & y))
        neither = int(np.sum(~x & ~y))

        n = len(x)
        observed = (both + neither) / n
        expected = ((both + only_a) * (both + only_b) + (only_b + neither) * (only_a + neither)) / (
            n * n
        )
        kappa = (observed - expected) / (1 - expected) if expected < 1 else float("nan")

        rows.append(
            {
                "definition_a": a,
                "definition_b": b,
                "both": both,
                "only_a": only_a,
                "only_b": only_b,
                "neither": neither,
                "jaccard": jaccard(x, y),
                "cohens_kappa": float(kappa),
                "pct_disagreement": round(100.0 * (only_a + only_b) / n, 3),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# The downstream question
# ---------------------------------------------------------------------------


def _adjusted_risk_difference(frame: pd.DataFrame, covariates: list[str]) -> tuple[float, float]:
    """IPTW risk difference of ``treated`` on ``outcome``.

    Stabilised weights from a logistic propensity model, with the variance from
    the effective sample size rather than the row count.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(frame[covariates].to_numpy(dtype=float))
    t = frame["treated"].to_numpy()
    y = frame["outcome"].to_numpy(dtype=float)

    if t.sum() < 20 or (1 - t).sum() < 20:
        return float("nan"), float("nan")

    ps = np.clip(
        LogisticRegression(max_iter=2000).fit(X, t).predict_proba(X)[:, 1], 1e-4, 1 - 1e-4
    )
    p_treat = t.mean()
    weights = np.where(t == 1, p_treat / ps, (1 - p_treat) / (1 - ps))

    w1, w0 = weights[t == 1], weights[t == 0]
    y1, y0 = y[t == 1], y[t == 0]
    p1 = float(np.average(y1, weights=w1))
    p0 = float(np.average(y0, weights=w0))
    ess1 = float(w1.sum() ** 2 / np.sum(w1**2))
    ess0 = float(w0.sum() ** 2 / np.sum(w0**2))
    se = float(np.sqrt(p1 * (1 - p1) / ess1 + p0 * (1 - p0) / ess0))
    return p1 - p0, se


def effect_sensitivity(cohort, phenotype_frame: pd.DataFrame) -> pd.DataFrame:
    """Estimate the same effect inside each definition's cohort.

    Also runs it on the **true** cohort, which is the benchmark no real study
    has. Covariates deliberately exclude ``true_t2dm`` and anything downstream
    of the phenotype.
    """
    patients = cohort.patients.set_index("patient_id")
    covariates = ["age", "is_male", "n_visits"]

    # HbA1c is a confounder but is missing for the untested. Median imputation
    # plus a missingness indicator keeps those patients in the analysis instead
    # of dropping them, which would itself be a selection the definitions
    # differ on.
    frame = patients.copy()
    frame["hba1c_missing"] = frame["hba1c"].isna().astype(int)
    frame["hba1c_imputed"] = frame["hba1c"].fillna(frame["hba1c"].median())
    covariates = covariates + ["hba1c_imputed", "hba1c_missing"]

    rows = []
    truth_mask = frame["true_t2dm"] == 1
    rd, se = _adjusted_risk_difference(frame[truth_mask], covariates)
    rows.append(
        {
            "cohort": "TRUE type 2 diabetes (unobtainable in practice)",
            "short_name": "truth",
            "n": int(truth_mask.sum()),
            "risk_difference": rd,
            "se": se,
            "ci_low": rd - 1.96 * se,
            "ci_high": rd + 1.96 * se,
        }
    )

    for definition in DEFINITIONS:
        mask = phenotype_frame[definition.short_name].reindex(frame.index).fillna(False)
        subset = frame[mask.to_numpy()]
        rd, se = _adjusted_risk_difference(subset, covariates)
        rows.append(
            {
                "cohort": definition.name,
                "short_name": definition.short_name,
                "n": int(len(subset)),
                "risk_difference": rd,
                "se": se,
                "ci_low": rd - 1.96 * se,
                "ci_high": rd + 1.96 * se,
            }
        )

    table = pd.DataFrame(rows)
    table["true_risk_difference"] = cohort.true_risk_difference
    table["bias"] = table["risk_difference"] - cohort.true_risk_difference
    table["covers_truth"] = (table["ci_low"] <= cohort.true_risk_difference) & (
        cohort.true_risk_difference <= table["ci_high"]
    )
    return table


def who_gets_missed(cohort, phenotype_frame: pd.DataFrame) -> pd.DataFrame:
    """Characterise the false negatives of each definition.

    A definition that misses people at random costs precision. A definition
    that misses *low-utilisation* people changes who the study is about, and
    that is not visible in sensitivity alone.
    """
    patients = cohort.patients.set_index("patient_id")
    cases = patients[patients["true_t2dm"] == 1]

    rows = []
    for definition in DEFINITIONS:
        selected = phenotype_frame[definition.short_name].reindex(cases.index).fillna(False)
        missed = cases[~selected.to_numpy()]
        found = cases[selected.to_numpy()]
        if missed.empty:
            rows.append({"definition": definition.name, "n_missed": 0})
            continue
        rows.append(
            {
                "definition": definition.name,
                "n_missed": int(len(missed)),
                "missed_pct_low_utiliser": round(
                    100.0 * float((missed["high_utiliser"] == 0).mean()), 1
                ),
                "found_pct_low_utiliser": round(
                    100.0 * float((found["high_utiliser"] == 0).mean()), 1
                ),
                "missed_mean_visits": round(float(missed["n_visits"].mean()), 2),
                "found_mean_visits": round(float(found["n_visits"].mean()), 2),
                "missed_mean_hba1c": round(float(missed["hba1c"].mean(skipna=True)), 2),
                "found_mean_hba1c": round(float(found["hba1c"].mean(skipna=True)), 2),
            }
        )
    return pd.DataFrame(rows)


def false_positive_sources(cohort, phenotype_frame: pd.DataFrame) -> pd.DataFrame:
    """Where each definition's false positives come from."""
    patients = cohort.patients.set_index("patient_id")
    non_cases = patients[patients["true_t2dm"] == 0]

    rows = []
    for definition in DEFINITIONS:
        selected = phenotype_frame[definition.short_name].reindex(non_cases.index).fillna(False)
        fp = non_cases[selected.to_numpy()]
        if fp.empty:
            rows.append({"definition": definition.name, "n_false_positives": 0})
            continue
        rows.append(
            {
                "definition": definition.name,
                "n_false_positives": int(len(fp)),
                "pct_type_1_diabetes": round(100.0 * float((fp["true_t1dm"] == 1).mean()), 1),
                "pct_prediabetes": round(100.0 * float((fp["prediabetes"] == 1).mean()), 1),
                "pct_neither": round(
                    100.0
                    * float(((fp["true_t1dm"] == 0) & (fp["prediabetes"] == 0)).mean()),
                    1,
                ),
            }
        )
    return pd.DataFrame(rows)


def replicate_effect_sensitivity(
    n_reps: int,
    base_config,
    effect_only_in_true_cases: bool,
    base_seed: int = 90_000,
) -> pd.DataFrame:
    """Repeat the whole study over independent cohorts and average.

    A single run cannot support any claim about which definition attenuates
    more. At n = 20,000 the standard error of the effect estimate within one
    definition's cohort is around 0.016, while the spread *across* definitions
    is around 0.009 — the differences are comfortably inside the noise, and
    reading an ordering off one run would be reading noise.

    Averaging over independent replicates shrinks the Monte Carlo error as
    1/sqrt(n_reps) while leaving any systematic attenuation untouched, which is
    what separates the two. The reported ``mc_se`` is the standard error *of the
    mean across replicates*, not the within-study standard error, so it says how
    precisely the systematic part has been pinned down.
    """
    from dataclasses import replace

    from .phenotypes import apply_all
    from .simulate import generate

    records: dict[str, list[float]] = {}
    truths: list[float] = []

    for rep in range(n_reps):
        config = replace(
            base_config,
            seed=base_seed + rep,
            effect_only_in_true_cases=effect_only_in_true_cases,
        )
        cohort = generate(config)
        frame = apply_all(cohort)
        truths.append(cohort.true_risk_difference)
        table = effect_sensitivity(cohort, frame)
        for _, row in table.iterrows():
            records.setdefault(row["short_name"], []).append(row["risk_difference"])

    truth = float(np.mean(truths))
    rows = []
    for short_name, values in records.items():
        arr = np.asarray([v for v in values if np.isfinite(v)])
        rows.append(
            {
                "short_name": short_name,
                "n_reps": len(arr),
                "mean_risk_difference": float(arr.mean()),
                "mc_se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
                "within_study_sd": float(arr.std(ddof=1)),
                "true_risk_difference": truth,
                "bias": float(arr.mean() - truth),
                "attenuation_pct": float(100.0 * (1 - arr.mean() / truth)),
            }
        )
    table = pd.DataFrame(rows)
    table["scenario"] = "effect only in true cases" if effect_only_in_true_cases else "homogeneous"
    return table


def attenuation_vs_ppv(
    metrics: pd.DataFrame, effects: pd.DataFrame, cohort
) -> pd.DataFrame:
    """Observed attenuation against the attenuation PPV alone predicts.

    When the effect exists only in true cases, a cohort that is a fraction
    ``PPV`` true cases should show an effect of ``PPV x true effect``: the
    non-cases contribute a null and dilute the average. That gives a
    quantitative prediction, not just a direction, and the measured estimate
    can be checked against it.

    Agreement is the interesting outcome. Disagreement would mean something
    beyond simple dilution is at work — differential selection on outcome risk,
    for instance — and would be worth more than the rule holding.
    """
    truth = float(cohort.true_risk_difference)
    merged = effects.merge(
        metrics[["short_name", "ppv", "sensitivity"]], on="short_name", how="inner"
    )
    merged["predicted_from_ppv"] = merged["ppv"] * truth
    merged["observed"] = merged["risk_difference"]
    merged["prediction_error"] = merged["observed"] - merged["predicted_from_ppv"]
    merged["attenuation_pct"] = 100.0 * (1 - merged["observed"] / truth)
    return merged[
        [
            "cohort",
            "ppv",
            "sensitivity",
            "observed",
            "predicted_from_ppv",
            "prediction_error",
            "attenuation_pct",
        ]
    ]


def estimate_spread(effects: pd.DataFrame) -> dict:
    """How much the answer moves across definitions — the headline number."""
    applied = effects[effects["short_name"] != "truth"].dropna(subset=["risk_difference"])
    values = applied["risk_difference"].to_numpy()
    truth = float(effects["true_risk_difference"].iloc[0])
    return {
        "min_estimate": float(values.min()),
        "max_estimate": float(values.max()),
        "spread": float(values.max() - values.min()),
        "spread_as_pct_of_true_effect": round(
            100.0 * float(values.max() - values.min()) / abs(truth), 1
        ),
        "max_abs_bias": float(np.abs(values - truth).max()),
        "n_definitions_covering_truth": int(applied["covers_truth"].sum()),
        "n_definitions": int(len(applied)),
    }
