"""Invariants for the phenotype validation study."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phenoval import phenotypes, validation  # noqa: E402
from phenoval.simulate import GeneratorConfig, generate  # noqa: E402


@pytest.fixture(scope="module")
def cohort():
    return generate(GeneratorConfig(n_patients=12_000, seed=555))


@pytest.fixture(scope="module")
def frame(cohort):
    return phenotypes.apply_all(cohort)


# --- the generator -----------------------------------------------------------


def test_truth_is_drawn_before_any_observable_record(cohort):
    """Prevalence must match the configuration, not whatever the codes imply."""
    observed = cohort.patients["true_t2dm"].mean()
    assert observed == pytest.approx(cohort.config.prevalence_t2dm, abs=0.012)


def test_coding_is_incomplete_and_depends_on_utilisation(cohort):
    """If coding were complete, every ICD definition would be perfect and the
    study would measure nothing."""
    patients = cohort.patients.set_index("patient_id")
    coded = set(cohort.diagnoses[cohort.diagnoses["icd10"].str.startswith("E11")]["patient_id"])
    cases = patients[patients["true_t2dm"] == 1]
    is_coded = cases.index.isin(list(coded))

    assert is_coded.mean() < 0.95, "coding should be incomplete"
    high = cases[cases["high_utiliser"] == 1].index.isin(list(coded)).mean()
    low = cases[cases["high_utiliser"] == 0].index.isin(list(coded)).mean()
    assert high > low + 0.15, "coding completeness must depend on utilisation"


def test_non_cases_also_receive_diabetes_codes(cohort):
    """Without miscoding every definition would have PPV 1.0."""
    patients = cohort.patients.set_index("patient_id")
    coded = set(cohort.diagnoses[cohort.diagnoses["icd10"].str.startswith("E11")]["patient_id"])
    non_cases = patients[patients["true_t2dm"] == 0]
    assert non_cases.index.isin(list(coded)).mean() > 0.01


def test_diagnoses_never_duplicate_a_code_on_the_same_day(cohort):
    """'Two codes on separate days' is only meaningful if the generator does
    not hand out two rows with the same day."""
    assert not cohort.diagnoses.duplicated(subset=["patient_id", "icd10", "day"]).any()


def test_homogeneous_scenario_gives_everyone_the_same_effect():
    """Scenario 1's premise: any difference across definitions is selection."""
    cohort = generate(GeneratorConfig(n_patients=4000, seed=1, effect_only_in_true_cases=False))
    assert cohort.true_risk_difference == pytest.approx(
        cohort.config.true_risk_difference, abs=0.004
    )


def test_heterogeneous_scenario_confines_the_effect_to_true_cases():
    """The estimand stays the effect among true cases, so the two scenarios
    are directly comparable."""
    homogeneous = generate(GeneratorConfig(n_patients=6000, seed=2))
    confined = generate(GeneratorConfig(n_patients=6000, seed=2, effect_only_in_true_cases=True))
    assert confined.true_risk_difference == pytest.approx(
        homogeneous.true_risk_difference, abs=0.003
    )


# --- the definitions ---------------------------------------------------------


def test_definitions_do_not_read_the_truth_column(cohort):
    """A phenotype that peeks at true status is not a phenotype.

    Enforced by deleting the column before running them, so a definition that
    reads it raises KeyError rather than quietly scoring perfectly.
    """
    blinded = cohort.patients.drop(columns=["true_t2dm", "true_t1dm", "prediabetes"])
    for definition in phenotypes.DEFINITIONS:
        result = definition.apply(blinded, cohort.diagnoses, cohort.labs, cohort.drugs)
        assert result.dtype == bool
        assert len(result) == len(blinded)


def test_every_definition_returns_the_same_index(cohort, frame):
    assert list(frame.index) == sorted(cohort.patients["patient_id"])
    assert frame.notna().all().all()


def test_two_codes_is_a_subset_of_one_code(frame):
    """Requiring more evidence cannot select more people. A failure here means
    the code-counting logic is wrong, not that the definition is strict."""
    assert (frame["icd_2"] <= frame["icd_1"]).all()


def test_requiring_corroboration_selects_fewer_than_one_code_alone(frame):
    assert frame["strict"].sum() < frame["icd_1"].sum()


def test_composite_has_the_highest_sensitivity(cohort, frame):
    """It is the only definition that can find a case with no diagnosis code,
    via labs or drugs."""
    metrics = validation.score_all(cohort, frame).set_index("short_name")
    assert metrics.loc["composite", "sensitivity"] == metrics["sensitivity"].max()


def test_strict_has_the_highest_ppv(cohort, frame):
    metrics = validation.score_all(cohort, frame).set_index("short_name")
    assert metrics.loc["strict", "ppv"] == metrics["ppv"].max()


def test_the_sensitivity_specificity_tradeoff_is_real(cohort, frame):
    """The highest-sensitivity and highest-PPV definitions must be different
    ones, or there is no tradeoff to study."""
    metrics = validation.score_all(cohort, frame).set_index("short_name")
    assert metrics["sensitivity"].idxmax() != metrics["ppv"].idxmax()


# --- overlap -----------------------------------------------------------------


def test_definitions_disagree_substantially(frame):
    """Marginal metrics can be similar while the cohorts differ."""
    agreement = validation.pairwise_agreement(frame)
    assert agreement["jaccard"].min() < 0.85
    assert agreement["pct_disagreement"].max() > 1.0


def test_jaccard_is_symmetric_and_one_on_the_diagonal(frame):
    matrix = validation.overlap_matrix(frame)
    np.testing.assert_allclose(matrix.to_numpy(), matrix.to_numpy().T, atol=1e-12)
    np.testing.assert_allclose(np.diag(matrix.to_numpy()), 1.0, atol=1e-12)


def test_kappa_and_jaccard_can_disagree_in_direction(frame):
    """For a low-prevalence phenotype kappa is flattered by agreement on the
    negative majority, which is why both are reported."""
    agreement = validation.pairwise_agreement(frame)
    assert (agreement["cohens_kappa"] > agreement["jaccard"]).any()


# --- who gets missed ---------------------------------------------------------


def test_missed_cases_are_systematically_low_utilisers(cohort, frame):
    """The finding that matters for anyone using these cohorts: the people a
    code-based definition misses are not a random sample of cases."""
    missed = validation.who_gets_missed(cohort, frame)
    for _, row in missed.iterrows():
        if row.get("n_missed", 0) < 20:
            continue
        assert row["missed_pct_low_utiliser"] > 2 * row["found_pct_low_utiliser"], (
            f"{row['definition']} should miss low utilisers disproportionately"
        )


def test_false_positives_are_mostly_prediabetes(cohort, frame):
    sources = validation.false_positive_sources(cohort, frame)
    for _, row in sources.iterrows():
        if row.get("n_false_positives", 0) < 20:
            continue
        assert row["pct_prediabetes"] > 30.0


# --- the downstream question -------------------------------------------------


def test_homogeneous_effect_is_unbiased_under_every_definition():
    """Non-differential cohort misclassification does not bias a treatment
    effect that is the same in everyone. This is the scenario-1 result and it
    is the reason the scenario-2 result is interesting."""
    base = GeneratorConfig(n_patients=20_000)
    table = validation.replicate_effect_sensitivity(12, base, effect_only_in_true_cases=False)
    applied = table[table["short_name"] != "truth"]
    assert applied["attenuation_pct"].abs().max() < 15.0


def test_iptw_overestimates_in_small_cohorts_regardless_of_phenotype():
    """A caveat that is easy to mistake for a phenotype effect.

    At 20,000 patients each definition selects ~2,500 people and the estimates
    sit within a few percent of the truth. At 8,000 patients they select ~900,
    and *every* cohort — including the unobtainable true one — overestimates the
    effect by around 40%. The bias is in the estimator at that sample size, not
    in the definitions, and it moves all of them together.

    Pinned because the first version of this study's test suite ran at 8,000 and
    the failure looked like a phenotype finding.
    """
    small = validation.replicate_effect_sensitivity(
        12, GeneratorConfig(n_patients=8000), effect_only_in_true_cases=False
    ).set_index("short_name")
    large = validation.replicate_effect_sensitivity(
        12, GeneratorConfig(n_patients=20_000), effect_only_in_true_cases=False
    ).set_index("short_name")

    # The true cohort has no misclassification at all, so any bias there is the
    # estimator's.
    assert abs(small.loc["truth", "attenuation_pct"]) > 20.0
    assert abs(large.loc["truth", "attenuation_pct"]) < 15.0


def test_confined_effect_is_attenuated_in_proportion_to_impurity():
    """Scenario 2: every non-case contributes a null, so the estimate is
    diluted and the dilution tracks PPV.

    The assertion is on the *gap* between the least and most pure definitions,
    not on either absolute level. At 25 replicates the Monte Carlo error is
    still around 4 percentage points of attenuation, so an absolute threshold
    would be testing noise; the gap is the stable quantity and is the finding.
    """
    base = GeneratorConfig(n_patients=20_000)
    confined = validation.replicate_effect_sensitivity(
        25, base, effect_only_in_true_cases=True
    ).set_index("short_name")
    homogeneous = validation.replicate_effect_sensitivity(
        25, base, effect_only_in_true_cases=False
    ).set_index("short_name")

    cohort = generate(replace(base, seed=555))
    metrics = validation.score_all(cohort, phenotypes.apply_all(cohort)).set_index("short_name")
    lowest_ppv = metrics["ppv"].idxmin()
    highest_ppv = metrics["ppv"].idxmax()

    confined_gap = (
        confined.loc[lowest_ppv, "attenuation_pct"] - confined.loc[highest_ppv, "attenuation_pct"]
    )
    homogeneous_gap = (
        homogeneous.loc[lowest_ppv, "attenuation_pct"]
        - homogeneous.loc[highest_ppv, "attenuation_pct"]
    )

    assert confined_gap > 10.0, "impurity should cost the low-PPV definition real effect"
    assert confined_gap > homogeneous_gap + 8.0, (
        "the penalty for impurity must be specific to the confined-effect "
        "scenario, not present under a homogeneous effect too"
    )


def test_replication_shrinks_monte_carlo_error_below_the_spread():
    """The reason replication is necessary at all: in a single run the spread
    across definitions is smaller than the within-study standard error, so any
    ordering read off one run is noise."""
    base = GeneratorConfig(n_patients=8000)
    table = validation.replicate_effect_sensitivity(12, base, effect_only_in_true_cases=True)
    assert (table["mc_se"] < table["within_study_sd"]).all()


def test_effect_sensitivity_includes_the_unobtainable_true_cohort(cohort, frame):
    effects = validation.effect_sensitivity(cohort, frame)
    assert "truth" in set(effects["short_name"])
    assert effects.loc[effects["short_name"] == "truth", "n"].iloc[0] == cohort.n_true_cases


def test_classification_metrics_agree_with_a_hand_computed_case():
    truth = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    predicted = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    metrics = validation.classification_metrics(truth, predicted)
    assert metrics["tp"] == 2 and metrics["fp"] == 1 and metrics["fn"] == 1 and metrics["tn"] == 4
    assert metrics["sensitivity"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(4 / 5)
    assert metrics["ppv"] == pytest.approx(2 / 3)
