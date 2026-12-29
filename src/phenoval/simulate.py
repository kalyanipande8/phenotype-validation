"""Synthetic EHR with a known true disease status per patient.

The whole study depends on one property: **true type 2 diabetes status is drawn
first, and every observable record is generated conditional on it.** Codes, labs
and prescriptions are downstream of the truth, never the other way around. That
is what makes sensitivity and PPV measurable rather than assumed, and it is the
thing a real validation study has to buy with manual chart review.

The generator models the three mechanisms that actually make code-based
phenotypes disagree, because a generator without them would make every
definition look equally good:

**1. Coding is incomplete.** Not every diabetic patient carries a diabetes
diagnosis code. Coding completeness depends on how much care the person
receives: someone with two visits a year is far more likely to be coded than
someone with one. This is what makes ICD-only definitions miss people, and it
makes them miss *low-utilisation* people specifically.

**2. Codes are used loosely.** Rule-out visits, pre-diabetes coded as diabetes,
and copy-forward in problem lists all put diabetes codes on people who do not
have it. These are usually isolated codes, which is why requiring two codes on
separate days is the oldest trick in the phenotyping literature.

**3. Type 1 diabetics look like type 2 on several definitions.** They have
diabetes codes, abnormal HbA1c, and insulin. A definition that keys on
"diabetes code + any antidiabetic drug" picks them up. They are the dominant
false-positive source for the looser definitions and the reason the generator
includes them as a distinct group rather than as noise.

**The confounded exposure.** Each patient also has a treatment and an outcome
with a known true effect, so the study can ask the question that matters: how
much does the *answer* move when the cohort definition changes? Critically, the
exposure effect is **the same for everyone**, including people who do not have
diabetes. So any difference in the estimate across definitions comes from which
people were selected, not from heterogeneity planted to produce one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class GeneratorConfig:
    n_patients: int = 20_000
    seed: int = 20261229

    prevalence_t2dm: float = 0.115  # roughly US adult prevalence
    prevalence_t1dm: float = 0.006
    prevalence_prediabetes: float = 0.20

    # Coding completeness among true diabetics, by healthcare utilisation.
    coding_completeness_high_utiliser: float = 0.94
    coding_completeness_low_utiliser: float = 0.58

    # Diabetes codes on people without diabetes.
    miscoding_rate_prediabetes: float = 0.11
    miscoding_rate_healthy: float = 0.012

    # Treatment among true diabetics.
    metformin_rate_t2dm: float = 0.78
    insulin_rate_t2dm: float = 0.21

    true_risk_difference: float = -0.030
    baseline_outcome_risk: float = 0.09

    # Whether the treatment effect applies to everyone or only to people who
    # genuinely have type 2 diabetes.
    #
    # This single switch decides whether phenotype choice matters at all, and
    # it is the most important parameter in the study. With a homogeneous
    # effect, including non-cases costs precision but does not bias the
    # estimate. With the effect confined to true cases, every non-case is a
    # null contributor and the estimate is attenuated in proportion to
    # 1 - PPV. The second is the realistic case for a disease-specific drug.
    effect_only_in_true_cases: bool = False


@dataclass
class Cohort:
    patients: pd.DataFrame
    diagnoses: pd.DataFrame
    labs: pd.DataFrame
    drugs: pd.DataFrame
    true_risk_difference: float
    config: GeneratorConfig

    @property
    def n_true_cases(self) -> int:
        return int(self.patients["true_t2dm"].sum())


# ICD-10 codes, real ones.
ICD_T2DM = ["E11.9", "E11.65", "E11.22", "E11.40", "E11.21"]
ICD_T1DM = ["E10.9", "E10.65", "E10.22"]
ICD_PREDIABETES = ["R73.03", "R73.09"]

DRUG_METFORMIN = "metformin"
DRUG_SULFONYLUREA = "glipizide"
DRUG_INSULIN = "insulin glargine"


def generate(config: GeneratorConfig | None = None) -> Cohort:
    config = config or GeneratorConfig()
    rng = np.random.default_rng(config.seed)
    n = config.n_patients

    # --- true disease status, drawn first --------------------------------
    draw = rng.uniform(size=n)
    true_t2dm = (draw < config.prevalence_t2dm).astype(int)
    true_t1dm = (
        (draw >= config.prevalence_t2dm)
        & (draw < config.prevalence_t2dm + config.prevalence_t1dm)
    ).astype(int)
    prediabetes = (
        (draw >= config.prevalence_t2dm + config.prevalence_t1dm)
        & (draw < config.prevalence_t2dm + config.prevalence_t1dm + config.prevalence_prediabetes)
    ).astype(int)

    age = np.clip(rng.normal(55, 15, n) + 8 * true_t2dm, 18, 95).round().astype(int)
    is_male = rng.binomial(1, 0.49, n)

    # Healthcare utilisation drives coding completeness, which is what makes
    # ICD-only definitions miss *particular* people rather than random ones.
    n_visits = rng.poisson(2.0 + 2.5 * true_t2dm + 2.0 * true_t1dm + 0.02 * (age - 50), n)
    n_visits = np.clip(n_visits, 0, 40)
    high_utiliser = (n_visits >= 3).astype(int)

    # --- HbA1c, conditional on true status -------------------------------
    hba1c = np.where(
        true_t2dm == 1,
        rng.normal(7.9, 1.3, n),
        np.where(
            true_t1dm == 1,
            rng.normal(8.4, 1.5, n),
            np.where(prediabetes == 1, rng.normal(6.0, 0.3, n), rng.normal(5.3, 0.35, n)),
        ),
    )
    hba1c = np.clip(hba1c, 4.0, 15.0)

    # Not everyone is tested, and testing is driven by utilisation. This is
    # why lab-based definitions lose the people ICD-only definitions also
    # lose: the missingness is shared, not independent.
    tested = rng.binomial(1, np.clip(0.25 + 0.45 * high_utiliser + 0.25 * true_t2dm, 0, 0.97), n)

    # --- diagnosis codes -------------------------------------------------
    completeness = np.where(
        high_utiliser == 1,
        config.coding_completeness_high_utiliser,
        config.coding_completeness_low_utiliser,
    )
    p_coded = np.where(
        true_t2dm == 1,
        completeness,
        np.where(
            true_t1dm == 1,
            0.08,  # occasionally miscoded as type 2
            np.where(prediabetes == 1, config.miscoding_rate_prediabetes, config.miscoding_rate_healthy),
        ),
    )
    has_t2dm_code = rng.binomial(1, p_coded, n)

    # Among the coded, how many separate days? True cases get repeat codes;
    # miscodes are usually isolated. This single fact is what the "two codes
    # on separate days" rule exploits.
    p_repeat = np.where(true_t2dm == 1, 0.88, 0.22)
    n_t2dm_codes = has_t2dm_code * (1 + rng.binomial(3, p_repeat, n))

    has_t1dm_code = rng.binomial(1, np.where(true_t1dm == 1, 0.95, 0.004), n)
    has_prediabetes_code = rng.binomial(
        1, np.where(prediabetes == 1, 0.42, 0.01), n
    )

    # --- drugs -----------------------------------------------------------
    on_metformin = rng.binomial(
        1,
        np.where(
            true_t2dm == 1,
            config.metformin_rate_t2dm,
            # metformin is also used for PCOS and prediabetes
            np.where(prediabetes == 1, 0.07, 0.004),
        ),
        n,
    )
    on_sulfonylurea = rng.binomial(1, np.where(true_t2dm == 1, 0.26, 0.002), n)
    on_insulin = rng.binomial(
        1,
        np.where(true_t2dm == 1, config.insulin_rate_t2dm, np.where(true_t1dm == 1, 0.97, 0.001)),
        n,
    )

    # --- exposure and outcome --------------------------------------------
    # Treatment is confounded by age and HbA1c. The effect is identical for
    # everyone, so any shift in the estimate across phenotype definitions is
    # selection, not effect heterogeneity.
    logit_treat = -0.6 + 0.025 * (age - 55) + 0.22 * (hba1c - 7.0) + 0.3 * high_utiliser
    treated = rng.binomial(1, 1 / (1 + np.exp(-logit_treat)), n)

    logit_outcome = (
        np.log(config.baseline_outcome_risk / (1 - config.baseline_outcome_risk))
        + 0.030 * (age - 55)
        + 0.20 * (hba1c - 7.0)
        + 0.35 * true_t2dm
        + 0.30 * true_t1dm
    )
    risk_untreated = 1 / (1 + np.exp(-logit_outcome))
    if config.effect_only_in_true_cases:
        individual_effect = np.where(true_t2dm == 1, config.true_risk_difference, 0.0)
    else:
        individual_effect = np.full(n, config.true_risk_difference)
    risk_treated = np.clip(risk_untreated + individual_effect, 0.001, 0.98)
    latent = rng.uniform(size=n)
    outcome = np.where(treated == 1, latent < risk_treated, latent < risk_untreated).astype(int)

    patients = pd.DataFrame(
        {
            "patient_id": np.arange(1, n + 1),
            "age": age,
            "is_male": is_male,
            "n_visits": n_visits,
            "high_utiliser": high_utiliser,
            "true_t2dm": true_t2dm,
            "true_t1dm": true_t1dm,
            "prediabetes": prediabetes,
            "hba1c_tested": tested,
            "hba1c": np.where(tested == 1, hba1c.round(2), np.nan),
            "treated": treated,
            "outcome": outcome,
        }
    )

    diagnoses = _build_diagnoses(
        rng, n, n_t2dm_codes, has_t1dm_code, has_prediabetes_code
    )
    labs = _build_labs(patients)
    drugs = _build_drugs(rng, n, on_metformin, on_sulfonylurea, on_insulin)

    # The estimand is the effect **among people who genuinely have type 2
    # diabetes**, because that is what every phenotype is an attempt to select.
    # Averaging over the whole population instead would make the heterogeneous
    # scenario's "truth" a diluted quantity that no definition is targeting,
    # and every definition would then look biased for the wrong reason.
    cases = true_t2dm == 1
    true_rd = float((risk_treated[cases] - risk_untreated[cases]).mean())
    return Cohort(
        patients=patients,
        diagnoses=diagnoses,
        labs=labs,
        drugs=drugs,
        true_risk_difference=true_rd,
        config=config,
    )


def _build_diagnoses(rng, n, n_t2dm_codes, has_t1dm_code, has_prediabetes_code) -> pd.DataFrame:
    """Long-format diagnosis table, one row per code per day."""
    rows = []
    for i in range(n):
        patient_id = i + 1
        for k in range(int(n_t2dm_codes[i])):
            rows.append(
                (patient_id, ICD_T2DM[rng.integers(len(ICD_T2DM))], int(rng.integers(1, 1095)))
            )
        if has_t1dm_code[i]:
            for k in range(1 + int(rng.integers(0, 3))):
                rows.append(
                    (patient_id, ICD_T1DM[rng.integers(len(ICD_T1DM))], int(rng.integers(1, 1095)))
                )
        if has_prediabetes_code[i]:
            rows.append(
                (
                    patient_id,
                    ICD_PREDIABETES[rng.integers(len(ICD_PREDIABETES))],
                    int(rng.integers(1, 1095)),
                )
            )
    frame = pd.DataFrame(rows, columns=["patient_id", "icd10", "day"])
    # Two codes on the same day are one encounter, not two. Phenotypes that
    # require "two codes on separate days" depend on this distinction, so the
    # generator must not hand them two rows with the same day.
    return frame.drop_duplicates(subset=["patient_id", "icd10", "day"]).reset_index(drop=True)


def _build_labs(patients: pd.DataFrame) -> pd.DataFrame:
    tested = patients[patients["hba1c_tested"] == 1]
    return pd.DataFrame(
        {
            "patient_id": tested["patient_id"].to_numpy(),
            "loinc": "4548-4",
            "value": tested["hba1c"].to_numpy(),
            "unit": "%",
        }
    ).reset_index(drop=True)


def _build_drugs(rng, n, on_metformin, on_sulfonylurea, on_insulin) -> pd.DataFrame:
    rows = []
    for i in range(n):
        patient_id = i + 1
        for flag, name in (
            (on_metformin[i], DRUG_METFORMIN),
            (on_sulfonylurea[i], DRUG_SULFONYLUREA),
            (on_insulin[i], DRUG_INSULIN),
        ):
            if flag:
                rows.append((patient_id, name, int(rng.integers(1, 1095))))
    return pd.DataFrame(rows, columns=["patient_id", "drug_name", "day"])
