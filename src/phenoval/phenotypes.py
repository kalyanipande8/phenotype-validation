"""Four published-style phenotype definitions for type 2 diabetes.

These follow the structure of definitions in wide use rather than reproducing
any single published algorithm verbatim. The lineage of each is named in its
docstring so the design choices are traceable, and the differences between them
are exactly the differences that matter in practice:

- whether one diagnosis code is enough, or two on separate days are required
- whether a laboratory result can establish the case on its own
- whether an antidiabetic prescription counts as evidence
- how type 1 diabetes is excluded, if at all

Every definition takes the same four frames and returns a boolean Series indexed
by ``patient_id``, so they are interchangeable by construction. A definition
that needed a different interface would be comparing something other than the
phenotype.

**None of them may look at ``true_t2dm``.** That column exists only for scoring.
``tests/test_phenotypes.py::test_definitions_do_not_read_the_truth_column``
enforces it by deleting the column before running them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

T2DM_CODE_PREFIX = "E11"
T1DM_CODE_PREFIX = "E10"

ANTIDIABETIC_DRUGS = {"metformin", "glipizide", "insulin glargine"}
NON_INSULIN_ANTIDIABETICS = {"metformin", "glipizide"}

HBA1C_LOINC = "4548-4"
HBA1C_DIAGNOSTIC_THRESHOLD = 6.5  # ADA criterion


@dataclass
class PhenotypeDefinition:
    name: str
    short_name: str
    description: str
    lineage: str
    apply: Callable[..., pd.Series]


def _empty_result(patients: pd.DataFrame) -> pd.Series:
    return pd.Series(False, index=patients["patient_id"].to_numpy(), name="case")


def _t2dm_code_days(diagnoses: pd.DataFrame) -> pd.Series:
    """Distinct days with a type 2 diabetes code, per patient."""
    t2dm = diagnoses[diagnoses["icd10"].str.startswith(T2DM_CODE_PREFIX)]
    return t2dm.groupby("patient_id")["day"].nunique()


def _t1dm_code_days(diagnoses: pd.DataFrame) -> pd.Series:
    t1dm = diagnoses[diagnoses["icd10"].str.startswith(T1DM_CODE_PREFIX)]
    return t1dm.groupby("patient_id")["day"].nunique()


def _max_hba1c(labs: pd.DataFrame) -> pd.Series:
    a1c = labs[labs["loinc"] == HBA1C_LOINC]
    return a1c.groupby("patient_id")["value"].max()


def _drug_users(drugs: pd.DataFrame, names: set[str]) -> pd.Series:
    subset = drugs[drugs["drug_name"].isin(names)]
    return subset.groupby("patient_id")["day"].count()


# ---------------------------------------------------------------------------
# Definition A: one diagnosis code
# ---------------------------------------------------------------------------


def icd_only_single(patients, diagnoses, labs, drugs) -> pd.Series:
    """One type 2 diabetes code, ever.

    Lineage: the simplest administrative-claims definition, still common in
    database studies where only billing codes are available. Included as the
    floor, not as a recommendation.
    """
    result = _empty_result(patients)
    code_days = _t2dm_code_days(diagnoses)
    result.loc[result.index.isin(code_days.index)] = True
    return result


# ---------------------------------------------------------------------------
# Definition B: two codes on separate days
# ---------------------------------------------------------------------------


def icd_two_codes(patients, diagnoses, labs, drugs) -> pd.Series:
    """Two type 2 diabetes codes on separate days.

    Lineage: the "rule of two" used throughout claims-based
    pharmacoepidemiology and in several eMERGE phenotypes. The point is to
    exclude rule-out coding, where a single code records a question rather than
    an answer.
    """
    result = _empty_result(patients)
    code_days = _t2dm_code_days(diagnoses)
    qualifying = code_days[code_days >= 2].index
    result.loc[result.index.isin(qualifying)] = True
    return result


# ---------------------------------------------------------------------------
# Definition C: codes or labs or drugs, with type 1 excluded
# ---------------------------------------------------------------------------


def ehr_composite(patients, diagnoses, labs, drugs) -> pd.Series:
    """Any one of: two codes, a diagnostic HbA1c, or a non-insulin antidiabetic
    — with type 1 diabetes excluded.

    Lineage: eMERGE-style EHR phenotypes, which combine diagnosis codes,
    laboratory results and medications because no single source is complete.

    Two design choices worth naming. **Insulin alone does not qualify**, because
    insulin without a diabetes code is more often type 1 than type 2. And **type
    1 is excluded when its codes outnumber type 2 codes**, rather than on any
    type 1 code at all: a single miscoded E10 on a genuine type 2 patient should
    not remove them, which is how an over-eager exclusion loses real cases.
    """
    result = _empty_result(patients)
    code_days = _t2dm_code_days(diagnoses)
    t1dm_days = _t1dm_code_days(diagnoses)
    a1c = _max_hba1c(labs)
    non_insulin = _drug_users(drugs, NON_INSULIN_ANTIDIABETICS)

    index = result.index
    two_codes = pd.Series(index.isin(code_days[code_days >= 2].index), index=index)
    high_a1c = pd.Series(
        index.isin(a1c[a1c >= HBA1C_DIAGNOSTIC_THRESHOLD].index), index=index
    )
    on_drug = pd.Series(index.isin(non_insulin.index), index=index)

    t2dm_count = pd.Series(index.map(code_days).fillna(0).to_numpy(), index=index)
    t1dm_count = pd.Series(index.map(t1dm_days).fillna(0).to_numpy(), index=index)
    type1_dominant = (t1dm_count > 0) & (t1dm_count >= t2dm_count)

    return (two_codes | high_a1c | on_drug) & ~type1_dominant


# ---------------------------------------------------------------------------
# Definition D: codes AND corroboration
# ---------------------------------------------------------------------------


def strict_code_plus_corroboration(patients, diagnoses, labs, drugs) -> pd.Series:
    """At least one code **and** corroborating evidence (diagnostic HbA1c or an
    antidiabetic drug), with type 1 excluded.

    Lineage: the high-specificity end of the literature, used where false
    positives are costly — safety surveillance, or defining an outcome rather
    than a cohort. Requiring two kinds of evidence is the usual way to buy PPV,
    and the usual way to lose sensitivity.
    """
    result = _empty_result(patients)
    code_days = _t2dm_code_days(diagnoses)
    t1dm_days = _t1dm_code_days(diagnoses)
    a1c = _max_hba1c(labs)
    any_drug = _drug_users(drugs, ANTIDIABETIC_DRUGS)

    index = result.index
    has_code = pd.Series(index.isin(code_days.index), index=index)
    high_a1c = pd.Series(
        index.isin(a1c[a1c >= HBA1C_DIAGNOSTIC_THRESHOLD].index), index=index
    )
    on_drug = pd.Series(index.isin(any_drug.index), index=index)

    t2dm_count = pd.Series(index.map(code_days).fillna(0).to_numpy(), index=index)
    t1dm_count = pd.Series(index.map(t1dm_days).fillna(0).to_numpy(), index=index)
    type1_dominant = (t1dm_count > 0) & (t1dm_count >= t2dm_count)

    return has_code & (high_a1c | on_drug) & ~type1_dominant


DEFINITIONS: list[PhenotypeDefinition] = [
    PhenotypeDefinition(
        name="A. One diagnosis code",
        short_name="icd_1",
        description="≥1 E11.* code, ever",
        lineage="simplest claims-based definition; the floor",
        apply=icd_only_single,
    ),
    PhenotypeDefinition(
        name="B. Two codes on separate days",
        short_name="icd_2",
        description="≥2 E11.* codes on distinct days",
        lineage="the 'rule of two' from claims pharmacoepidemiology",
        apply=icd_two_codes,
    ),
    PhenotypeDefinition(
        name="C. EHR composite",
        short_name="composite",
        description="≥2 codes OR HbA1c ≥6.5 OR non-insulin antidiabetic; type 1 excluded",
        lineage="eMERGE-style multi-source EHR phenotype",
        apply=ehr_composite,
    ),
    PhenotypeDefinition(
        name="D. Code plus corroboration",
        short_name="strict",
        description="≥1 code AND (HbA1c ≥6.5 OR antidiabetic); type 1 excluded",
        lineage="high-specificity end of the literature",
        apply=strict_code_plus_corroboration,
    ),
]


def apply_all(cohort) -> pd.DataFrame:
    """Run every definition. Returns a frame of booleans, one column each."""
    results = {}
    for definition in DEFINITIONS:
        results[definition.short_name] = definition.apply(
            cohort.patients, cohort.diagnoses, cohort.labs, cohort.drugs
        )
    frame = pd.DataFrame(results)
    frame.index.name = "patient_id"
    return frame
