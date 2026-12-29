# Phenotype validation: how much does the answer change by definition?

Four published-style code definitions for type 2 diabetes, run against a
synthetic EHR where **true disease status is known for every patient**. The
study measures the usual classification metrics, then asks the question those
metrics do not answer: if you pick a different definition, does your study get a
different answer?

```bash
pip install -r requirements.txt
python scripts/run_validation.py            # whole study, writes results/
python scripts/run_validation.py --patients 50000 --reps 100
pytest -q
```

## The definitions

| | Definition | Lineage |
|---|---|---|
| **A** | ≥1 E11.\* code, ever | simplest claims-based definition |
| **B** | ≥2 E11.\* codes on separate days | the "rule of two" |
| **C** | ≥2 codes **or** HbA1c ≥6.5 **or** non-insulin antidiabetic; type 1 excluded | eMERGE-style multi-source |
| **D** | ≥1 code **and** (HbA1c ≥6.5 **or** antidiabetic); type 1 excluded | high-specificity end |

## Results

20,000 patients, 2,281 with true type 2 diabetes (11.4%).

### Classification performance

| Definition | Selected | Sensitivity | Specificity | PPV | F1 |
|---|---:|---:|---:|---:|---:|
| A. One code | 2,643 | 0.894 | 0.966 | 0.771 | 0.828 |
| B. Two codes | 2,344 | 0.892 | 0.983 | 0.868 | 0.880 |
| C. Composite | 2,995 | **0.992** | 0.959 | 0.756 | 0.858 |
| D. Code + corroboration | 2,037 | 0.874 | **0.998** | **0.978** | **0.923** |

The expected tradeoff, and it is sharp. C finds 99.2% of cases and is wrong
about a quarter of the people it selects. D is right about 97.8% of the people
it selects and misses one case in eight. Requiring a second code (A→B) buys
10 points of PPV for 0.2 points of sensitivity, which is close to free and is
why the rule of two is the default it is.

### The definitions do not agree on who is a case

| Pair | Both | Only first | Only second | Jaccard | Kappa |
|---|---:|---:|---:|---:|---:|
| A vs B | 2,344 | 299 | 0 | 0.887 | 0.932 |
| A vs C | 2,361 | 282 | 634 | 0.721 | 0.811 |
| A vs D | 2,037 | 606 | 0 | 0.771 | 0.854 |
| B vs C | 2,339 | 5 | 656 | 0.780 | 0.858 |
| B vs D | 2,015 | 329 | 22 | 0.852 | 0.910 |
| **C vs D** | 2,037 | **958** | 0 | **0.680** | 0.783 |

**C and D — the best definition by sensitivity and the best by PPV — agree on
only 68% of their combined cohort.** C selects 958 people D rejects. Two
competent teams could run the same protocol on the same database and share two
thirds of their study population.

Kappa runs 0.08–0.13 higher than Jaccard throughout, because kappa gets credit
for agreeing that the 17,000 non-diabetics are non-diabetics. For a
low-prevalence phenotype Jaccard is the more honest statistic and kappa is the
one more often quoted.

### Who gets missed is not random

| Definition | Missed | Missed: % low-utiliser | Found: % low-utiliser | Missed: mean visits | Found: mean visits |
|---|---:|---:|---:|---:|---:|
| A. One code | 243 | **56.0%** | 9.9% | 3.21 | 4.92 |
| B. Two codes | 247 | **55.9%** | 9.8% | 3.23 | 4.92 |
| C. Composite | 18 | **77.8%** | 14.3% | 2.56 | 4.76 |
| D. Code + corroboration | 288 | **51.7%** | 9.4% | 3.42 | 4.93 |

Over half of the cases every definition misses are low-utilisation patients,
against about one in ten of the cases it finds — a five- to six-fold
enrichment. Code-based phenotypes do not miss people at random; they miss
people who do not come to the clinic. Any cohort built this way
under-represents them, and so does any effect estimated in it.

False positives have a structure too. They are overwhelmingly prediabetes
(74–89% across definitions). D's 44 false positives are 11.4% type 1 diabetics
— as its errors get rarer, the ones that survive are concentrated in the group
that genuinely looks like type 2 on every available signal.

### Does the choice change the answer?

This is the part the classification table cannot tell you. The same exposure and
the same outcome, estimated with stabilised IPTW inside each definition's
cohort, **averaged over 50 independent cohorts** so that systematic attenuation
is separable from noise. True effect: −0.0300.

| | Homogeneous effect | | Effect only in true cases | |
|---|---:|---:|---:|---:|
| Cohort | Estimate | Attenuation | Estimate | Attenuation |
| TRUE cases (unobtainable) | −0.0303 | −1.1% | −0.0303 | −1.1% |
| A. One code (PPV 0.771) | −0.0286 | 4.6% | **−0.0224** | **25.4%** |
| B. Two codes (PPV 0.868) | −0.0292 | 2.6% | −0.0260 | 13.5% |
| C. Composite (PPV 0.756) | −0.0303 | −0.9% | −0.0236 | 21.4% |
| D. Code + corroboration (PPV 0.978) | −0.0295 | 1.6% | −0.0289 | **3.5%** |

Monte Carlo standard error 0.0016–0.0020 throughout.

**It depends entirely on whether the effect is confined to true cases, and that
is the finding.**

When the drug helps everyone equally, every definition is effectively unbiased —
attenuation between −0.9% and 4.6%, all within about two Monte Carlo standard
errors of zero. Non-differential misclassification of a *cohort-defining*
variable costs precision, not validity. A study team could pick any of the four
and get the same answer.

When the drug only works in people who actually have the disease — the realistic
case for a disease-specific treatment — every false positive contributes a null
and dilutes the estimate. Attenuation then tracks PPV closely: the two
lowest-PPV definitions lose 21% and 25% of the effect, the rule-of-two loses
13%, and the high-PPV definition loses 3.5%. The simple prediction that
attenuation ≈ 1 − PPV gets three of the four within 3 percentage points
(A: 23% predicted vs 25% observed; B: 13% vs 13%; D: 2% vs 4%; C is the
exception at 24% vs 21%).

**So the honest advice is conditional, and the conditional is the useful part.**
If you are estimating an effect you believe is confined to the disease, buy PPV
— it converts almost one-for-one into effect attenuation. If the effect plausibly
applies to the wider population your definition leaks into, sensitivity costs
you nothing in bias and buys you precision. Choosing a phenotype without
deciding which of those you are in is choosing at random.

## What's real vs synthetic

**Real.** The four phenotype definitions, implemented against long-format
diagnosis, lab and prescription tables with real ICD-10 and LOINC codes. The
classification metrics, Jaccard, Cohen's kappa, the IPTW estimation, and the
replication machinery. Every number above was produced by
`scripts/run_validation.py`.

**Synthetic.** The patients. A real validation study buys true disease status
with manual chart review on a few hundred patients; this one draws it first and
generates every observable record conditional on it, which is what makes
sensitivity and PPV measurable at n = 20,000 rather than estimable at n = 300.

The generator models the three mechanisms that make code-based phenotypes
disagree, because without them every definition would score the same:

1. **Coding is incomplete, and incompleteness depends on utilisation** — 94% of
   high-utilisation cases are coded against 58% of low-utilisation cases. This
   is what produces the systematic miss pattern above.
2. **Codes land on people without the disease** — 11% of prediabetics and 1.2%
   of healthy patients carry a diabetes code, usually once. True cases get
   repeat codes 88% of the time, which is the signal the rule of two exploits.
3. **Type 1 diabetics look like type 2** on codes, labs and insulin, and are the
   dominant false-positive source once the other two are controlled.

**Nothing here is a published algorithm reproduced verbatim.** The definitions
follow the structure of widely used ones and their lineage is named in
`phenotypes.py`, but the specific thresholds are this study's. The numbers
characterise these four definitions on this generator and are not estimates of
how any published phenotype performs on real data.

## A caveat that looks like a finding

At 20,000 patients each definition selects about 2,500 people and the estimates
sit within a few percent of the truth. At 8,000 patients they select about 900,
and **every cohort — including the unobtainable true one — overestimates the
effect by around 40%.** That is small-sample behaviour of the IPTW estimator,
not a property of any definition, and it moves all of them together.

It is pinned as a test
(`test_iptw_overestimates_in_small_cohorts_regardless_of_phenotype`) because the
first version of this suite ran at 8,000 and the failure looked like a
phenotype result. The way to tell the difference is to check the true cohort: it
has no misclassification, so any bias there belongs to the estimator.

Relatedly, **one run cannot rank these definitions.** The within-study standard
error is about 0.016 and the spread across definitions is about 0.009. Every
ordering in a single run is noise. The tables above use 50 replicates, which
brings the Monte Carlo error to about 0.002.

## Known limitations

- **One generator, one condition.** Type 2 diabetes is unusually well served by
  labs and drugs. A condition defined mainly by codes — most psychiatric
  diagnoses, many autoimmune conditions — would show a different ranking, and
  definition C's advantage would largely disappear.
- **Missingness is simplified.** HbA1c testing depends on utilisation and true
  status, but not on prior results, prior codes, or calendar time.
- **No temporal structure.** Codes have a day but definitions ignore order, so
  nothing here speaks to incident-vs-prevalent case definitions or to
  look-back-window length, both of which matter as much as the criteria.
- **Confounding adjustment is a plain logistic propensity model** on five
  covariates, correctly specified by construction.
- The effect is a risk difference, which is collapsible. On the odds-ratio scale
  the homogeneous scenario would not have come out unbiased, and the difference
  would be non-collapsibility rather than selection.

## Layout

```
src/phenoval/
  simulate.py      synthetic EHR; truth drawn first, records conditional on it
  phenotypes.py    the four definitions, with lineage
  validation.py    metrics, overlap, effect sensitivity, replication
scripts/run_validation.py
results/           every table above, regenerated on each run
tests/             24 tests
```

MIT licensed.
