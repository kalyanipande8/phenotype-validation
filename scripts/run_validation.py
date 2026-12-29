"""Run the phenotype validation study and write every table to results/.

    python scripts/run_validation.py
    python scripts/run_validation.py --patients 50000 --seed 11
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from phenoval import phenotypes, validation  # noqa: E402
from phenoval.simulate import GeneratorConfig, generate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--reps", type=int, default=40, help="replicate cohorts for the averaged table")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.width", 200)

    cohort = generate(GeneratorConfig(n_patients=args.patients, seed=args.seed))
    frame = phenotypes.apply_all(cohort)

    print(
        f"{args.patients:,} patients, {cohort.n_true_cases:,} with true type 2 diabetes "
        f"({100 * cohort.n_true_cases / args.patients:.1f}%)"
    )
    print(f"True risk difference of the exposure: {cohort.true_risk_difference:+.4f}\n")

    metrics = validation.score_all(cohort, frame)
    print("Classification performance against the known truth")
    print(
        metrics[
            ["definition", "n_selected", "tp", "fp", "fn", "sensitivity", "specificity", "ppv", "f1"]
        ]
        .round(4)
        .to_string(index=False)
    )

    agreement = validation.pairwise_agreement(frame)
    matrix = validation.overlap_matrix(frame)
    print("\nPairwise cohort agreement")
    print(
        agreement[["definition_a", "definition_b", "both", "only_a", "only_b", "jaccard", "cohens_kappa"]]
        .round(4)
        .to_string(index=False)
    )

    missed = validation.who_gets_missed(cohort, frame)
    print("\nWho each definition misses")
    print(missed.to_string(index=False))

    fp_sources = validation.false_positive_sources(cohort, frame)
    print("\nWhere the false positives come from")
    print(fp_sources.to_string(index=False))

    # Two scenarios. The difference between them is the study's main result.
    effects = validation.effect_sensitivity(cohort, frame)
    spread = validation.estimate_spread(effects)
    print("\n--- Scenario 1: the drug works equally in everyone ---")
    print(
        effects[["cohort", "n", "risk_difference", "ci_low", "ci_high", "bias", "covers_truth"]]
        .round(4)
        .to_string(index=False)
    )
    print(
        f"Spread: {spread['spread']:.4f} "
        f"({spread['spread_as_pct_of_true_effect']}% of the true effect "
        f"{cohort.true_risk_difference:+.4f}); "
        f"{spread['n_definitions_covering_truth']}/{spread['n_definitions']} CIs contain the truth"
    )

    hetero_cohort = generate(
        GeneratorConfig(
            n_patients=args.patients, seed=args.seed, effect_only_in_true_cases=True
        )
    )
    hetero_frame = phenotypes.apply_all(hetero_cohort)
    hetero_effects = validation.effect_sensitivity(hetero_cohort, hetero_frame)
    hetero_spread = validation.estimate_spread(hetero_effects)
    print("\n--- Scenario 2: the drug works only in true type 2 diabetes ---")
    print(
        hetero_effects[
            ["cohort", "n", "risk_difference", "ci_low", "ci_high", "bias", "covers_truth"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        f"Spread: {hetero_spread['spread']:.4f} "
        f"({hetero_spread['spread_as_pct_of_true_effect']}% of the true effect "
        f"{hetero_cohort.true_risk_difference:+.4f}); "
        f"{hetero_spread['n_definitions_covering_truth']}/{hetero_spread['n_definitions']} "
        "CIs contain the truth"
    )

    attenuation = validation.attenuation_vs_ppv(metrics, hetero_effects, hetero_cohort)
    print("\nAttenuation against PPV (scenario 2, single run)")
    print(attenuation.round(4).to_string(index=False))

    # A single run cannot separate systematic attenuation from noise: the
    # across-definition spread is smaller than the within-study standard error.
    base = GeneratorConfig(n_patients=args.patients, seed=args.seed)
    replicated = pd.concat(
        [
            validation.replicate_effect_sensitivity(args.reps, base, False),
            validation.replicate_effect_sensitivity(args.reps, base, True),
        ],
        ignore_index=True,
    )
    print(f"\nAveraged over {args.reps} independent cohorts")
    print(
        replicated[
            [
                "scenario",
                "short_name",
                "mean_risk_difference",
                "mc_se",
                "within_study_sd",
                "bias",
                "attenuation_pct",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    for name, table in [
        ("classification_metrics", metrics),
        ("pairwise_agreement", agreement),
        ("overlap_matrix", matrix.reset_index(names="definition")),
        ("who_gets_missed", missed),
        ("false_positive_sources", fp_sources),
        ("effect_sensitivity_homogeneous", effects),
        ("effect_sensitivity_heterogeneous", hetero_effects),
        ("attenuation_vs_ppv", attenuation),
        ("replicated_effect_sensitivity", replicated),
    ]:
        table.to_csv(args.results / f"{name}.csv", index=False)

    (args.results / "summary.json").write_text(
        json.dumps(
            {
                "n_patients": args.patients,
                "seed": args.seed,
                "n_true_cases": cohort.n_true_cases,
                "true_risk_difference": cohort.true_risk_difference,
                "homogeneous": spread,
                "heterogeneous": hetero_spread,
            },
            indent=2,
        )
    )
    print(f"\nWrote {len(list(args.results.glob('*')))} files to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
