"""Step 2 of the validation plan: what does each missing input cost?

Runs the served model on the MSK-MET test split, the same 4,913 patients behind
the headline C-index, once with every input present and then with inputs taken
away. Each change is made to the patient before the row is built, through the
feature builder the service uses, so a scenario behaves the way a portal study
lacking that input would.

Three things are measured per scenario:

- the pan-cancer C-index, and the mean C-index within cancer types, which is the
  more honest of the two (see report.md);
- how far each patient's percentile moves, because the percentile is what the
  tab shows, and a model can keep its C-index while individual patients jump;
- how many patients land in a different risk third.

Two scenarios come in pairs, comparing today's behaviour with the fix the design
page proposes: copy-number data that is absent, read as "none found" versus
marked missing; and a smaller panel, known (untested genes are missing) versus
unknown (untested genes read as normal).

TMB, MSI score, fraction of genome altered and sex were missing for at most
0.02% of training patients, so every "missing" result for them measures a path
the model never learned from data. Step 4 of the plan addresses that.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import features as feat
import metrics
from features import PatientFeatures
from inference import RiskModel
from train import split_rows

SMALL_PANEL = "IMPACT341"


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    change: Callable[[PatientFeatures], PatientFeatures]


def unchanged(patient: PatientFeatures) -> PatientFeatures:
    return patient


def hide(*fields: str) -> Callable[[PatientFeatures], PatientFeatures]:
    def change(patient: PatientFeatures) -> PatientFeatures:
        return dataclasses.replace(patient, **{name: None for name in fields})

    return change


def drop_cna(patient: PatientFeatures) -> PatientFeatures:
    """What the tab sends today for a study with no CNA profile: empty lists."""
    return dataclasses.replace(patient, amplified_genes=frozenset(), deleted_genes=frozenset())


def cna_missing(patient: PatientFeatures) -> PatientFeatures:
    """The proposed fix: no copy-number profile, so every call is missing."""
    return dataclasses.replace(drop_cna(patient), cna_available=False)


def restrict_to_panel(
    patient: PatientFeatures, genes: frozenset[str], panel: str | None
) -> PatientFeatures:
    """The patient as a smaller panel would have reported them.

    With `panel` named, genes off it become missing. With `panel=None` they are
    read as tested and normal, which is what happens today when a study's panel
    is unknown to the model.
    """
    return dataclasses.replace(
        patient,
        panel=panel,
        mutated_genes=patient.mutated_genes & genes,
        amplified_genes=patient.amplified_genes & genes,
        deleted_genes=patient.deleted_genes & genes,
    )


def scenarios(small_panel_genes: frozenset[str]) -> list[Scenario]:
    return [
        Scenario("complete", "All inputs present", unchanged),
        Scenario("no_age", "Age missing", hide("age")),
        Scenario("no_sex", "Sex missing", hide("sex")),
        Scenario("no_sample_type", "Sample type missing", hide("sample_type")),
        Scenario("no_cancer_type", "Cancer type missing (scored as OTHER)", hide("oncotree_code")),
        Scenario("no_tmb", "TMB missing", hide("tmb")),
        Scenario("no_msi", "MSI score missing", hide("msi_score")),
        Scenario("no_fga", "Fraction of genome altered missing", hide("fga")),
        Scenario("no_msi_fga", "MSI score and FGA missing", hide("msi_score", "fga")),
        Scenario("no_tmb_msi_fga", "TMB, MSI score and FGA missing", hide("tmb", "msi_score", "fga")),
        Scenario("cna_as_none", "No copy-number data, read as none found (today)", drop_cna),
        Scenario("cna_as_missing", "No copy-number data, marked missing (proposed)", cna_missing),
        Scenario(
            "panel_known",
            f"Genes cut to {SMALL_PANEL}, panel known",
            lambda p: restrict_to_panel(p, small_panel_genes, SMALL_PANEL),
        ),
        Scenario(
            "panel_unknown",
            f"Genes cut to {SMALL_PANEL}, panel unknown (today)",
            lambda p: restrict_to_panel(p, small_panel_genes, None),
        ),
    ]


def run_scenario(
    model: RiskModel, scenario: Scenario, rows: list[PatientFeatures]
) -> tuple[np.ndarray, list[tuple[int, str, str, int]]]:
    changed = [scenario.change(row) for row in rows]
    scores = model.score_frame(feat.build_matrix(changed, model.schema))
    positions = [
        model.position(float(score), row.oncotree_code) for score, row in zip(scores, changed)
    ]
    return scores, positions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", default=Path("data/msk_met_2021"), type=Path)
    parser.add_argument("--artifacts", default=Path("artifacts"), type=Path)
    parser.add_argument("--out", default=Path("artifacts/stress_test.json"), type=Path)
    parser.add_argument("--seed", default=20261111, type=int)
    parser.add_argument("--test-size", default=0.2, type=float)
    args = parser.parse_args()

    started = time.time()
    model = RiskModel(args.artifacts)
    _, _, test_rows, labels = split_rows(args.study_dir, args.seed, args.test_size)
    # Scored as served: the portal never sends a sequencing period.
    test_rows = [feat.as_served(row) for row in test_rows]
    labels = labels.loc[[row.patient_id for row in test_rows]]
    months, event = labels["os_months"].to_numpy(), labels["event"].to_numpy()
    print(f"test split: {len(test_rows):,} patients, {int(event.sum()):,} deaths")

    small_panel_genes = frozenset(model.schema.panels[SMALL_PANEL])
    results, baseline_positions = [], None
    for scenario in scenarios(small_panel_genes):
        scores, positions = run_scenario(model, scenario, test_rows)
        per_type = metrics.c_index_per_cancer_type(labels, scores)
        percentiles = np.array([p[0] for p in positions])
        thirds = np.array([p[1] for p in positions])
        if baseline_positions is None:
            baseline_positions = (percentiles, thirds)
        shift = np.abs(percentiles - baseline_positions[0])

        result = {
            "scenario": scenario.key,
            "label": scenario.label,
            "c_index": round(metrics.c_index(months, event, scores), 4),
            "within_type_c_index_mean": round(float(per_type["c_index"].mean()), 4),
            "cancer_types": int(len(per_type)),
            "percentile_shift_median": float(np.median(shift)),
            "percentile_shift_p90": float(np.percentile(shift, 90)),
            # Positive means the missing input makes patients look riskier.
            "percentile_shift_mean_signed": round(
                float(np.mean(percentiles - baseline_positions[0])), 1
            ),
            "changed_risk_third_pct": round(float((thirds != baseline_positions[1]).mean()) * 100, 1),
        }
        results.append(result)
        print(f"  {scenario.key:16s} C-index {result['c_index']:.4f}")

    complete = results[0]
    for result in results:
        result["c_index_change"] = round(result["c_index"] - complete["c_index"], 4)
        result["within_type_change"] = round(
            result["within_type_c_index_mean"] - complete["within_type_c_index_mean"], 4
        )

    card_c = model.card.get("c_index_test")
    payload = {
        "model_version": model.card.get("model_version"),
        "test_patients": len(test_rows),
        "test_deaths": int(event.sum()),
        "served_model_reproduces_test_c_index": (
            card_c is not None and abs(complete["c_index"] - card_c) < 5e-4
        ),
        "model_card_c_index_test": card_c,
        "scenarios": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))

    table = pd.DataFrame(results)[
        [
            "label",
            "c_index",
            "c_index_change",
            "within_type_c_index_mean",
            "within_type_change",
            "percentile_shift_median",
            "percentile_shift_p90",
            "percentile_shift_mean_signed",
            "changed_risk_third_pct",
        ]
    ]
    print("\n" + table.to_string(index=False))
    if not payload["served_model_reproduces_test_c_index"]:
        print(
            f"\nWARNING: complete-data C-index {complete['c_index']:.4f} differs from the "
            f"model card's {card_c}; the served model is not the one that was evaluated.",
            file=sys.stderr,
        )
    print(f"\nwrote {args.out} in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
