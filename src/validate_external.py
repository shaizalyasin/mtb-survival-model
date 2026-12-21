"""Step 1 of the validation plan: score MSK-CHORD patients the model has never seen.

msk_chord_2024 is the study our demo portal hosts. It comes from the same
hospital as the training cohort and shares about half its patients with it, so
every patient who is also in MSK-MET is removed first, whether they were in our
training split or our test split. What is left is new to this project.

This is the best available case, not the general one: same hospital, same panel
family, partly a later period. It is still the first number from outside
MSK-MET. The comparison is well posed because the study's survival clock starts
where ours does: its data dictionary defines OS as running "from date of first
sequenced sample". Follow-up is cut at the longest follow-up in MSK-MET, so every
number covers the period the model was trained on.

Patients are scored through the serving path, not the training one. Each sample
is reshaped into the payload the Prognosis tab sends (every clinical attribute
as an id/value pair, no identifiers) and passed to `features.from_api_payloads`.
Attribute aliases such as GENDER and CURRENT_AGE_DEID, and their caveats, apply
exactly as in the portal. The one input the portal derives at import rather than
reading from a file, FRACTION_GENOME_ALTERED, is recomputed from the segment
file; the script checks that calculation against MSK-MET's own FGA column.
Coverage is sent as the tab sends it: the sample's panel, and copy-number data
as missing for a sample the study has no copy-number profile for.

Gene symbols are resolved through the portal's gene table first (see genes.py),
because the portal serves KMT2D where the study file says MLL2.
`--file-gene-names` skips that step, to measure what the difference costs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import features as feat
import genes
import metrics
from inference import PAN_CANCER, RiskModel
from load import parse_os_status, read_cbio_tsv
from train import split_rows

EXTERNAL_STUDY = "msk_chord_2024"

# cBioPortal counts a segment as altered when |log2 ratio| reaches this value.
FGA_THRESHOLD = 0.2

TERTILE_HORIZONS = (12.0, 24.0)
MIN_PATIENTS_PER_TYPE = metrics.MIN_PATIENTS_PER_CANCER_TYPE

ID_COLUMNS = ("SAMPLE_ID", "PATIENT_ID")


# --------------------------------------------------------------------------
# Inputs, shaped as the Prognosis tab sends them
# --------------------------------------------------------------------------


def fraction_genome_altered(seg: pd.DataFrame, threshold: float = FGA_THRESHOLD) -> pd.Series:
    """Share of the segmented genome with |log2 ratio| >= threshold, per sample.

    The portal computes FRACTION_GENOME_ALTERED from the segment file at import,
    so a study whose clinical file has no FGA column still serves one.
    """
    length = (seg["loc.end"] - seg["loc.start"]).clip(lower=0)
    altered = length.where(seg["seg.mean"].abs() >= threshold, 0)
    total = length.groupby(seg["ID"]).sum()
    return (altered.groupby(seg["ID"]).sum() / total).where(total > 0)


def first_sequenced_samples(
    samples: pd.DataFrame, timeline: pd.DataFrame | None
) -> pd.DataFrame:
    """One sample per patient: the first one sequenced.

    The survival clock starts at the first sequenced sample, so that sample
    describes the patient at time zero. The specimen timeline gives each
    sample's sequencing day; where it is missing, the sample id decides, since
    it runs in collection order within a patient (T01 before T02).
    """
    order = samples[list(ID_COLUMNS)].copy()
    order["_day"] = np.inf
    if timeline is not None and {"EVENT_TYPE", "START_DATE", "SAMPLE_ID"} <= set(timeline.columns):
        sequenced = timeline[timeline["EVENT_TYPE"].astype(str).str.lower() == "sequencing"]
        day = pd.to_numeric(sequenced["START_DATE"], errors="coerce").groupby(
            sequenced["SAMPLE_ID"]
        ).min()
        order["_day"] = order["SAMPLE_ID"].map(day).fillna(np.inf)
    first = order.sort_values(["PATIENT_ID", "_day", "SAMPLE_ID"]).drop_duplicates("PATIENT_ID")
    keep = set(first["SAMPLE_ID"])
    return samples[samples["SAMPLE_ID"].isin(keep)].reset_index(drop=True)


def _present(value) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    return str(value).strip() not in ("", "NA")


def clinical_payload(
    sample_record: dict, patient_record: dict, fga: float | None
) -> list[dict]:
    """Every clinical attribute as {clinicalAttributeId, value}, as the tab sends it.

    The tab forwards all attributes and lets the service pick what it knows, so
    outcome columns such as OS_MONTHS are in this payload exactly as they are in
    the portal. The model must ignore them; the C-index would give it away if
    it did not.
    """
    items = [
        {"clinicalAttributeId": str(key), "value": str(value).strip()}
        for record in (sample_record, patient_record)
        for key, value in record.items()
        if key not in ID_COLUMNS and _present(value)
    ]
    if fga is not None and not np.isnan(fga):
        items.append({"clinicalAttributeId": "FRACTION_GENOME_ALTERED", "value": f"{fga:.6f}"})
    return items


def mutation_payloads(mutations: pd.DataFrame) -> dict[str, list[dict]]:
    columns = ["Tumor_Sample_Barcode", "Hugo_Symbol", "Variant_Classification"]
    subset = mutations[columns].dropna(subset=columns[:2])
    payloads: dict[str, list[dict]] = {}
    for sample, group in subset.groupby("Tumor_Sample_Barcode"):
        payloads[str(sample)] = [
            {
                "hugoGeneSymbol": str(gene),
                "mutationType": None if pd.isna(kind) else str(kind),
            }
            for gene, kind in zip(group["Hugo_Symbol"], group["Variant_Classification"])
        ]
    return payloads


def cna_payloads(cna: pd.DataFrame) -> tuple[dict[str, list[dict]], set[str]]:
    """Confident calls only, plus the set of samples that had a CNA profile."""
    amplified, deleted = feat._cna_by_sample(cna)
    payloads = {
        sample: [{"hugoGeneSymbol": g, "alteration": 2} for g in sorted(amplified[sample])]
        + [{"hugoGeneSymbol": g, "alteration": -2} for g in sorted(deleted[sample])]
        for sample in amplified
    }
    return payloads, set(amplified)


def coverage_payload(panel_id, cna_profiled: bool) -> dict | None:
    """What the tab sends from the portal's gene-panel data, for one sample.

    The portal lists the panel's genes; for the MSK panels the schema stores the
    same lists, so naming the panel is equivalent. With no panel recorded the
    coverage is left unstated rather than read as whole exome.
    """
    if not isinstance(panel_id, str) or not panel_id:
        return None
    return {
        "mutations": {"profiled": True, "genePanelId": panel_id},
        "discrete_cna": (
            {"profiled": True, "genePanelId": panel_id} if cna_profiled else {"profiled": False}
        ),
    }


# --------------------------------------------------------------------------
# Cohort
# --------------------------------------------------------------------------


def survival_labels(patients: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """OS labels for patients with a positive follow-up time, and what was dropped."""
    frame = patients.set_index("PATIENT_ID")
    status = frame["OS_STATUS"].where(frame["OS_STATUS"].map(_present))
    months = pd.to_numeric(frame["OS_MONTHS"], errors="coerce")
    usable = status.notna() & months.notna() & (months > 0)
    return pd.DataFrame(
        {
            "os_months": months[usable],
            "event": parse_os_status(status[usable]).astype(bool),
        }
    ), {
        "os_missing": int((status.isna() | months.isna()).sum()),
        "os_not_positive": int((months.notna() & (months <= 0)).sum()),
    }


def truncate(labels: pd.DataFrame, horizon: float) -> pd.DataFrame:
    """Administrative censoring at `horizon` months."""
    beyond = labels["os_months"] > horizon
    return labels.assign(
        os_months=labels["os_months"].clip(upper=horizon),
        event=labels["event"] & ~beyond,
    )


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def input_coverage(rows: list[feat.PatientFeatures], schema, cna_profiled: list[bool]) -> dict:
    n = len(rows)

    def share(flags) -> float:
        return round(float(np.mean(list(flags))) * 100, 1) if n else 0.0

    return {
        "n": n,
        "missing_pct": {
            "age": share(r.age is None for r in rows),
            "sex": share(r.sex is None for r in rows),
            "sample_type": share(r.sample_type is None for r in rows),
            "tmb": share(r.tmb is None for r in rows),
            "msi_score": share(r.msi_score is None for r in rows),
            "fga": share(r.fga is None for r in rows),
        },
        "panel_known_pct": share(r.panel is not None for r in rows),
        "panels": dict(Counter(r.panel or "unknown" for r in rows).most_common()),
        "cancer_type_other_pct": share(
            r.oncotree_code not in schema.oncotree_codes for r in rows
        ),
        "cna_profiled_pct": share(cna_profiled),
        "caveats": dict(Counter(c for r in rows for c in r.caveats).most_common()),
    }


def tertile_check(
    model: RiskModel, labels: pd.DataFrame, scores: np.ndarray, codes: list[str | None]
) -> list[dict]:
    """Does each risk third fare in MSK-CHORD the way the tab says it will?

    The tab places a patient in a third of their own cancer type and shows that
    third's observed survival in MSK-MET. This puts the same patients' observed
    survival next to it.
    """
    frame = labels.assign(score=scores, code=codes)
    reference = model.reference
    out = []
    for code, group in frame.groupby("code"):
        if len(group) < MIN_PATIENTS_PER_TYPE:
            continue
        _, reference_code, lower, upper = model._sorted_reference(code)
        if reference_code == PAN_CANCER:
            continue
        ref = reference[reference["oncotree_code"] == code]

        def third(values: np.ndarray) -> np.ndarray:
            return np.where(values < lower, "low", np.where(values >= upper, "high", "intermediate"))

        ours, theirs = third(group["score"].to_numpy()), third(ref["risk_score"].to_numpy())
        for name in ("low", "intermediate", "high"):
            mine, ref_part = group[ours == name], ref[theirs == name]
            row = {
                "oncotree_code": code,
                "tertile": name,
                "n": int(len(mine)),
                "share_pct": round(len(mine) / len(group) * 100, 1),
            }
            for horizon in TERTILE_HORIZONS:
                observed = metrics.km_survival_at(
                    mine["os_months"].to_numpy(), mine["event"].to_numpy(), horizon
                )
                expected = metrics.km_survival_at(
                    ref_part["os_months"].to_numpy(), ref_part["event"].to_numpy(), horizon
                )
                key = f"{int(horizon)}m"
                row[f"observed_survival_{key}"] = None if observed is None else round(observed, 3)
                row[f"reference_survival_{key}"] = None if expected is None else round(expected, 3)
            out.append(row)
    return out


def evaluate(
    labels: pd.DataFrame,
    scores: np.ndarray,
    codes: list[str | None],
    baseline: pd.DataFrame,
    resamples: int,
) -> dict:
    months = labels["os_months"].to_numpy()
    event = labels["event"].to_numpy()
    typed = labels.assign(oncotree_code=codes)

    result = {
        "n": int(len(labels)),
        "events": int(event.sum()),
        "c_index": round(metrics.c_index(months, event, scores), 4),
    }
    if resamples:
        result["c_index_95ci"] = list(metrics.c_index_interval(months, event, scores, resamples))
    # Censoring weights come from this cohort's own follow-up, not MSK-MET's:
    # it is this cohort's censoring that the weights have to undo.
    try:
        result["time_dependent_auc"] = metrics.time_dependent_auc(typed, typed, scores)
    except Exception as error:
        result["time_dependent_auc"] = {"error": str(error)}
    try:
        result.update(metrics.brier(typed, typed, scores, baseline))
    except Exception as error:
        result["brier_error"] = str(error)
    result["c_index_per_cancer_type"] = metrics.c_index_per_cancer_type(typed, scores).to_dict(
        "records"
    )
    return result


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def fga_check(training_dir: Path) -> dict | None:
    seg_path = training_dir / "data_cna_hg19.seg"
    if not seg_path.exists():
        return None
    samples = read_cbio_tsv(training_dir / "data_clinical_sample.txt", usecols=["SAMPLE_ID", "FGA"])
    derived = fraction_genome_altered(pd.read_csv(seg_path, sep="\t"))
    joined = samples.set_index("SAMPLE_ID")["FGA"].to_frame().join(derived.rename("derived"))
    joined = joined.dropna()
    diff = (joined["FGA"] - joined["derived"]).abs()
    return {
        "study": training_dir.name,
        "samples_compared": int(len(joined)),
        "max_abs_difference": float(diff.max()),
        "share_within_0_001_pct": round(float((diff <= 0.001).mean()) * 100, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", default=Path(f"data/{EXTERNAL_STUDY}"), type=Path)
    parser.add_argument("--training-study-dir", default=Path("data/msk_met_2021"), type=Path)
    parser.add_argument("--artifacts", default=Path("artifacts"), type=Path)
    parser.add_argument("--out", default=Path("artifacts/external_validation.json"), type=Path)
    parser.add_argument("--resamples", default=200, type=int)
    parser.add_argument(
        "--seed", default=None, type=int, help="training split seed; default: the model card's"
    )
    parser.add_argument("--test-size", default=0.2, type=float)
    parser.add_argument(
        "--file-gene-names",
        action="store_true",
        help="keep the study file's gene symbols instead of the portal's",
    )
    args = parser.parse_args()

    started = time.time()
    model = RiskModel(args.artifacts)
    baseline = pd.read_parquet(args.artifacts / "baseline_hazard.parquet")
    max_training_follow_up = float(model.reference["os_months"].max())

    study = args.study_dir
    patients = read_cbio_tsv(study / "data_clinical_patient.txt", dtype=str)
    samples = read_cbio_tsv(study / "data_clinical_sample.txt", dtype=str)
    timeline_path = study / "data_timeline_specimen.txt"
    timeline = read_cbio_tsv(timeline_path, dtype=str) if timeline_path.exists() else None

    # Who is new to this project.
    training_study_ids = set(
        read_cbio_tsv(args.training_study_dir / "data_clinical_patient.txt", usecols=["PATIENT_ID"])[
            "PATIENT_ID"
        ]
    )
    training_split_ids = set(model.reference["patient_id"])
    group_of = {
        pid: (
            "msk_met_training_split"
            if pid in training_split_ids
            else "msk_met_other" if pid in training_study_ids else "unseen"
        )
        for pid in patients["PATIENT_ID"]
    }
    print(f"{study.name}: {len(patients):,} patients, {len(samples):,} samples")
    for name, count in Counter(group_of.values()).most_common():
        print(f"  {name:24s} {count:>7,}")

    labels, dropped = survival_labels(patients)
    samples = first_sequenced_samples(samples[samples["PATIENT_ID"].isin(labels.index)], timeline)
    print(
        f"dropped {dropped['os_missing']:,} without OS and {dropped['os_not_positive']:,} "
        f"with OS <= 0; one sample per patient leaves {len(samples):,}"
    )

    print("reading genomic data")
    fga = fraction_genome_altered(pd.read_csv(study / "data_cna_hg19.seg", sep="\t"))
    raw_mutations = read_cbio_tsv(study / "data_mutations.txt")
    raw_cna = read_cbio_tsv(study / "data_cna.txt")
    if not args.file_gene_names:
        mapping = genes.load_symbol_map(
            set(raw_mutations["Hugo_Symbol"].dropna()) | set(raw_cna["Hugo_Symbol"].dropna()),
            cache=args.artifacts / "gene_symbols.json",
        )
        raw_mutations = genes.resolve_mutations(raw_mutations, mapping)
        raw_cna = genes.resolve_cna(raw_cna, mapping)
    mutations = mutation_payloads(raw_mutations)
    cna, profiled = cna_payloads(raw_cna)

    patient_records = patients.set_index("PATIENT_ID").to_dict("index")
    rows, ids, cna_flags = [], [], []
    for record in samples.to_dict("records"):
        sample_id, patient_id = record["SAMPLE_ID"], record["PATIENT_ID"]
        clinical = clinical_payload(
            record, patient_records.get(patient_id, {}), fga.get(sample_id, np.nan)
        )
        rows.append(
            feat.from_api_payloads(
                clinical,
                mutations.get(sample_id, []),
                cna.get(sample_id, []),
                model.schema,
                coverage_payload(record.get("GENE_PANEL"), sample_id in profiled),
            )
        )
        ids.append(patient_id)
        cna_flags.append(sample_id in profiled)
    print(f"built {len(rows):,} payloads in {time.time() - started:.0f}s")

    scores = model.risk_scores(rows)
    no_age_scores = model.risk_scores([dataclasses.replace(r, age=None) for r in rows])
    codes = [r.oncotree_code for r in rows]
    all_labels = truncate(labels.loc[ids], max_training_follow_up)
    groups = np.array([group_of[pid] for pid in ids])

    unseen = groups == "unseen"
    unseen_labels = all_labels[unseen]
    unseen_codes = [c for c, keep in zip(codes, unseen) if keep]
    unseen_rows = [r for r, keep in zip(rows, unseen) if keep]

    print(f"evaluating {int(unseen.sum()):,} unseen patients")
    main_result = evaluate(unseen_labels, scores[unseen], unseen_codes, baseline, args.resamples)
    main_result["c_index_age_hidden"] = round(
        metrics.c_index(
            unseen_labels["os_months"].to_numpy(),
            unseen_labels["event"].to_numpy(),
            no_age_scores[unseen],
        ),
        4,
    )

    # The same metrics on MSK-MET's test split, from this model and this code, so
    # the comparison column always describes the model being validated.
    print("scoring the MSK-MET test split for comparison")
    seed = args.seed if args.seed is not None else int(model.card["seed"])
    _, _, test_rows, test_labels = split_rows(args.training_study_dir, seed, args.test_size)
    test_rows = [feat.as_served(row) for row in test_rows]  # as the portal would send them
    test_labels = test_labels.loc[[row.patient_id for row in test_rows]]
    msk_met_test = evaluate(
        test_labels,
        model.risk_scores(test_rows),
        [row.oncotree_code for row in test_rows],
        baseline,
        0,
    )
    msk_met_per_type = {
        row["oncotree_code"]: row["c_index"] for row in msk_met_test["c_index_per_cancer_type"]
    }
    for row in main_result["c_index_per_cancer_type"]:
        row["msk_met_test_c_index"] = msk_met_per_type.get(row["oncotree_code"])

    consistency = {}
    for name in ("msk_met_other", "msk_met_training_split"):
        mask = groups == name
        if mask.sum() >= 100:
            consistency[name] = evaluate(
                all_labels[mask], scores[mask], [c for c, k in zip(codes, mask) if k], baseline, 0
            )

    payload = {
        "study": study.name,
        "model_version": model.card.get("model_version"),
        "gene_names": "study file" if args.file_gene_names else "portal",
        "follow_up_cut_months": round(max_training_follow_up, 1),
        "patients": {
            "in_study": int(len(patients)),
            **{k: int(v) for k, v in Counter(group_of.values()).items()},
            **dropped,
            "scored": int(len(rows)),
        },
        "fga_check": fga_check(args.training_study_dir),
        "unseen": {
            **main_result,
            "inputs": input_coverage(
                unseen_rows, model.schema, [f for f, k in zip(cna_flags, unseen) if k]
            ),
            "tertile_check": tertile_check(
                model, unseen_labels, scores[unseen], unseen_codes
            ),
        },
        "consistency_checks": {
            "note": (
                "Patients also in MSK-MET, scored from their MSK-CHORD record. Not a "
                "validation: the training-split group is in-sample."
            ),
            **consistency,
        },
        "msk_met_reference": {
            "c_index_test": model.card.get("c_index_test"),
            "c_index_out_of_fold": model.card.get("c_index_out_of_fold"),
            "test_split": msk_met_test,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, default=float))

    print("\n" + "=" * 72)
    print(f"unseen MSK-CHORD patients: {main_result['n']:,}, {main_result['events']:,} deaths")
    ci = main_result.get("c_index_95ci")
    print(f"C-index {main_result['c_index']:.4f}" + (f"  (95% CI {ci[0]:.4f} to {ci[1]:.4f})" if ci else ""))
    print(f"C-index with age hidden {main_result['c_index_age_hidden']:.4f}")
    print(f"time-dependent AUC      {main_result['time_dependent_auc']}")
    print(f"integrated Brier score  {main_result.get('integrated_brier_score')}")
    print(f"MSK-MET test split      C-index {msk_met_test['c_index']:.4f}")
    print(f"  time-dependent AUC    {msk_met_test['time_dependent_auc']}")
    print(f"  integrated Brier      {msk_met_test.get('integrated_brier_score')}")
    print("\nper cancer type (unseen MSK-CHORD vs MSK-MET test split):")
    print(pd.DataFrame(main_result["c_index_per_cancer_type"]).to_string(index=False))
    for name, result in consistency.items():
        print(f"\nconsistency check, {name}: n={result['n']:,}  C-index {result['c_index']:.4f}")
    print(f"\nwrote {args.out} in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
