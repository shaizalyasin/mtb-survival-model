"""Tests for the validation scripts' own logic, on small synthetic inputs.

These run without the study data. What they protect is the part of each script
that decides what the model is fed: a mistake there would produce a confident,
wrong validation number, which is worse than no number.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as feat  # noqa: E402
import metrics  # noqa: E402
import stress_test  # noqa: E402
import validate_external as ext  # noqa: E402
from features import FeatureSchema, PatientFeatures  # noqa: E402
from inference import PAN_CANCER, RiskModel  # noqa: E402


def _schema() -> FeatureSchema:
    """from_api_payloads only reads the panels, so nothing else is needed."""
    return FeatureSchema(
        version="test",
        oncotree_codes=["LUAD", feat.OTHER_CODE],
        mutation_genes=[],
        amp_genes=[],
        del_genes=[],
        panels={"SMALL": ["KRAS", "MYC", "TP53"]},
        columns=[],
    )


# --------------------------------------------------------------- external


def test_fga_is_length_weighted_and_counts_the_threshold_itself():
    seg = pd.DataFrame(
        {
            "ID": ["A", "A", "A", "B"],
            "chrom": [1, 1, 1, 1],
            "loc.start": [0, 100, 300, 0],
            "loc.end": [100, 300, 400, 50],
            "num.mark": [1, 1, 1, 1],
            "seg.mean": [0.5, 0.1, -0.2, 0.0],
        }
    )
    fga = ext.fraction_genome_altered(seg)
    assert fga["A"] == pytest.approx(200 / 400)
    assert fga["B"] == 0.0


def test_first_sequenced_sample_follows_the_timeline_not_the_sample_id():
    samples = pd.DataFrame(
        {
            "SAMPLE_ID": ["P1-T02", "P1-T03", "P2-T01", "P2-T02"],
            "PATIENT_ID": ["P1", "P1", "P2", "P2"],
        }
    )
    # P1-T03 was sequenced first even though its id sorts later.
    timeline = pd.DataFrame(
        {
            "PATIENT_ID": ["P1", "P1"],
            "START_DATE": ["48", "0"],
            "EVENT_TYPE": ["Sequencing", "Sequencing"],
            "SAMPLE_ID": ["P1-T02", "P1-T03"],
        }
    )
    kept = ext.first_sequenced_samples(samples, timeline)
    assert set(kept["SAMPLE_ID"]) == {"P1-T03", "P2-T01"}


def test_payload_is_what_the_tab_sends_and_resolves_like_the_portal():
    sample = {
        "SAMPLE_ID": "S1",
        "PATIENT_ID": "P1",
        "ONCOTREE_CODE": "LUAD",
        "GENE_PANEL": "SMALL",
        "SAMPLE_TYPE": "Primary",
        "TMB_NONSYNONYMOUS": "4.2",
        "MSI_SCORE": np.nan,
    }
    patient = {
        "GENDER": "Female",
        "CURRENT_AGE_DEID": "71",
        "OS_MONTHS": "12.5",
        "OS_STATUS": "1:DECEASED",
    }
    items = ext.clinical_payload(sample, patient, fga=0.3)

    assert all(set(item) == {"clinicalAttributeId", "value"} for item in items)
    sent = {item["clinicalAttributeId"] for item in items}
    assert not sent & {"SAMPLE_ID", "PATIENT_ID"}, "identifiers must not be sent"
    assert "MSI_SCORE" not in sent, "an absent value must not be sent as text"

    resolved = feat.from_api_payloads(
        items,
        [
            {"hugoGeneSymbol": "TP53", "mutationType": "Missense_Mutation"},
            {"hugoGeneSymbol": "KRAS", "mutationType": "Silent"},
        ],
        [{"hugoGeneSymbol": "MYC", "alteration": 2}],
        _schema(),
    )
    assert resolved.sex == "Female"
    assert resolved.age == 71.0
    assert any("CURRENT_AGE_DEID" in note for note in resolved.caveats)
    assert resolved.fga == pytest.approx(0.3)
    assert resolved.msi_score is None
    assert resolved.panel == "SMALL"
    assert resolved.mutated_genes == frozenset({"TP53"})
    assert resolved.amplified_genes == frozenset({"MYC"})


def test_cna_payload_keeps_confident_calls_and_records_profiled_samples():
    cna = pd.DataFrame(
        {"Hugo_Symbol": ["MYC", "CDKN2A", "PTEN"], "S1": [2, -2, -1], "S2": [0, 0, 1]}
    )
    payloads, profiled = ext.cna_payloads(cna)
    assert profiled == {"S1", "S2"}
    assert {(i["hugoGeneSymbol"], i["alteration"]) for i in payloads["S1"]} == {
        ("MYC", 2),
        ("CDKN2A", -2),
    }
    assert payloads["S2"] == []


def test_truncation_censors_follow_up_past_the_horizon():
    labels = pd.DataFrame({"os_months": [10.0, 90.0, 90.0], "event": [True, True, False]})
    cut = ext.truncate(labels, 80.0)
    assert list(cut["os_months"]) == [10.0, 80.0, 80.0]
    assert list(cut["event"]) == [True, False, False]


# ------------------------------------------------------------ stress test


def test_restrict_to_panel_drops_off_panel_genes_without_touching_the_original():
    patient = PatientFeatures(
        patient_id="P",
        sample_id="S",
        panel="BIG",
        mutated_genes=frozenset({"TP53", "ZZZ"}),
        amplified_genes=frozenset({"MYC"}),
        deleted_genes=frozenset({"ZZZ"}),
    )
    small = frozenset({"TP53", "MYC"})

    known = stress_test.restrict_to_panel(patient, small, "SMALL")
    assert known.panel == "SMALL"
    assert known.mutated_genes == frozenset({"TP53"})
    assert known.amplified_genes == frozenset({"MYC"})
    assert known.deleted_genes == frozenset()

    assert stress_test.restrict_to_panel(patient, small, None).panel is None
    assert patient.mutated_genes == frozenset({"TP53", "ZZZ"})


def test_cna_missing_blanks_only_copy_number_columns():
    patients = [
        PatientFeatures(
            patient_id=f"P{i}",
            sample_id=f"S{i}",
            panel="SMALL",
            age=60.0,
            oncotree_code="LUAD",
            mutated_genes=frozenset({"TP53"}),
            amplified_genes=frozenset({"MYC"}),
            deleted_genes=frozenset({"KRAS"}),
        )
        for i in range(2)
    ]
    schema = feat.build_schema(patients, {"SMALL": ["KRAS", "MYC", "TP53"]}, min_patients=1)
    row = feat.build_row(stress_test.cna_missing(patients[0]), schema)
    value = dict(zip(schema.columns, row))

    assert np.isnan(value["amp_MYC"]) and np.isnan(value["del_KRAS"])
    assert value["mut_TP53"] == 1.0 and value["age"] == 60.0


# ------------------------------------------------------- shared helpers


def test_position_uses_the_strictly_below_definition_and_falls_back():
    rng = np.random.default_rng(0)
    luad = rng.normal(size=150)
    reference = pd.DataFrame(
        {
            "oncotree_code": ["LUAD"] * 150 + ["RARE"] * 50,
            "risk_score": np.concatenate([luad, rng.normal(size=50)]),
        }
    )
    model = object.__new__(RiskModel)
    model.reference = reference

    lower, upper = np.quantile(luad, [1 / 3, 2 / 3])
    for score in (-3.0, float(luad[0]), 0.1, 3.0):
        percentile, tertile, code, n = model.position(score, "LUAD")
        assert (code, n) == ("LUAD", 150)
        assert percentile == int(round(float((luad < score).mean() * 100)))
        expected = "low" if score < lower else "high" if score >= upper else "intermediate"
        assert tertile == expected

    _, _, code, n = model.position(0.0, "RARE")
    assert (code, n) == (PAN_CANCER, 200)


def test_km_survival_at_a_horizon():
    months = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.array([1, 0, 1, 0])
    assert metrics.km_survival_at(months, event, 2.5) == pytest.approx(0.75)
    assert metrics.km_survival_at(months, event, 3.5) == pytest.approx(0.375)
    assert metrics.km_survival_at(months, event, 10.0) is None
