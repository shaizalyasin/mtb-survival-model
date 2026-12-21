"""The sequencing-period columns: set in training, never by serving.

The period stands in for when a training patient was sequenced. A served
patient is always in the current period, so serving must build all zeros there
whatever panel the portal reports, and anything scored "as served" must equal
what serving would have built.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as feat  # noqa: E402
import train  # noqa: E402
from features import PatientFeatures  # noqa: E402

SMALL = ["KRAS", "MYC", "TP53"]
PANELS = {"IMPACT341": SMALL, "IMPACT468": SMALL + ["CDKN2A", "EGFR"]}
PERIODS = ["IMPACT341", "IMPACT410"]


def _patient(i: int = 0, period: str | None = None, panel: str = "IMPACT468") -> PatientFeatures:
    return PatientFeatures(
        patient_id=f"P{i}",
        sample_id=f"S{i}",
        panel=panel,
        age=60.0 + i,
        sex="Female",
        sample_type="Primary",
        oncotree_code="LUAD",
        tmb=5.0,
        msi_score=0.1,
        fga=0.1,
        mutated_genes=frozenset({"TP53"}),
        period_panel=period,
    )


def _schema(patients=None) -> feat.FeatureSchema:
    return feat.build_schema(
        patients or [_patient()], PANELS, min_patients=1, period_panels=PERIODS
    )


def _period_values(row: np.ndarray, schema: feat.FeatureSchema) -> list[float]:
    return [row[schema.columns.index(c)] for c in schema.period_columns]


def test_period_columns_are_one_hot_and_current_is_all_zero():
    schema = _schema()
    assert schema.period_columns == ["period_IMPACT341", "period_IMPACT410"]
    assert _period_values(feat.build_row(_patient(period="IMPACT341"), schema), schema) == [1, 0]
    assert _period_values(feat.build_row(_patient(period="IMPACT410"), schema), schema) == [0, 1]
    assert _period_values(feat.build_row(_patient(period="IMPACT468"), schema), schema) == [0, 0]
    assert _period_values(feat.build_row(_patient(period=None), schema), schema) == [0, 0]


def test_period_does_not_decide_which_genes_were_tested():
    # EGFR is on IMPACT468 but not on IMPACT341.
    with_egfr = dataclasses.replace(_patient(1), mutated_genes=frozenset({"TP53", "EGFR"}))
    schema = _schema([_patient(0), with_egfr])
    assert "mut_EGFR" in schema.columns

    row = feat.build_row(_patient(period="IMPACT341", panel="IMPACT468"), schema)
    assert row[schema.columns.index("mut_EGFR")] == 0.0, "the period, not the panel, decided"


def test_serving_never_sets_a_period_even_on_an_old_panel():
    schema = _schema()
    clinical = [
        {"clinicalAttributeId": "ONCOTREE_CODE", "value": "LUAD", "sampleId": "S1"},
        {"clinicalAttributeId": "GENE_PANEL", "value": "IMPACT341", "sampleId": "S1"},
    ]
    patient = feat.from_api_payloads(clinical, [], [], schema)
    assert patient.panel == "IMPACT341"
    assert patient.period_panel is None
    assert _period_values(feat.build_row(patient, schema), schema) == [0, 0]


def test_served_matrix_equals_what_serving_builds():
    patients = [_patient(0, "IMPACT341"), _patient(1, "IMPACT410"), _patient(2, None)]
    schema = _schema(patients)
    recorded = feat.build_matrix(patients, schema)
    served = feat.build_matrix([feat.as_served(p) for p in patients], schema)
    pd.testing.assert_frame_equal(feat.as_served_matrix(recorded, schema), served)
    # The recorded matrix itself is left alone.
    assert recorded["period_IMPACT341"].tolist() == [1.0, 0.0, 0.0]


def test_a_schema_from_before_the_period_columns_still_loads(tmp_path):
    schema = feat.build_schema([_patient()], PANELS, min_patients=1)
    stored = dataclasses.asdict(schema)
    del stored["period_panels"]
    path = tmp_path / "feature_schema.json"
    path.write_text(json.dumps(stored))

    loaded = feat.FeatureSchema.load(path)
    assert loaded.period_panels == [] and loaded.columns == schema.columns
    assert len(feat.build_row(_patient(period="IMPACT341"), loaded)) == len(loaded.columns)
    x = feat.build_matrix([_patient()], loaded)
    assert feat.as_served_matrix(x, loaded) is x


def test_out_of_fold_scores_every_view_with_the_same_folds():
    rng = np.random.default_rng(0)
    patients = [
        dataclasses.replace(
            _patient(i, period="IMPACT341" if i % 4 == 0 else None),
            age=float(rng.integers(30, 90)),
        )
        for i in range(200)
    ]
    schema = _schema(patients)
    x = feat.build_matrix(patients, schema)
    risk = 0.03 * x["age"].to_numpy() + 0.8 * x["period_IMPACT341"].to_numpy()
    y = pd.DataFrame(
        {
            "os_months": rng.exponential(np.exp(-risk) * 200) + 0.1,
            "event": rng.random(200) < 0.7,
        },
        index=x.index,
    )

    served = feat.as_served_matrix(x, schema)
    views = train.out_of_fold(
        x, y, train.DEFAULT_PARAMS, seed=1, folds=2, views={"recorded": x, "served": served}
    )
    plain = train.out_of_fold(x, y, train.DEFAULT_PARAMS, seed=1, folds=2)

    assert set(views) == {"recorded", "served"}
    np.testing.assert_allclose(views["recorded"], plain)
    # Patients in the current period score the same either way.
    current = x["period_IMPACT341"].to_numpy() == 0
    np.testing.assert_allclose(views["served"][current], views["recorded"][current])
