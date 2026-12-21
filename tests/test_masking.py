"""Masked training rows must be the rows serving would build, and gene names
must resolve the way the portal resolves them.

If a masked copy differed from what build_row emits for a patient with that
input absent, the model would learn a "missing" that serving never produces,
which is the train/serve skew features.py exists to prevent.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as feat  # noqa: E402
import genes  # noqa: E402
import masking  # noqa: E402
import stress_test  # noqa: E402
import train  # noqa: E402
from features import PatientFeatures  # noqa: E402

SMALL = ["KRAS", "MYC", "TP53"]
PANELS = {"IMPACT341": SMALL, "IMPACT468": SMALL + ["CDKN2A", "EGFR"]}


def _patients(n: int = 4) -> list[PatientFeatures]:
    return [
        PatientFeatures(
            patient_id=f"P{i}",
            sample_id=f"S{i}",
            panel="IMPACT468",
            age=60.0 + i,
            sex="Female" if i % 2 else "Male",
            sample_type="Primary" if i % 2 else "Metastasis",
            oncotree_code="LUAD",
            tmb=5.0 + i,
            msi_score=0.1 * i,
            fga=0.05 * i,
            mutated_genes=frozenset({"TP53", "EGFR"}),
            amplified_genes=frozenset({"MYC", "EGFR"}),
            deleted_genes=frozenset({"CDKN2A"}),
        )
        for i in range(n)
    ]


# What build_row should see for a patient with each group absent.
AS_SERVED = {
    "age": lambda p: dataclasses.replace(p, age=None),
    "sex": lambda p: dataclasses.replace(p, sex=None),
    "sample_type": lambda p: dataclasses.replace(p, sample_type=None),
    "tmb": lambda p: dataclasses.replace(p, tmb=None),
    "msi_score": lambda p: dataclasses.replace(p, msi_score=None),
    "fga": lambda p: dataclasses.replace(p, fga=None),
    "copy_number": stress_test.cna_missing,
    "small_panel": lambda p: stress_test.restrict_to_panel(
        p, frozenset(SMALL), "IMPACT341"
    ),
}


def test_every_group_is_covered():
    assert set(AS_SERVED) == set(masking.GROUPS)


@pytest.mark.parametrize("group", masking.GROUPS)
def test_masked_row_equals_the_row_serving_builds(group):
    patients = _patients()
    schema = feat.build_schema(patients, PANELS, min_patients=1)
    rows = feat.build_matrix(patients, schema)

    hidden = np.zeros((len(patients), len(masking.GROUPS)), dtype=bool)
    hidden[:, masking.GROUPS.index(group)] = True
    masked = masking.for_schema(schema).apply(rows, hidden)

    served = feat.build_matrix([AS_SERVED[group](p) for p in patients], schema)
    np.testing.assert_array_equal(
        np.isnan(masked.to_numpy()), np.isnan(served.to_numpy()), f"NaN pattern, {group}"
    )
    finite = ~np.isnan(served.to_numpy())
    np.testing.assert_array_equal(masked.to_numpy()[finite], served.to_numpy()[finite])


def test_augment_doubles_rows_and_every_copy_hides_something():
    patients = _patients(50)
    schema = feat.build_schema(patients, PANELS, min_patients=1)
    rows = feat.build_matrix(patients, schema)
    labels = pd.DataFrame(
        {"os_months": np.arange(1.0, 51.0), "event": np.arange(50) % 2 == 0},
        index=rows.index,
    )

    # Rate 0 still forces one hidden group per copy.
    x, y = masking.Masking(rate=0.0, small_panel_genes=frozenset(SMALL)).augment(
        rows, labels, seed=1
    )
    assert len(x) == len(y) == 100
    assert list(x.index[:50]) == list(x.index[50:]) == list(rows.index)
    original, copy = x.iloc[:50].to_numpy(), x.iloc[50:].to_numpy()
    same = (original == copy) | (np.isnan(original) & np.isnan(copy))
    assert (~same).any(axis=1).all(), "a masked copy is identical to its original"


def test_a_group_can_have_its_own_rate():
    patients = _patients(50)
    schema = feat.build_schema(patients, PANELS, min_patients=1)
    rows = feat.build_matrix(patients, schema)

    # Every copy cuts genes to the small panel and hides nothing else.
    m = masking.for_schema(schema, rate=0.0, small_panel_rate=1.0)
    copy = m.masked_copy(rows, np.random.default_rng(1))
    served = feat.build_matrix([AS_SERVED["small_panel"](p) for p in patients], schema)
    np.testing.assert_array_equal(np.isnan(copy.to_numpy()), np.isnan(served.to_numpy()))
    assert m.describe()["group_rates"] == {"small_panel": 1.0}

    with pytest.raises(ValueError):
        masking.Masking(rate=0.2, small_panel_genes=frozenset(), group_rates={"panel": 0.5})


def test_fit_saves_exactly_the_rounds_it_evaluated():
    rng = np.random.default_rng(0)
    patients = []
    for i in range(300):
        p = _patients(1)[0]
        patients.append(
            dataclasses.replace(
                p,
                patient_id=f"P{i}",
                age=float(rng.integers(30, 90)),
                tmb=float(rng.gamma(2.0, 3.0)),
                mutated_genes=frozenset(g for g in ("TP53", "KRAS") if rng.random() < 0.4),
            )
        )
    schema = feat.build_schema(patients, PANELS, min_patients=1)
    x = feat.build_matrix(patients, schema)
    risk = 0.03 * x["age"].to_numpy() + 0.5 * np.nan_to_num(x["mut_TP53"].to_numpy())
    months = rng.exponential(np.exp(-risk) * 200) + 0.1
    y = pd.DataFrame({"os_months": months, "event": rng.random(300) < 0.7}, index=x.index)

    booster, rounds = train.fit(
        x, y, train.DEFAULT_PARAMS, seed=3, masking=masking.for_schema(schema)
    )
    assert booster.num_boosted_rounds() == rounds


# ----------------------------------------------------------------- genes

MAPPING = {"MLL2": "KMT2D", "KMT2D": "KMT2D", "CDKN2Ap14ARF": None, "TP53": "TP53"}


def test_cna_rows_for_one_gene_merge_per_sample():
    cna = pd.DataFrame(
        {
            "Hugo_Symbol": ["MLL2", "KMT2D", "CDKN2Ap14ARF", "TP53"],
            "S1": [2.0, np.nan, -2.0, 0.0],
            "S2": [np.nan, -2.0, 0.0, 0.0],
        }
    )
    out = genes.resolve_cna(cna, MAPPING).set_index("Hugo_Symbol")
    assert list(out.index) == ["KMT2D", "TP53"]
    assert out.loc["KMT2D", "S1"] == 2.0
    assert out.loc["KMT2D", "S2"] == -2.0


def test_mutations_are_renamed_and_unresolvable_ones_dropped():
    mutations = pd.DataFrame(
        {"Hugo_Symbol": ["MLL2", "KMT2D", "CDKN2Ap14ARF"], "Tumor_Sample_Barcode": ["A", "B", "C"]}
    )
    out = genes.resolve_mutations(mutations, MAPPING)
    assert list(out["Hugo_Symbol"]) == ["KMT2D", "KMT2D"]
    assert list(out["Tumor_Sample_Barcode"]) == ["A", "B"]


def test_symbol_map_is_served_from_the_cache_without_network(tmp_path, monkeypatch):
    cache = tmp_path / "gene_symbols.json"
    cache.write_text(json.dumps({"MLL2": "KMT2D", "CDKN2Ap14ARF": None}))

    def no_network(_symbols):
        raise AssertionError("cache hit must not call the API")

    monkeypatch.setattr(genes, "fetch_symbol_map", no_network)
    assert genes.load_symbol_map(["MLL2", "CDKN2Ap14ARF"], cache) == {
        "MLL2": "KMT2D",
        "CDKN2Ap14ARF": None,
    }
