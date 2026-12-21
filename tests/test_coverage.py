"""What the portal says was tested decides what counts as untested.

The Prognosis tab reads the portal's gene-panel data for the sample and sends,
per profile, whether the sample was profiled and which genes its panel tested.
These tests hold the service to that: a gene off the sample's panel is missing,
not negative, for any panel the portal knows; copy-number data that does not
exist is missing, not "none found"; and a sample without mutation data is
refused rather than scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as feat  # noqa: E402
from features import NotScorable, PatientFeatures  # noqa: E402

SMALL = ["KRAS", "MYC", "TP53"]
PANELS = {"IMPACT341": SMALL, "IMPACT468": SMALL + ["CDKN2A", "EGFR"]}
CLINICAL = [{"clinicalAttributeId": "ONCOTREE_CODE", "value": "LUAD"}]
# A panel the schema does not store, as a portal outside MSK might use.
OTHER_PANEL = {"profiled": True, "genePanelId": "TSO500", "genes": ["TP53", "EGFR", "MYC"]}


@pytest.fixture(scope="module")
def schema() -> feat.FeatureSchema:
    patients = [
        PatientFeatures(
            patient_id="P0",
            sample_id="S0",
            panel="IMPACT468",
            oncotree_code="LUAD",
            mutated_genes=frozenset({"TP53", "KRAS", "EGFR"}),
            amplified_genes=frozenset({"MYC", "EGFR"}),
            deleted_genes=frozenset({"CDKN2A"}),
        )
    ]
    return feat.build_schema(patients, PANELS, min_patients=1)


def _value(schema, patient, column) -> float:
    return feat.build_row(patient, schema)[schema.columns.index(column)]


def _genes(schema, patient, prefixes=("mut_", "amp_", "del_")) -> np.ndarray:
    row = feat.build_row(patient, schema)
    return np.array([row[i] for i, c in enumerate(schema.columns) if c.startswith(prefixes)])


def test_without_coverage_nothing_changes(schema):
    clinical = CLINICAL + [{"clinicalAttributeId": "GENE_PANEL", "value": "IMPACT341"}]
    patient = feat.from_api_payloads(clinical, [], [], schema)
    assert patient.cna_available and patient.mutation_tested is None
    assert np.isnan(_value(schema, patient, "mut_EGFR")), "IMPACT341 does not test EGFR"


def test_a_panel_the_schema_does_not_store_still_marks_untested_genes(schema):
    coverage = {"mutations": OTHER_PANEL, "discrete_cna": OTHER_PANEL}
    patient = feat.from_api_payloads(CLINICAL, [], [], schema, coverage)

    assert patient.panel == "TSO500"
    assert np.isnan(_value(schema, patient, "mut_KRAS")), "KRAS is not on this panel"
    assert _value(schema, patient, "mut_EGFR") == 0.0, "EGFR was tested and not found"
    assert np.isnan(_value(schema, patient, "del_CDKN2A"))
    assert _value(schema, patient, "amp_MYC") == 0.0
    assert not patient.caveats


def test_whole_exome_tests_every_gene(schema):
    coverage = {"mutations": {"profiled": True}, "discrete_cna": {"profiled": True}}
    clinical = CLINICAL + [{"clinicalAttributeId": "GENE_PANEL", "value": "IMPACT341"}]
    patient = feat.from_api_payloads(clinical, [], [], schema, coverage)
    # The portal's word beats the attribute: nothing is untested.
    assert not np.isnan(_genes(schema, patient)).any()


def test_no_copy_number_profile_is_missing_not_none_found(schema):
    coverage = {"mutations": {"profiled": True}, "discrete_cna": {"profiled": False}}
    patient = feat.from_api_payloads(CLINICAL, [], [], schema, coverage)
    assert not patient.cna_available
    assert np.isnan(_genes(schema, patient, ("amp_", "del_"))).all()
    assert not np.isnan(_genes(schema, patient, ("mut_",))).any()


def test_no_mutation_data_is_refused(schema):
    with pytest.raises(NotScorable):
        feat.from_api_payloads(CLINICAL, [], [], schema, {"mutations": {"profiled": False}})


def test_a_stored_panel_named_without_genes_uses_the_stored_genes(schema):
    coverage = {"mutations": {"profiled": True, "genePanelId": "IMPACT341"}}
    patient = feat.from_api_payloads(CLINICAL, [], [], schema, coverage)
    assert np.isnan(_value(schema, patient, "mut_EGFR"))
    assert _value(schema, patient, "mut_KRAS") == 0.0


def test_an_unknown_panel_without_genes_says_so(schema):
    coverage = {"mutations": {"profiled": True, "genePanelId": "TSO500"}}
    patient = feat.from_api_payloads(CLINICAL, [], [], schema, coverage)
    assert not np.isnan(_genes(schema, patient, ("mut_",))).any()
    assert any("TSO500" in caveat for caveat in patient.caveats)
