"""Training-time masking, so the model learns what a missing input means.

In MSK-MET almost nothing is missing except genes off a patient's panel, and
patients on the smaller, older panels fared much worse (24-month survival 0.45
on IMPACT341 against 0.66 on IMPACT468). Model 1.0.0 therefore learned
"missing" as "older panel, worse outcome": in the stress test, hiding every
copy-number value moved patients up 50 percentile points on average. A study
that simply lacks copy-number data was scored as if it came from 2014.

The fix is to show the model missing values that carry no such meaning. Every
training patient appears twice: once as recorded, and once with input groups
hidden at random, each with probability `rate` and at least one per copy. The
hidden copy is made on the built rows, but reproduces exactly what
`features.build_row` emits for a patient whose input is absent;
tests/test_masking.py holds the two to each other.

The copy shares the patient's outcome, so every split that early stopping or
cross-validation makes must keep a patient's two rows on the same side.
`train.fit` splits by patient for that reason.

Cancer type is never hidden. The design treats it as a required input: a model
that does not know the cancer type should not answer.

A group can be given its own rate. The small panel needs one: at the shared rate
of 0.2, model 1.1.0 still made a patient whose genes were cut to IMPACT341 look
12.6 percentile points riskier, because the 1,400 patients really sequenced on
it, who fared badly, were too large a share of all rows with that pattern.
Model 1.2.0 hides it at 0.5, alongside the sequencing-period columns in
features.py; together they bring that shift to 3.5 points (report.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GROUPS = (
    "age",
    "sex",
    "sample_type",
    "tmb",
    "msi_score",
    "fga",
    "copy_number",
    "small_panel",
)
DEFAULT_RATE = 0.2
SMALL_PANEL = "IMPACT341"
SMALL_PANEL_RATE = 0.5
GENE_PREFIXES = ("mut_", "amp_", "del_")
CNA_PREFIXES = ("amp_", "del_")

# Group -> (column, value written when hidden). The value matches build_row:
# an absent input is NaN, and an absent TMB or MSI score also sets its flag.
SCALAR_GROUPS = {
    "age": (("age", np.nan),),
    "sex": (("sex_female", np.nan),),
    "sample_type": (("sample_is_metastasis", np.nan),),
    "tmb": (("tmb", np.nan), ("tmb_missing", 1.0)),
    "msi_score": (("msi_score", np.nan), ("msi_score_missing", 1.0)),
    "fga": (("fga", np.nan),),
}


@dataclass(frozen=True)
class Masking:
    rate: float
    small_panel_genes: frozenset[str]
    # Group -> rate, for groups that should not use `rate`.
    group_rates: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        unknown = set(self.group_rates) - set(GROUPS)
        if unknown:
            raise ValueError(f"unknown masking groups: {sorted(unknown)}")

    def rates(self) -> np.ndarray:
        return np.array([self.group_rates.get(g, self.rate) for g in GROUPS])

    def _columns(self, columns: list[str]) -> dict[str, list[tuple[int, float]]]:
        """Group -> (column position, value) pairs for these columns."""
        position = {name: index for index, name in enumerate(columns)}
        plan: dict[str, list[tuple[int, float]]] = {
            group: [(position[c], v) for c, v in pairs if c in position]
            for group, pairs in SCALAR_GROUPS.items()
        }
        plan["copy_number"] = [
            (i, np.nan) for i, c in enumerate(columns) if c.startswith(CNA_PREFIXES)
        ]
        # A smaller panel leaves every gene off it untested, including genes the
        # larger panel found altered: build_row makes all of them NaN.
        plan["small_panel"] = [
            (i, np.nan)
            for i, c in enumerate(columns)
            if c.startswith(GENE_PREFIXES) and c[4:] not in self.small_panel_genes
        ]
        return plan

    def apply(self, x: pd.DataFrame, hidden: np.ndarray) -> pd.DataFrame:
        """Hide group g in row i wherever hidden[i, g] is True."""
        plan = self._columns(list(x.columns))
        values = x.to_numpy(dtype=np.float64, copy=True)
        for g, group in enumerate(GROUPS):
            rows = np.flatnonzero(hidden[:, g])
            for column, value in plan[group]:
                values[rows, column] = value
        return pd.DataFrame(values, columns=x.columns, index=x.index)

    def masked_copy(self, x: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        hidden = rng.random((len(x), len(GROUPS))) < self.rates()
        # At least one group per copy, so no copy is a plain duplicate.
        empty = ~hidden.any(axis=1)
        hidden[np.flatnonzero(empty), rng.integers(0, len(GROUPS), empty.sum())] = True
        return self.apply(x, hidden)

    def augment(
        self, x: pd.DataFrame, y: pd.DataFrame, seed: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The recorded rows followed by one masked copy of each."""
        copy = self.masked_copy(x, np.random.default_rng(seed))
        return pd.concat([x, copy]), pd.concat([y, y])

    def describe(self) -> dict:
        return {
            "rate": self.rate,
            "group_rates": dict(self.group_rates),
            "groups": list(GROUPS),
            "small_panel": SMALL_PANEL,
            "copies_per_patient": 1,
        }


def for_schema(
    schema, rate: float = DEFAULT_RATE, small_panel_rate: float | None = None
) -> Masking:
    return Masking(
        rate=rate,
        small_panel_genes=frozenset(schema.panels[SMALL_PANEL]),
        group_rates={} if small_panel_rate is None else {"small_panel": small_panel_rate},
    )
