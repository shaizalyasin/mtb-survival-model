"""Resolve gene symbols the way cBioPortal does, so training sees what serving sees.

The MSK study files record some genes under outdated HGNC symbols and mix them
with the current ones: msk_met_2021 has 2,481 mutations recorded as KMT2D and
681 as MLL2, which is the same gene. cBioPortal resolves every symbol when it
imports a study, and its API only ever returns the current one: an MLL2
mutation in the msk_chord_2024 file comes back from the API as KMT2D. Left
alone, the model learns one gene as two features, and the old-name feature can
never be set in the portal.

So the flat files are resolved through the portal's own gene table before any
feature is built. A current symbol stays as it is, an alias becomes the gene it
names, and a symbol the portal cannot resolve (an ambiguous alias, or an
MSK-specific name such as CDKN2Ap14ARF) is dropped, because it can never arrive
in a served payload. The study files cannot do this themselves: their
Entrez_Gene_Id is 0 on exactly the rows that carry an old symbol, and the CNA
file has no identifier column at all.

Lookups are cached in artifacts/gene_symbols.json, like the panel definitions,
so training is reproducible without network access.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

import pandas as pd

API = "https://www.cbioportal.org/api"
DEFAULT_CACHE = Path("artifacts/gene_symbols.json")
BATCH = 500


def _request(url: str, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def fetch_symbol_map(symbols: list[str]) -> dict[str, str | None]:
    """Symbol -> the portal's current symbol for it, or None if unresolvable."""
    current: set[str] = set()
    for start in range(0, len(symbols), BATCH):
        found = _request(
            f"{API}/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", symbols[start : start + BATCH]
        )
        current |= {gene["hugoGeneSymbol"] for gene in found}

    resolved: dict[str, str | None] = {s: s for s in symbols if s in current}
    for symbol in symbols:
        if symbol in resolved:
            continue
        matches = _request(f"{API}/genes?alias={urllib.parse.quote(symbol)}")
        names = {gene["hugoGeneSymbol"] for gene in matches}
        # An alias naming more than one gene is skipped by the portal's
        # importer too, so it is dropped here rather than guessed.
        resolved[symbol] = names.pop() if len(names) == 1 else None
    return resolved


def load_symbol_map(
    symbols: Iterable[str], cache: Path = DEFAULT_CACHE
) -> dict[str, str | None]:
    """Resolve `symbols`, fetching only those not already in the cache."""
    wanted = sorted({s for s in symbols if isinstance(s, str) and s.strip()})
    cached: dict[str, str | None] = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [s for s in wanted if s not in cached]
    if missing:
        cached.update(fetch_symbol_map(missing))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(cached, indent=1, sort_keys=True))
    return {s: cached[s] for s in wanted}


def resolve_mutations(mutations: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    symbols = mutations["Hugo_Symbol"].map(mapping)
    return mutations.assign(Hugo_Symbol=symbols).dropna(subset=["Hugo_Symbol"])


def resolve_cna(cna: pd.DataFrame, mapping: dict[str, str | None]) -> pd.DataFrame:
    """Rename rows; where two rows now name one gene, merge them per sample.

    A cell for a gene off the sample's panel is missing, so for a given sample
    normally only one of an old/new pair carries a call. The first call present
    is kept.
    """
    frame = cna.set_index("Hugo_Symbol")
    frame.index = pd.Index([mapping.get(s) for s in frame.index], name="Hugo_Symbol")
    frame = frame[frame.index.notna()].copy()  # consolidate before the groupby
    return frame.groupby(level=0, sort=False).first().reset_index()


def summary(before: pd.Series, mapping: dict[str, str | None]) -> dict[str, int]:
    """How many records were renamed or dropped, for the training log."""
    resolved = before.map(mapping)
    return {
        "renamed": int((resolved.notna() & (resolved != before)).sum()),
        "dropped": int(resolved.isna().sum()),
    }
