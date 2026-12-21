# mtb-survival-model

An overall survival risk model trained on MSK-MET, served to a Molecular Tumor
Board portal as a stateless HTTP service.

The model is deliberately ordinary. Pan-cancer survival prediction is a
well-covered problem and a gradient-boosted Cox model is a defensible baseline,
not a research contribution. What this repository is actually for is the path
from a model to a clinician's screen: a feature schema that cannot drift
between training and serving, missing data that stays missing instead of
becoming zero, a percentile against a named reference cohort, attributions in
clinical language, and a service that retains nothing.

It is used by a tab in [`mtb-clinical-tools`](https://github.com/shaizalyasin/mtb-clinical-tools),
deployed by [`mtb`](https://github.com/shaizalyasin/mtb). Neither needs a fork
of cBioPortal.

## Status

The end-to-end slice works: download, verify, train, serve a real patient
fetched live from a portal, render the figure.

| | |
| --- | --- |
| Model | 1.2.0 |
| Cohort | `msk_met_2021`, 24,561 patients after exclusions |
| Features | 741 (8 clinical, 2 sequencing period, 54 cancer type, 440 mutation, 168 amplification, 69 deletion) |
| Test C-index, as served | **0.7054** |
| Out-of-fold C-index, as served | 0.6953 |
| Time-dependent AUC, 12 / 24 / 60 months | 0.734 / 0.747 / 0.734 |
| Integrated Brier score | 0.183 (0.25 = always predicting 50%) |
| Unseen MSK-CHORD patients, C-index | 0.7160 (n = 11,935) |

1.2.0 changes four things from 1.0.0:
- Gene symbols are resolved to the portal's current names.
- Training hides inputs at random, and the smallest panel more often than the
  rest, so that "missing" stops meaning "older panel".
- Two columns record the sequencing period in training. Serving never fills
  them, so every served patient is scored as sequenced in the current period.
- The saved model is cut to the trees that were evaluated.

"As served" means scored that way. With each test patient's recorded period
instead, the test C-index is 0.7113, against 0.7126 for 1.0.0. In exchange, a
missing input or a small panel moves a patient's percentile far less. Full
numbers, per-cancer-type breakdown and limitations are in
[`report.md`](report.md).

## The number to compare against, and why ours is lower

This reproduces the feature set of [Mestrallet, *Onco* 2025](https://doi.org/10.3390/onco5010008),
which used the same cohort and reported a C-index of 0.76.

That 0.76 is not our target, for two reasons that are both deliberate:

1. It was measured on `msk_met_2021` **merged with `msk_ch_2020`**, n = 16,603,
   with **treatment** as a feature. Treatment is not knowable for a patient at
   the moment of sequencing, so it cannot go in a model that has to score a
   newly sequenced patient.
2. Its strongest single predictor is **metastasis count**. That is accumulated
   over the patient's whole disease course. Relative to the sequencing
   timepoint it is future information, and a model using it looks excellent and
   predicts nothing you did not already know.

So the gap between 0.71 and 0.76 is the point, not a shortfall. The ablation
measures it. It was run on model 1.0.0 and not repeated:

| arm | features | C-index |
| --- | ---: | ---: |
| Clinical only (age, sex, cancer type, sample type) | 57 | 0.6733 |
| Genomic only (mutations, CNA, TMB, MSI, FGA) | 695 | 0.6755 |
| **Full model (served as 1.0.0)** | **752** | **0.7126** |
| Full + metastasis count (never served) | 753 | 0.7379 |

Three things come out of that:

- Genomics adds **+0.0393** over knowing age, sex, cancer type and sample type.
  Modest, real, and the number to quote when asked whether the sequencing earns
  its place.
- Genomic alone (0.6755) is about as strong as clinical alone (0.6733). The
  usual objection that a pan-cancer model only learns the diagnosis is half
  true at most.
- **One excluded column is worth two thirds of the entire gene panel.**
  Metastasis count alone adds 0.0253 where 695 genomic features add 0.0393.
  That single column is most of why the published number is higher, and it
  cannot be known for a newly sequenced patient.

Arm 4 is not a model anyone should deploy. It is a measurement, and the schema
flag that enables it is never set on a served model.

Within a single cancer type the picture is more sober: 0.55 for high-grade
serous ovarian up to 0.77 for prostate. See [`report.md`](report.md).

## What the model is allowed to know

Every feature is retrievable for a new patient in one round trip at the time of
sequencing: age, sex, sample type, OncoTree code, TMB, MSI score, fraction of
genome altered, mutated genes, amplified and deeply deleted genes.

Explicitly excluded, with the reason recorded in [`src/load.py`](src/load.py):
`MET_COUNT`, `MET_SITE_COUNT`, `IS_DIST_MET_MAPPED`, `METASTATIC_SITE`,
`AGE_AT_EVIDENCE_OF_METS`, the 21 `DMETS_DX_*` site flags, and treatment.

## Four things found in the data that change the result

**Off-panel genes are untested, not wild type.** MSK-MET mixes three IMPACT
panel versions, and 32% of patients were sequenced on a panel smaller than the
largest. Coding a gene that was never on a patient's panel as "no mutation
found" asserts a negative result nobody measured. Those cells are NaN instead,
which is 4.3% of all gene cells. Panel definitions are not in the study
tarball and are fetched from the cBioPortal API, then cached.

**Gene symbols in the study files are partly out of date.** The files record
some genes under old names (MLL2 for KMT2D, WHSC1 for NSD2, the HIST1H3
histone genes) and mix old and new names for the same gene. The portal's API
returns only current names, and the panel definitions use them too. Model 1.0.0
had 38 gene columns under old names that matched no panel, so they were empty
for every patient and mutations recorded under those names were ignored.
[`src/genes.py`](src/genes.py) now resolves every symbol through the portal's
gene table before training, so training sees the names serving sees.

**The panel also marks when a patient was sequenced.** MSK moved from
IMPACT341 to IMPACT410 to IMPACT468 over the cohort's years, and patients on
the older panels fared much worse: 24-month survival 0.45 on IMPACT341 against
0.66 on IMPACT468. Models 1.0.0 and 1.1.0 picked that up from the pattern of
untested genes, so any patient on a small panel was scored as if sequenced in
2014. Model 1.2.0 gives the period its own two columns, filled from the panel
in training and never by serving, and hides the small panel more often in
training. A patient whose genes are cut to IMPACT341 now moves 3.5 percentile
points on average, against 12.6 in 1.1.0 and 24.5 in 1.0.0.

The shipped schema carries **five** panels rather than those three. Training
only ever saw the three in MSK-MET, but a served study can use others, and
`msk_chord_2024` adds IMPACT505 and IMPACT-HEME-400. A panel the schema does
not recognise means no gene can be marked untested, which quietly turns "never
looked at" back into "looked at and found nothing" for every gene off that
panel. So those two are stored as well, even though no training patient was
sequenced on them.

**Attribute names differ between studies.** The flat file calls it `FGA` while
the REST API calls it `FRACTION_GENOME_ALTERED`. The demo study uses `GENDER`
and `CURRENT_AGE_DEID` where the training study uses `SEX` and
`AGE_AT_SEQUENCING`. The alias table in [`src/features.py`](src/features.py)
handles the names, but `CURRENT_AGE_DEID` is age **today**, not age at
sequencing, so for a sample sequenced years ago it runs high. That difference
is reported in the response as an `input_caveats` entry rather than absorbed
silently.

## Running it

```bash
make setup      # virtualenv and pinned dependencies
make train      # downloads 34 MB, trains, writes artifacts/, a few minutes
make test       # 37 tests
make demo       # scores a live MSK-CHORD patient, warning if they were in training
make serve      # http://localhost:8000
make validate-external  # the model on MSK-CHORD patients not in MSK-MET
make stress-test        # what each missing input costs, on the test split
```

The artefacts are committed (about 1 MB), so a clone can serve without
retraining. `make artifact-size` fails the build above 50 MB.

```bash
docker build -t mtb-survival-model .
docker run --rm -p 8000:8000 mtb-survival-model
```

## What the service is, and is not

It is **stateless**. No database, no session store, no logging of payloads,
nothing written after startup. Patient data exists only for the lifetime of a
request. That is not housekeeping: it turns the data protection question from
"we store patient data, here are our controls" into "we retain nothing", which
is true by construction rather than by policy.

It **never calls cBioPortal**. The caller sends payloads it already fetched
under the end user's own portal session. The service holds no credentials and
cannot be used to read a patient the user is not entitled to see. Giving it a
study and sample id to go and fetch would undo this, so the endpoint does not
accept them.

| endpoint | |
| --- | --- |
| `POST /predict` | the three payloads for one sample, plus optional `coverage` (which genes each profile tested, or that it was not profiled); returns score, percentile, attributions, or 422 with a reason if the sample has no mutation data |
| `GET /reference-km/{oncotree_code}` | out-of-fold KM curves by tertile, for the tab to draw |
| `GET /cancer-types` | codes with a reference cohort large enough to quote against |
| `GET /model-card` | training provenance and the disclaimer |
| `GET /health` | |

The percentile is the primary output. A raw Cox score means nothing on its own.

![Kaplan-Meier by risk tertile](figures/km_IDC.png)

## Limitations

- **Immortal time.** Patients had to survive to be sequenced and enrolled.
  `OS_MONTHS` is measured from the date of sequencing, confirmed both from the
  study's data dictionary and by reconstructing the interval from the age
  columns, so features and time origin coincide. Selection into the cohort is
  still conditioned on surviving to that point.
- **Single institution, single panel family.** Trained entirely on MSK-IMPACT.
  Transferring to another site's assay is not free: the overlapping gene set
  has to be checked and genes outside it set to missing, not zero. The
  machinery for that exists but has only been exercised on IMPACT panels.
  Hiding inputs at random in training, and the sequencing-period columns,
  removed most of the bias from missing data and small panels: a patient whose
  genes are cut to the smallest panel now looks 3.5 percentile points riskier
  on average (see [`report.md`](report.md)). On 11,935 MSK-CHORD patients not
  in MSK-MET, same hospital, the C-index is 0.716.
- **No treatment data.** This predicts prognosis under whatever care the MSK
  cohort received. It is not a treatment-effect model and must not be read as
  one.
- **Cancer type dominance.** A pan-cancer survival model largely learns the
  diagnosis. The ablation measures what the genomics adds on top: 0.039 of
  C-index (model 1.0.0).
- **Not prospectively validated.** Research use only, not for clinical
  decision-making. A model whose output informs treatment decisions is likely
  to fall under MDR, which is a question to settle before this is used for
  anything beyond research.

## Layout

```
src/download.py    fetch and extract the datahub tarball
src/load.py        parse flat files, verify column names, check the OS anchor
src/panels.py      gene panel membership, so untested genes are not wild type
src/genes.py       resolve old gene symbols to the portal's current ones
src/features.py    the one feature builder, used by training AND serving
src/masking.py     hide inputs at random during training
src/train.py       train, out-of-fold reference cohort, Breslow baseline
src/inference.py   single patient: score, percentile, attributions, KM
src/evaluate.py    figures and metrics
src/api.py         FastAPI
src/demo_patient.py  score a live patient end to end
src/validate_external.py  validation step 1: unseen MSK-CHORD patients
src/stress_test.py   validation step 2: the cost of each missing input
artifacts/         model, schema, reference cohort (committed)
```

## Licensing

Code is AGPL-3.0, consistent with cBioPortal and the rest of the project.

Two artefacts are derived from MSK-MET, which is published under ODbL v1.0, a
share-alike data licence, and are distributed under that licence instead. See
[`artifacts/DATA_LICENCE.md`](artifacts/DATA_LICENCE.md) for the split and the
required attribution.
