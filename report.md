# Overall survival prediction from cBioPortal data: results

Trained on MSK-MET (`msk_met_2021`), restricted to features that can be
retrieved for a single patient at the moment of sequencing. Seed 20261111,
80/20 split stratified by OncoTree code and event status, test split touched
once.

Numbers are for model 1.2.0, the one served, unless a section says otherwise.
They are "as served": every patient scored as sequenced in the current period,
which is how the portal's patients are scored. The ablation and the
hyperparameter search were run on model 1.0.0 and not repeated. What changed
since 1.0.0 is under
[Models 1.1.0 and 1.2.0](#models-110-and-120-training-for-missing-inputs-and-small-panels).

## Cohort

| | |
| --- | --- |
| Patients in the study | 25,775 |
| Dropped, `OS_MONTHS` missing | 116 |
| Dropped, `OS_MONTHS` at or below zero | 1,098 |
| Used | 24,561 |
| Train / test | 19,648 / 4,913 |
| Events (deaths) | 8,077 train, 2,018 test (41%) |
| Median follow-up | 17.4 months, maximum 80.9 |
| Features | 741 |

Every patient had exactly one sample, so the one-sample-per-patient rule
dropped nobody. The 1,098 patients with non-positive survival time were
sequenced at or after their last recorded contact; Cox cannot encode a
zero-length interval, so they go before the split rather than after.

**The survival clock starts at sequencing.** The study's data dictionary says
"Overall survival in months since date of sequencing", and reconstructing the
interval independently from `AGE_AT_SEQUENCING` against `AGE_AT_DEATH` or
`AGE_AT_LAST_CONTACT` agrees for 95.6% of patients within one month, median
difference 0.04 months. Features and time origin therefore coincide, which is
the condition under which this task is well posed at all.

## Headline result

| | |
| --- | --- |
| **Test C-index** | **0.7054** |
| Out-of-fold C-index | 0.6953 |
| Train C-index | 0.7325 |
| Time-dependent AUC, 12 months | 0.734 |
| Time-dependent AUC, 24 months | 0.747 |
| Time-dependent AUC, 60 months | 0.734 |
| Integrated Brier score | 0.183 |
| Test C-index, recorded period | 0.7113 |
| Out-of-fold C-index, recorded period | 0.7020 |

The integrated Brier score compares against 0.25, which is what always
predicting 50% survival would score. The 60-month AUC rests on few patients:
not many are still at risk that far out.

The last two rows score each patient with their actual sequencing period
instead. Models before 1.2.0 effectively did that, through the pattern of
untested genes, so those rows are the like-for-like comparison with 1.0.0's
0.7126 on the test split and 0.7040 out of fold. Why the as-served figures are
lower, and what that buys, is covered below.

## The ablation (model 1.0.0)

This is the result worth arguing about. It was run on model 1.0.0 and not
repeated. `ablation.py` trains without hiding inputs, so its full arm is no
longer the served model. The point of the ablation is what each group of
inputs carries, which should not depend much on how the model is fitted, but it
has not been re-measured.

| arm | features | C-index | 24-month AUC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Clinical only (age, sex, cancer type, sample type) | 57 | 0.6733 | 0.714 | 0.1933 |
| Genomic only (mutations, CNA, TMB, MSI, FGA) | 695 | 0.6755 | 0.706 | 0.2184 |
| **Full model (served as 1.0.0)** | **752** | **0.7126** | **0.752** | **0.1985** |
| Full + metastasis count (never served) | 753 | 0.7379 | 0.785 | 0.1838 |

| | |
| --- | ---: |
| Genomics on top of clinical | **+0.0393** |
| Clinical on top of genomic | +0.0371 |
| Metastasis count on top of full | +0.0253 |

Three things follow.

**Genomics is not decoration.** 695 genomic features add 0.039 C-index over
knowing age, sex, cancer type and sample type. That is a modest but real
contribution, and it is the number to quote when someone asks whether the
sequencing adds anything over the diagnosis.

**The two halves are roughly interchangeable in strength.** Genomic alone
(0.6755) performs about as well as clinical alone (0.6733), and each adds
roughly 0.037 to the other. The common objection that a pan-cancer model only
learns the diagnosis turns out to be half the story: the diagnosis is worth
about as much as the entire gene panel, not more.

**One excluded feature is worth two thirds of the whole gene panel.**
Metastasis count, a single column, adds 0.0253. The 695 genomic features add
0.0393. That single column is why the published figure is higher than ours, and
it is unavailable for a newly sequenced patient because it counts metastatic
sites accumulated across the entire disease course. A model using it would
score better and tell an oncologist less.

## Comparison with the published result

[Mestrallet, *Onco* 2025](https://doi.org/10.3390/onco5010008) reports a
C-index of 0.76 on a Random Survival Forest, and 74% accuracy for binary
overall survival status.

Our 0.71 is lower, by construction, for reasons that are both deliberate:

1. The 0.76 was measured on `msk_met_2021` merged with `msk_ch_2020`
   (n = 16,603) **with treatment as a feature**. Treatment is not knowable when
   a new patient is sequenced.
2. Its strongest single predictor is metastasis count, which we exclude as
   future information. Our arm 4 measures what that exclusion costs: 0.0253.

The 74% accuracy figure is not comparable to a C-index at all. It is binary
classification of living against deceased, which discards censoring: a patient
alive at three months of follow-up carries the same label as one alive at eight
years.

Adding back the one feature we can measure takes model 1.0.0 to 0.7379, which closes
roughly half the gap to 0.76. The remainder is plausibly treatment data and
model family. We have not tried to close it, because a model that needs
treatment history cannot score a patient at the point where the decision is
actually made.

## Per cancer type

Pan-cancer concordance is partly the model ranking cancer types against each
other. Within a single type that advantage disappears. Full model, test split,
types with at least 100 test patients:

| OncoTree | n | events | C-index |
| --- | ---: | ---: | ---: |
| LUAD | 789 | 339 | 0.6815 |
| COAD | 445 | 165 | 0.6217 |
| IDC | 433 | 157 | 0.7282 |
| PRAD | 409 | 114 | 0.7653 |
| PAAD | 330 | 223 | 0.6111 |
| HGSOC | 190 | 72 | 0.5531 |
| BLCA | 181 | 58 | 0.6071 |
| UEC | 162 | 25 | 0.6863 |
| READ | 151 | 49 | 0.6277 |
| SKCM | 133 | 41 | 0.6393 |
| LUSC | 104 | 57 | 0.7028 |

Within-type performance ranges from 0.55 to 0.77 and averages well below the
pan-cancer 0.7054. High-grade serous ovarian at 0.5531 is barely better than
chance, and pancreatic at 0.6111 is weak. This is the honest view of what the
model does for an individual patient, and it is why the tab reports a
percentile against the patient's own cancer type rather than a pan-cancer
score.

## Four data findings that changed the model

**Off-panel genes are untested, not wild type.** MSK-MET mixes three IMPACT
panel versions (IMPACT468 68.3%, IMPACT410 24.7%, IMPACT341 7.0%, strictly
nested). A gene not on the panel a given sample was sequenced with was never
looked at, so coding it zero asserts a negative result nobody measured. Those
cells are NaN, which is 4.3% of all gene cells. Panel definitions are not in
the study tarball and are fetched from the cBioPortal API and cached.

**MSI and TMB are complete in this cohort.** The specification assumed
meaningful missingness and provided for `_missing` indicator columns. In
MSK-MET both are 100% present, so model 1.0.0 never saw a missing MSI or TMB,
and its behaviour when a served study lacked one was XGBoost's default branch
rather than evidence. Model 1.1.0 is trained with them hidden at random (below).
The response still reports which inputs were absent, so this stays visible.

**Gene symbols in the study files are partly out of date.** MSK-MET records
some genes under old HGNC symbols and mixes old and new names for the same gene:
2,481 mutations as KMT2D and 681 as MLL2. The portal's API returns only current
symbols, and the panel definitions use them too. In model 1.0.0, 38 gene columns
carried an old symbol that matched no panel, so they were empty for every
patient and mutations recorded under those names were ignored. That was 5.5% of
gene columns and most of the NaN share then quoted (9.35%). Symbols are now
resolved through the portal's gene table before training (`src/genes.py`), so
training sees the names serving sees.

**The panel marks the period.** Patients on the older panels were sequenced
earlier and fared much worse (table under "What a missing input costs"). A
model that can see which genes were untested can see the period, and models
1.0.0 and 1.1.0 used it. Model 1.2.0 records the period in columns of its own
and scores every served patient in the current one (next section).

## Hyperparameter search, and why nothing changed (model 1.0.0)

Run on model 1.0.0 and not repeated. 120 random configurations plus the
incumbent, each scored by 5-fold
out-of-fold C-index on the training split alone. The test split was read once,
at the end, for the defaults and the winner only.

| | OOF C-index | depth | lr | subsample | colsample | min_child_weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| trial 82 (best) | 0.7062 +/- 0.0078 | 8 | 0.026 | 0.62 | 0.44 | 1 |
| trial 9 | 0.7055 +/- 0.0097 | 6 | 0.027 | 0.83 | 0.68 | 5 |
| trial 47 | 0.7054 +/- 0.0085 | 5 | 0.022 | 0.88 | 0.56 | 1 |
| **defaults (shipped)** | **0.7039 +/- 0.0083** | 4 | 0.050 | 0.80 | 0.80 | 10 |

Across all 121 trials: best 0.7062, median 0.7019, worst 0.6926. Nineteen beat
the defaults.

**The defaults were kept.** The winner's margin is +0.0022, which is smaller
than the +/-0.0078 spread between its own folds, so the ranking is not stable
enough to call it a better model. The test split agrees that nothing much is
there: 0.7126 for the defaults against 0.7136 for the winner, a gain of
+0.0010 on 4,913 patients.

This is worth stating plainly because it is the useful finding. The entire
hyperparameter space is worth about a fifth of what adding genomic features to
clinical ones was worth (+0.0393), and less than a tenth of what the single
metastasis-count column was worth (+0.0253). On this cohort the model is
limited by what it is allowed to know about the patient, not by how it is
fitted. Tuning harder is not the lever.

## Models 1.1.0 and 1.2.0: training for missing inputs and small panels

Steps 1 and 2 of the validation plan, first run on model 1.0.0, found that a
missing input moved patients a long way, and in one direction. Two rounds of
changes followed.

**1.1.0** changed three things:
- **Gene symbols** are resolved to the portal's current names before training
  (previous sections).
- **Inputs are hidden at random during training.** Each training patient gets
  one extra copy with at least one group of inputs hidden: age, sex, sample
  type, TMB, MSI score, fraction of genome altered, all copy-number data, or
  genes cut to the IMPACT341 panel. Cancer type is never hidden. Early stopping
  and the out-of-fold reference split by patient, so a patient and their copy
  are never on both sides.
- **The saved model is the evaluated one.** 1.0.0 saved 327 trees but was
  evaluated on the first 277, the rest left over from early stopping.

That removed most of the bias from missing inputs, but a patient whose genes
were cut to IMPACT341 still looked 12.6 percentile points riskier. The cause
is the period: patients on the older panels were sequenced earlier and fared
worse, and the pattern of untested genes gives the panel away.

**1.2.0** adds two things:
- **Sequencing-period columns.** Two columns mark a training patient sequenced
  on IMPACT341 or IMPACT410. They give the earlier period's worse outcomes a
  place of their own instead of the gene pattern. Serving never fills them, so
  every served patient is scored as sequenced in the current period, the one a
  new patient is in. The reference cohort behind the percentiles is scored the
  same way, so a percentile still compares like with like, and the period
  columns are left out of the attributions the tab shows.
- **The small panel is hidden more often**: at 0.5 instead of 0.2.

### How 1.2.0 was chosen

Five candidates, judged by a rule fixed before any of them was run. It uses no
outcome from the test split:

1. Cutting genes to IMPACT341, with the panel known, moves patients less than 5
   percentile points on average. This is computed from scores alone.
2. The out-of-fold C-index from training, with each patient's recorded period,
   is no more than 0.003 below 1.1.0's 0.7007. Models before 1.2.0 saw the
   period through the gene pattern, so this is the like-for-like figure.

| Candidate | average shift, genes cut to IMPACT341 | patients changing risk third | out-of-fold C-index | meets the rule |
| --- | ---: | ---: | ---: | --- |
| 1.1.0 (every group at 0.2) | +12.6 | 34% | 0.7007 | no |
| small panel at 0.5 | +8.5 | 23% | 0.6993 | no |
| small panel at 1.0 | +5.7 | 15% | 0.6986 | no |
| period columns | +6.1 | 17% | 0.7020 | no |
| **period columns, small panel at 0.5** | **+3.5** | **10%** | **0.7020** | **yes** |

Hiding the small panel more often only dilutes the pattern, because the 1,400
patients really sequenced on IMPACT341 still fared badly, and at 1.0 it made
other missing inputs worse: every masked copy then had its genes cut, so the
model never saw, for example, a missing age on a full panel (missing age moved
patients 7.4 points on average, against 2.9). The period columns attack the
cause, and the extra masking stops the model reading the period from the gene
pattern as well. Retraining 1.2.0 with `make train` reproduces the candidate's
model file byte for byte.

### 1.0.0 to 1.2.0

| | 1.0.0 | 1.1.0 | 1.2.0 |
| --- | ---: | ---: | ---: |
| Test C-index, as served | 0.7126 | 0.7082 | 0.7054 |
| Test C-index, recorded period | 0.7126 | 0.7082 | 0.7113 |
| Out-of-fold C-index, as served | 0.7040 | 0.7007 | 0.6953 |
| Out-of-fold C-index, recorded period | 0.7040 | 0.7007 | 0.7020 |
| Unseen MSK-CHORD patients, C-index | 0.7167 | 0.7184 | 0.7160 |
| Copy number marked missing: median percentile shift | 50 | 3 | 2 |
| Copy number marked missing: patients changing risk third | 67% | 10% | 11% |
| TMB missing: patients changing risk third | 47% | 10% | 10% |
| Genes cut to IMPACT341, panel known: average percentile shift | +24.5 | +12.6 | +3.5 |
| Genes cut to IMPACT341, panel known: patients changing risk third | 54% | 34% | 10% |
| Trees saved / evaluated | 327 / 277 | 299 / 299 | 312 / 312 |

Models before 1.2.0 have no period columns, so both of their rows are the same.
As served, 1.2.0 ranks MSK-MET's test patients a little less well, because it
no longer uses the period for the 32% sequenced on the older panels, which is
information no new patient carries. With the period recorded it is the best of
the three. On unseen MSK-CHORD patients, nearly all on current panels, it
scores 0.7160 against 0.7184, inside the confidence interval (0.7082 to
0.7228). In exchange, neither a missing input nor a small panel moves a
patient's percentile much any more. The MSK-CHORD row uses the portal's gene
names for every model. 1.2.0 is the served model.

## Outside MSK-MET: unseen patients from MSK-CHORD

`msk_chord_2024` is the study the demo portal hosts. 13,015 of its 24,950
patients are also in MSK-MET, 10,325 of them in our training split, so all
13,015 were removed. The remaining 11,935 are new to this project. It is the
same hospital and the same panel family, so this is the best case for transfer,
not the general one. Its overall survival runs from the first sequenced sample,
the same clock as ours, and follow-up is cut at 80.9 months, the longest in
MSK-MET.

Patients are scored the way the Prognosis tab scores them: the flat files are
reshaped into the payloads the tab sends and passed through the serving path,
aliases and caveats included. Gene symbols are resolved to the portal's current
names, as the tab receives them; for model 1.0.0, keeping the study file's names
instead gave 0.7173 against 0.7167, so the naming difference costs little.
`FRACTION_GENOME_ALTERED`, which cBioPortal computes from the segment file at
import, is recomputed with the same 0.2 threshold. On MSK-MET that reproduces
the study's own FGA column to within 0.001 for 99.5% of samples.

| | MSK-CHORD, unseen | MSK-MET test split |
| --- | ---: | ---: |
| Patients | 11,935 | 4,913 |
| Deaths | 4,058 | 2,018 |
| **C-index** | **0.7160** (95% CI 0.7082 to 0.7228) | **0.7054** |
| Time-dependent AUC, 12 / 24 / 60 months | 0.746 / 0.752 / 0.714 | 0.734 / 0.747 / 0.734 |
| Integrated Brier score | 0.186 | 0.183 |

Both columns come from the same code, each with its own cohort's censoring, and
both score patients as served.

Pan-cancer, the model holds up. That comparison is weaker than it looks:
MSK-CHORD has five cancer types where MSK-MET has fifty, and part of any
pan-cancer C-index is ranking cancer types against each other. Within a type is
the fairer view:

| OncoTree | n | deaths | MSK-CHORD | MSK-MET test |
| --- | ---: | ---: | ---: | ---: |
| LUAD | 2,215 | 713 | 0.7059 | 0.6815 |
| IDC | 1,474 | 323 | 0.7133 | 0.7282 |
| COAD | 1,346 | 348 | 0.6160 | 0.6217 |
| PRAD | 1,334 | 230 | 0.7540 | 0.7653 |
| PAAD | 1,276 | 726 | 0.6396 | 0.6111 |
| READ | 624 | 112 | 0.6703 | 0.6277 |
| LUSC | 348 | 157 | 0.5840 | 0.7028 |

Six of seven types are within 0.02 of their MSK-MET value or better. LUSC drops
by 0.12, as it has for every model; with 348 patients it needs a closer look
before reading much into it.

**22% of unseen patients have a cancer type the model does not know.** These
are mostly unspecified codes that fewer than 50 MSK-MET training patients
carried, so the model groups them as OTHER and ranks them against the whole
pan-cancer reference:

| OncoTree | n | C-index |
| --- | ---: | ---: |
| BRCA (breast, not otherwise specified) | 942 | 0.6336 |
| NSCLC (lung, not otherwise specified) | 476 | 0.5711 |
| BRCNOS | 205 | 0.6099 |
| BRCANOS | 126 | 0.6529 |
| MACR (mucinous colorectal) | 108 | 0.5227 |

This is the clearest case for the applicability check in the design: a patient
coded NSCLC should either be mapped to a type the model knows or be told the
model does not apply.

**Age today is no better than no age.** Every unseen patient's age comes from
`CURRENT_AGE_DEID`. Hiding age entirely gives 0.7186 against 0.7160 with it.
The substitute adds nothing to the ranking.

**The ranking transfers; the survival curves run pessimistic.** The tab places a
patient in a third of their own cancer type and shows that third's observed
survival in MSK-MET. In all 9 types with their own reference, MSK-CHORD's
thirds keep their order at 24 months. But MSK-CHORD patients mostly do better
than the curve they are shown: in 24 of 27 thirds, observed 24-month survival
is above the MSK-MET reference, for example 47% against 41% in LUAD's high third
and 89% against 80% in READ's low third. Fewer patients than a third land in
the high third in six of nine types (20% to 31%). The reference curves describe
MSK care from 2014 to 2021, and later patients do better.

As a consistency check, the overlapping patients were scored from their
MSK-CHORD records too. The 10,325 from our training split reach 0.7071, against
0.7325 for the training split scored from MSK-MET records; the other 2,690
(mostly MSK-MET's test split, plus patients it excluded for zero follow-up)
reach 0.6956. Same people, different record: in some cases a different sample,
age today instead of age at sequencing, and a five-type case mix. The gap is a
rough measure of how much the record alone moves the number, and it shows the
in-sample advantage does not carry over to a re-recorded patient.

## What a missing input costs

The served model on the 4,913 test-split patients, scored as served, with inputs
taken away before the row is built, the way a portal study lacking them would
present. "Within type" is the mean C-index over the 11 cancer types with at
least 100 test patients. The last three columns describe what the tab shows:
how far the median patient's percentile moves, the average signed move
(positive means the patient looks riskier), and how many patients land in a
different risk third.

| Input taken away | C-index | change | within type | change | median shift | average shift | change risk third |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.7054 | | 0.6567 | | 0 | 0 | 0% |
| age | 0.6992 | -0.0062 | 0.6464 | -0.0103 | 3 | -3.7 | 16% |
| sex | 0.7044 | -0.0010 | 0.6567 | 0.0000 | 2 | -1.2 | 8% |
| sample type | 0.6964 | -0.0090 | 0.6388 | -0.0179 | 12 | +1.1 | 34% |
| cancer type (scored as OTHER) | 0.6552 | -0.0502 | 0.6422 | -0.0145 | 12 | +9.8 | 38% |
| TMB | 0.7017 | -0.0037 | 0.6513 | -0.0054 | 2 | +1.3 | 10% |
| MSI score | 0.7042 | -0.0012 | 0.6567 | 0.0000 | 5 | +2.4 | 16% |
| fraction of genome altered | 0.7052 | -0.0002 | 0.6565 | -0.0002 | 3 | +1.1 | 11% |
| MSI score and FGA | 0.7022 | -0.0032 | 0.6555 | -0.0012 | 8 | +3.8 | 23% |
| TMB, MSI score and FGA | 0.6972 | -0.0082 | 0.6481 | -0.0086 | 9 | +5.2 | 29% |
| copy number, read as none found (today) | 0.6991 | -0.0063 | 0.6485 | -0.0082 | 0 | -2.4 | 7% |
| copy number, marked missing (proposed) | 0.6974 | -0.0080 | 0.6484 | -0.0083 | 2 | -0.4 | 11% |
| genes cut to IMPACT341, panel known | 0.7019 | -0.0035 | 0.6553 | -0.0014 | 2 | +3.5 | 10% |
| genes cut to IMPACT341, panel unknown (today) | 0.7022 | -0.0032 | 0.6567 | 0.0000 | 0 | -1.2 | 5% |

Four things follow.

**Most of the bias from missing inputs is gone.** With model 1.0.0 a missing TMB
moved the median patient 19 percentile points, changed the risk third of 47% of
patients and made them look 21 points less risky on average. With 1.2.0 it is 2
points, 10% and +1.3. Every single input other than cancer type now moves
patients less than 4 points on average.

**Marking copy-number data as missing is safe.** It costs about the same as
reading it as "none found" (-0.0080 against -0.0063, 11% against 7% changing
third) and, unlike that, it does not claim a result nobody measured. With model
1.0.0 it cost -0.032 and moved patients 50 points. The tab can report missing
copy-number data as missing.

**A small panel no longer reads as an earlier period.** Cutting genes to
IMPACT341 with the panel known moves patients 3.5 points on average and changes
the third of 10%, close to leaving the panel unknown (-1.2, 5%). With model
1.0.0 it was +24.5 and 54%. The reason it was ever large is in
the outcomes, not the coding:

| Panel | training patients | deaths | 24-month survival |
| --- | ---: | ---: | ---: |
| IMPACT341 | 1,400 | 70.9% | 0.449 |
| IMPACT410 | 4,924 | 54.4% | 0.588 |
| IMPACT468 | 13,324 | 33.1% | 0.659 |

Reading each sample's panel from the portal, so that untested genes are marked
as untested for any panel the portal knows, can go ahead.

**Sample type and cancer type are the inputs that matter.** A missing sample
type changes the risk third of 34% of patients, but the average shift is +1.1:
that is information lost, not a bias. An unknown cancer type costs 0.050 of
C-index and pushes patients 10 points up. Training cannot fix either. Cancer
type is never hidden by design, and both are basic clinical facts that a study
without them should not be scored on.

With every input present the served model scores 0.7054, the same as at
training. 1.0.0's served model scored 0.7130 against the 0.7126 it was evaluated
at, because of the extra trees.

## Limitations

**Immortal time.** Patients had to survive long enough to be sequenced and
enrolled. The time origin is sequencing, so features and clock coincide, but
entry into the cohort is still conditioned on surviving to that point. The
model therefore describes prognosis among patients who reached sequencing, not
among all patients with the diagnosis.

**Single institution, single panel family.** Trained entirely on MSK-IMPACT.
Panel gene coverage and germline filtering differ across commercial and
institutional assays. Transferring to another site's panel requires checking
the overlapping gene set and setting genes outside it to missing rather than
zero. The machinery for that exists and is exercised across the three IMPACT
versions, but not across vendors. Within those versions, every served patient
is scored as sequenced in the current period, and a patient on the smallest
panel moves 3.5 percentile points on average (see "What a missing input
costs"). A panel from another vendor has not been tested at all.

**No treatment data.** The model predicts prognosis under whatever care the MSK
cohort received between roughly 2014 and 2021. It is not a treatment-effect
model and must not be read as one. It cannot answer "will this therapy help".

**Cancer-type dominance, quantified above.** Clinical features alone reach
0.6733. The genomics adds 0.0393 on top (model 1.0.0). Anyone expecting the
sequencing to dominate the prediction should look at that number first.

**Cohort selection.** MSK-MET is a metastatic-tropism cohort. `SAMPLE_TYPE`
distinguishes which site was biopsied, not whether the patient has metastatic
disease, and generalisation to newly diagnosed localised disease is outside
what this cohort can support.

**Not prospectively validated.** Research use only, not for clinical
decision-making. A model whose output informs treatment decisions is likely to
fall under MDR, a question that needs settling before any use beyond research.

## Reproducing

```bash
make setup
make train              # a few minutes; --mask-rate 0 trains without hidden inputs
make ablation           # ~15 minutes, all four arms, trained without hidden inputs
make validate-external  # MSK-CHORD and the MSK-MET test split, same metrics;
                        # downloads MSK-CHORD if EXTERNAL_DIR is not set
make stress-test        # under a minute
make test
```

Seed, split and hyperparameters are recorded in `artifacts/model_card.json`;
the ablation writes `artifacts/ablation.json`, the MSK-CHORD check
`artifacts/external_validation.json` and the stress test
`artifacts/stress_test.json`.
