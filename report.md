# Overall survival prediction from cBioPortal data: results

Trained on MSK-MET (`msk_met_2021`), restricted to features that can be
retrieved for a single patient at the moment of sequencing. Seed 20261111,
80/20 split stratified by OncoTree code and event status, test split touched
once.

Numbers are for model 1.1.0, the one served, unless a section says otherwise.
The ablation and the hyperparameter search were run on model 1.0.0 and not
repeated; what changed between the two is under
[Model 1.1.0](#model-110-training-for-missing-inputs).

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
| Features | 739 |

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
| **Test C-index** | **0.7082** |
| Out-of-fold C-index | 0.7007 |
| Train C-index | 0.7375 |
| Time-dependent AUC, 12 months | 0.737 |
| Time-dependent AUC, 24 months | 0.748 |
| Time-dependent AUC, 60 months | 0.706 |
| Integrated Brier score | 0.188 |

The integrated Brier score compares against 0.25, which is what always
predicting 50% survival would score. The drop in AUC at 60 months reflects
thinning follow-up rather than a change in model behaviour: few patients are
still at risk that far out.

Model 1.0.0 scored 0.7126 on the test split and 0.7040 out of fold. Why 1.1.0
is slightly lower, and what it gains, is covered below.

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
| LUAD | 789 | 339 | 0.6844 |
| COAD | 445 | 165 | 0.6275 |
| IDC | 433 | 157 | 0.7407 |
| PRAD | 409 | 114 | 0.7664 |
| PAAD | 330 | 223 | 0.6116 |
| HGSOC | 190 | 72 | 0.5585 |
| BLCA | 181 | 58 | 0.6121 |
| UEC | 162 | 25 | 0.6852 |
| READ | 151 | 49 | 0.6469 |
| SKCM | 133 | 41 | 0.6357 |
| LUSC | 104 | 57 | 0.6958 |

Within-type performance ranges from 0.56 to 0.77 and averages well below the
pan-cancer 0.7082. High-grade serous ovarian at 0.5585 is barely better than
chance, and pancreatic at 0.6116 is weak. This is the honest view of what the
model does for an individual patient, and it is why the tab reports a
percentile against the patient's own cancer type rather than a pan-cancer
score.

## Three data findings that changed the model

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

## Model 1.1.0: training for missing inputs

Steps 1 and 2 of the validation plan, first run on model 1.0.0, found that a
missing input moved patients a long way, and in one direction. Model 1.1.0
changes three things in response.

- **Gene symbols** are resolved to the portal's current names before training
  (previous sections).
- **Inputs are hidden at random during training.** Each training patient gets
  one extra copy with at least one group of inputs hidden. Each group is hidden
  with probability 0.2: age, sex, sample type, TMB, MSI score, fraction of
  genome altered, all copy-number data, and genes cut to the IMPACT341 panel.
  Cancer type is never hidden. Early stopping and the out-of-fold reference
  split by patient, so a patient and their copy are never on both sides.
- **The saved model is the evaluated one.** 1.0.0 saved 327 trees but was
  evaluated on the first 277, the rest left over from early stopping. 1.1.0
  saves exactly the 299 trees it was evaluated on.

| | 1.0.0 | 1.1.0 |
| --- | ---: | ---: |
| Test C-index, all inputs present | 0.7126 | 0.7082 |
| Out-of-fold C-index | 0.7040 | 0.7007 |
| Unseen MSK-CHORD patients, C-index | 0.7167 | 0.7184 |
| Copy number marked missing: C-index change | -0.032 | -0.007 |
| Copy number marked missing: median percentile shift | 50 | 3 |
| Copy number marked missing: patients changing risk third | 67% | 10% |
| TMB missing: patients changing risk third | 47% | 10% |
| Genes cut to IMPACT341, panel known: average percentile shift | +24.5 | +12.6 |
| Trees saved / evaluated | 327 / 277 | 299 / 299 |

The trade is 0.004 of test C-index with every input present, for a model whose
output moves far less when an input is missing. On unseen MSK-CHORD patients,
where inputs are not always complete, it does slightly better. The MSK-CHORD
row uses the portal's gene names for both models. 1.1.0 is the served model.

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
| **C-index** | **0.7184** (95% CI 0.7107 to 0.7254) | **0.7082** |
| Time-dependent AUC, 12 / 24 / 60 months | 0.749 / 0.754 / 0.708 | 0.737 / 0.748 / 0.706 |
| Integrated Brier score | 0.185 | 0.188 |

Both columns come from the same code, each with its own cohort's censoring.

Pan-cancer, the model holds up. That comparison is weaker than it looks:
MSK-CHORD has five cancer types where MSK-MET has fifty, and part of any
pan-cancer C-index is ranking cancer types against each other. Within a type is
the fairer view:

| OncoTree | n | deaths | MSK-CHORD | MSK-MET test |
| --- | ---: | ---: | ---: | ---: |
| LUAD | 2,215 | 713 | 0.7045 | 0.6844 |
| IDC | 1,474 | 323 | 0.7194 | 0.7407 |
| COAD | 1,346 | 348 | 0.6228 | 0.6275 |
| PRAD | 1,334 | 230 | 0.7533 | 0.7664 |
| PAAD | 1,276 | 726 | 0.6354 | 0.6116 |
| READ | 624 | 112 | 0.6857 | 0.6469 |
| LUSC | 348 | 157 | 0.5959 | 0.6958 |

Five of seven types are within 0.02 of their MSK-MET value or better. IDC drops
by 0.02. LUSC drops by 0.10, the largest fall, as it did with model 1.0.0; with
348 patients it needs a closer look before reading much into it.

**22% of unseen patients have a cancer type the model does not know.** These
are mostly unspecified codes that fewer than 50 MSK-MET training patients
carried, so the model groups them as OTHER and ranks them against the whole
pan-cancer reference:

| OncoTree | n | C-index |
| --- | ---: | ---: |
| BRCA (breast, not otherwise specified) | 942 | 0.6413 |
| NSCLC (lung, not otherwise specified) | 476 | 0.5744 |
| BRCNOS | 205 | 0.6086 |
| BRCANOS | 126 | 0.6539 |
| MACR (mucinous colorectal) | 108 | 0.5431 |

This is the clearest case for the applicability check in the design: a patient
coded NSCLC should either be mapped to a type the model knows or be told the
model does not apply.

**Age today is no better than no age.** Every unseen patient's age comes from
`CURRENT_AGE_DEID`. Hiding age entirely gives 0.7218 against 0.7184 with it.
The substitute adds nothing to the ranking.

**The ranking transfers; the survival curves run pessimistic.** The tab places a
patient in a third of their own cancer type and shows that third's observed
survival in MSK-MET. In all 9 types with their own reference, MSK-CHORD's
thirds keep their order at 24 months. But MSK-CHORD patients mostly do better
than the curve they are shown: in 22 of 27 thirds, observed 24-month survival
is above the MSK-MET reference, for example 45% against 40% in LUAD's high third
and 90% against 80% in READ's low third. Fewer patients land in the high third,
too: 15% to 30% in seven of nine types, against a third by construction in
MSK-MET. The reference curves describe MSK care from 2014 to 2021, and later
patients do better.

As a consistency check, the overlapping patients were scored from their
MSK-CHORD records too. The 10,325 from our training split reach 0.7107, against
0.7375 for the training split scored from MSK-MET records; the other 2,690
(mostly MSK-MET's test split, plus patients it excluded for zero follow-up)
reach 0.6969. Same people, different record: in some cases a different sample,
age today instead of age at sequencing, and a five-type case mix. The gap is a
rough measure of how much the record alone moves the number, and it shows the
in-sample advantage does not carry over to a re-recorded patient.

## What a missing input costs

The served model on the 4,913 test-split patients, with inputs taken away before
the row is built, the way a portal study lacking them would present. "Within
type" is the mean C-index over the 11 cancer types with at least 100 test
patients. The last three columns describe what the tab shows: how far the median
patient's percentile moves, the average signed move (positive means the patient
looks riskier), and how many patients land in a different risk third.

| Input taken away | C-index | change | within type | change | median shift | average shift | change risk third |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0.7082 | | 0.6604 | | 0 | 0 | 0% |
| age | 0.7027 | -0.0055 | 0.6505 | -0.0099 | 3 | -2.9 | 14% |
| sex | 0.7072 | -0.0010 | 0.6591 | -0.0013 | 1 | -1.2 | 6% |
| sample type | 0.7016 | -0.0066 | 0.6457 | -0.0147 | 11 | +1.2 | 32% |
| cancer type (scored as OTHER) | 0.6662 | -0.0420 | 0.6479 | -0.0125 | 11 | +9.3 | 36% |
| TMB | 0.7037 | -0.0045 | 0.6545 | -0.0059 | 2 | 0.0 | 10% |
| MSI score | 0.7077 | -0.0005 | 0.6613 | +0.0009 | 5 | +2.6 | 15% |
| fraction of genome altered | 0.7091 | +0.0009 | 0.6624 | +0.0020 | 3 | +0.5 | 10% |
| MSI score and FGA | 0.7063 | -0.0019 | 0.6615 | +0.0011 | 8 | +3.9 | 24% |
| TMB, MSI score and FGA | 0.7016 | -0.0066 | 0.6540 | -0.0064 | 9 | +4.6 | 28% |
| copy number, read as none found (today) | 0.7028 | -0.0054 | 0.6529 | -0.0075 | 0 | -2.4 | 7% |
| copy number, marked missing (proposed) | 0.7014 | -0.0068 | 0.6517 | -0.0087 | 3 | -0.4 | 10% |
| genes cut to IMPACT341, panel known | 0.6998 | -0.0084 | 0.6537 | -0.0067 | 10 | +12.6 | 34% |
| genes cut to IMPACT341, panel unknown (today) | 0.7008 | -0.0074 | 0.6543 | -0.0061 | 0 | -3.2 | 11% |

Four things follow.

**Most of the bias from missing inputs is gone.** With model 1.0.0 a missing TMB
moved the median patient 19 percentile points, changed the risk third of 47% of
patients and made them look 21 points less risky on average. With 1.1.0 it is 2
points, 10% and no average shift. Every single clinical input other than cancer
type now moves patients less than 5 points on average.

**Marking copy-number data as missing is now safe.** It costs about the same as
reading it as "none found" (-0.0068 against -0.0054, 10% against 7% changing
third) and, unlike that, it does not claim a result nobody measured. With model
1.0.0 it cost -0.032 and moved patients 50 points. The tab can now report
missing copy-number data as missing.

**The panel is not solved.** Cutting genes to IMPACT341 with the panel known
still makes patients look 12.6 points riskier on average and changes the third
of 34%, against -3.2 and 11% if the panel is left unknown. That is half of model
1.0.0's effect (+24.5, 54%), but it is still a bias. The cause is in the
outcomes, not the coding. The panel a patient was sequenced on is tied to how
they fared:

| Panel | training patients | deaths | 24-month survival |
| --- | ---: | ---: | ---: |
| IMPACT341 | 1,400 | 70.9% | 0.449 |
| IMPACT410 | 4,924 | 54.4% | 0.588 |
| IMPACT468 | 13,324 | 33.1% | 0.659 |

IMPACT341 patients were sequenced earliest and did worst, so the pattern of
untested genes still points to an earlier period, and the model still uses it.
Reading each sample's panel from the portal is right in principle, but for this
model it should wait until this effect is smaller. The next thing to try is
hiding the small panel more often during training.

**Sample type and cancer type are the inputs that matter.** A missing sample
type changes the risk third of 32% of patients, but the average shift is +1.2:
that is information lost, not a bias. An unknown cancer type costs 0.042 of
C-index and pushes patients 9 points up. Training cannot fix either. Cancer type
is never hidden by design, and both are basic clinical facts that a study
without them should not be scored on.

With every input present the served model scores 0.7082, the same as at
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
versions, but not across vendors. Within those versions, the panel a patient was
sequenced on still shifts their risk (see "What a missing input costs").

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
