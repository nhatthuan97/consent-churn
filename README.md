# Who Leaves Matters More Than How Many

Code and results for the paper **"Who Leaves Matters More Than How Many: The
Utility Cost of Revocable Patient Consent in Cross-Silo Federated Learning"**
(Nhan & Poudel, manuscript in preparation).

## Citing

Not yet published; no venue is named until a decision. Cite as:

```bibtex
@misc{nhan2026wholeaves,
  author = {Nhan, Thuan and Poudel, Khem},
  title  = {Who Leaves Matters More Than How Many: The Utility Cost of
            Revocable Patient Consent in Cross-Silo Federated Learning},
  year   = {2026},
  note   = {Manuscript in preparation},
  howpublished = {\url{https://github.com/nhatthuan97/consent-churn}}
}
```

`references.bib` holds the works this study builds on, each verified against the
publisher of record rather than reconstructed from memory. `CITATION.cff` carries
the same metadata in machine-readable form.

Code and results are released under the MIT License (see `LICENSE`). The
dataset is the UCI Diabetes 130-US hospitals cohort and is governed by the UCI
repository's own terms; it is not redistributed here and downloads on first run.

## What this measures

A growing literature adds blockchain consent layers to federated healthcare
ML so patients can revoke participation at any time — but nobody has measured
what that costs in model utility. We quantify it on 30-day readmission
prediction (UCI Diabetes 130-US-hospitals, ~102k real encounters, K=3 silos,
**30 seeds**), decomposing "consent churn" into three physically distinct
regimes:

| Regime (70% churn / max stress) | ΔAUROC (sd) |
|---|---|
| Transient (withdraw, later rejoin) | 0.000 (0.005) — free |
| Permanent, random | −0.007 (0.006) |
| Permanent, biased (positives leave first) | −0.018 (0.017) — ~2.5× |
| Whole-silo exit, positive-heavy (α=0.1) | **−0.053** (0.045) |
| Whole-silo exit, positive-light (α=0.1) | −0.001 (0.018) |
| Count-matched random control (same headcount) | −0.015 (0.028) |

**Headline.** Removing an entire positive-heavy silo costs −0.053 AUROC, while
removing the *same number* of patients drawn at random costs −0.015 — **3.6×
less**. The damage is carried by *who* leaves, not *how many*.

The two conditions share a seed, so they share a partition and remove an
identical number of patients: they are paired observations, and the contrast is
tested per seed rather than read off two marginal means.

| Isolation test (α=0.1, logreg) | |
|---|---|
| Paired difference | **−0.038** (sd 0.046, n=30) |
| 95% CI | [−0.055, −0.021] — excludes zero |
| Paired t-test | t = −4.49, **p = 1.1 × 10⁻⁴** |
| Wilcoxon signed-rank | **p = 6.3 × 10⁻⁵** |
| Seeds in the predicted direction | 23/30 |

The effect also holds at milder skew (α=0.5: paired difference −0.008,
p = 0.0075) and under the higher-capacity client (MLP, α=0.1: −0.031,
p = 2.0 × 10⁻⁴), so it is not an artifact of one skew level or one model class.

**Why 30 seeds.** The paired standard deviation here is roughly 0.046 — several
times the effect itself. At the 5 seeds used in an earlier draft the same
comparison gave p = 0.43 with only 3/5 seeds in the predicted direction: the
result was real but untestable. The grid costs about nine minutes, so there is
no reason to run it underpowered. `paired_tests()` in
`mlp_amplification_study.py` computes these statistics as part of the run.

**Model independence.** Rerunning the entire grid with a higher-capacity MLP
client on identical partitions and schedules reproduces every delta: tested as
a per-seed paired contrast, the MLP and logistic-regression deltas agree to
within 0.005 AUROC in all 18 conditions (every 95% CI inside ±0.015; the
largest difference is transient churn at 70%, where the MLP loses 0.004 more).
The cost structure is model-independent.

**A caveat worth stating.** At α=0.1 with K=3 the Dirichlet partition is
genuinely extreme: in 8 of 30 seeds the positive-heavy silo holds more than 80%
of the training set, so its departure removes most of the data. This is a real
property of severe skew rather than a bug, but it inflates variance, and it is
why the paired test matters. Restricting to seeds where the exiting silo holds
at most half the training data leaves the conclusion intact (n=21, paired
difference −0.041, p = 2.3 × 10⁻⁴).

**What "who" means.** Two follow-up controls (`mechanism_study.py`, 1,080
runs, 30 seeds, both clients) separate class balance from institutional case
mix:

| Silos | Exit (heavy) | Count-matched | Class-matched | Exit − class-matched |
|---|---|---|---|---|
| Dirichlet α=0.1 (label-only) | −0.053 | −0.015 | **−0.075** | +0.022 (p = 7×10⁻⁴) |
| Admission source (case mix) | −0.011 | −0.006 | −0.006 | **−0.005** (30/30 seeds) |

- On *label-only* silos, removing the exit's own number of positives and
  negatives at random costs **more** than the exit itself: class balance is the
  whole cost, and a label partition cannot say anything about institutions.
- On silos formed from a real covariate (emergency room / physician referral /
  transfer-other), the two controls coincide — class balance explains nothing —
  yet the emergency-room silo's exit still costs about **twice** either control.
  That is the evidence that a coherent institutional slice carries utility
  beyond its label counts. The premium is small in absolute terms (0.005
  AUROC), and the partition is fixed, so its seeds vary training and schedule
  randomness only.
- The regime ordering (transient ≈ random-permanent ≪ biased; heavy exit ≫
  light exit) holds on both partitions.

Scope notes: records are encounters (the UCI release has no patient
identifier), every silo exit is modelled at round 0, and replication on
naturally siloed data (eICU) remains the open external-validity check.

## Layout

```
code/
  data/                          # raw data (auto-downloaded on first run)
  experiment_setup.py            # SHARED: split/standardise, the Dirichlet and
                                 #   admission-source silo partitions, where results/ lives.
  01_baseline_fullscale/
    best_single_baseline.py      # preprocessing + multi-model centralized benchmark
    federated_methods.py         # 5 FL aggregators; logreg + MLP flat-vector clients
    baseline_and_federated_methods.ipynb   # executed: ceiling/floor + 5 methods @ K=3
    baseline_full_scale_accuracy.ipynb     # exploratory sweeps
  02_consent_churn/
    churn.py                     # consent-churn schedules (3 regimes + control) + runner
    consent_churn_study.ipynb    # original 5-seed study (superseded, kept as executed)
    mlp_amplification_study.py   # runner: full 30-seed grid, logreg AND MLP, paired tests
    mechanism_study.py           # runner: class-matched control + admission-source silos
    mlp_amplification.ipynb      # executed: results of the 30-seed grid
make_figs.py                     # rebuilds results/figures/ from the JSON
make_tables.py                   # rebuilds results/tables/ (LaTeX tables + macros.tex)
results/                         # EVERYTHING GENERATED, in one place
  best_single_baseline_results.json   # saved centralized ranking
  federated_methods_results.json      # 5 aggregators, reference anchors
                                      #   (ceilings, local floor), seed-0 silos
  mlp_amplification_results.json      # all 1,200 per-run metrics
  mechanism_study_results.json        # all 1,080 per-run metrics of the mechanism study
  figures/                       # result figures used in the paper
  tables/                        # every number the paper and thesis quote
```

Scripts write only into `results/`; nothing generated is stored beside the code
that produced it, so a rerun refreshes every downstream artifact at once.
The dissertation documents in the sibling `ProjectThesis` checkout read
`results/figures/` and `results/tables/` directly from here, so this repository
is the single copy of every result.


## Environment

A plain virtualenv is enough; `requirements.txt` pins the versions the results
were last verified against.

```bash
python3 -m venv ~/venvs/ds
~/venvs/ds/bin/pip install -r requirements.txt
~/venvs/ds/bin/python -m ipykernel install --user --name ds --display-name "Python (ds)"   # optional: notebook kernel
```

**Python 3.14 note.** On Linux, Python 3.14 changed the default multiprocessing
start method from `fork` to `forkserver`. `mlp_amplification_study.py` shares
the preloaded design matrix with its workers through a module-level global, so
it explicitly requests a `fork` context; under `forkserver` the workers re-import
the module and see an empty global. Keep that context if you touch the runner.

## Reproducing

The dataset auto-downloads to `code/data/` on first run. From
`code/01_baseline_fullscale/`:

```bash
~/venvs/ds/bin/python best_single_baseline.py   # centralized benchmark
~/venvs/ds/bin/python federated_methods.py      # 5 aggregators + reference anchors
```

From `code/02_consent_churn/`:

```bash
~/venvs/ds/bin/python churn.py                     # quick churn demo
~/venvs/ds/bin/python mlp_amplification_study.py   # full 1,200-run grid
~/venvs/ds/bin/python mechanism_study.py           # class-matched control + covariate silos, 1,080 runs
```

### Cost to reproduce

Everything is CPU-only NumPy; no GPU is needed and nothing runs for hours.
Measured on 16 cores (the grid uses 10 workers):

| Command | Wall clock |
|---|---|
| `best_single_baseline.py` | ~30 s |
| `mlp_amplification_study.py` (all 1,200 runs) | **~9 min** |
| `mechanism_study.py` (all 1,080 runs) | ~8 min |
| `federated_methods.py` | ~20 s |
| `churn.py` | ~10 s |

The dataset (~16 MB) downloads itself from the UCI repository the first time any
entry point loads it, so a clean checkout needs no manual data step.

### Verified reproduction (2026-10-02)

Rerun end to end from a fresh clone, with the dataset downloaded by the code, on Python 3.14.7 / NumPy 2.5.3 / pandas 3.0.5 / scikit-learn
1.9.1 / XGBoost 3.4.1 / LightGBM 4.7.0:

| Artifact | Result |
|---|---|
| `mlp_amplification_results.json` (30 seeds, 1,200 runs) | **byte-identical** to the archived copy |
| `federated_methods_results.json` | **byte-identical** to the archived copy (method table, SCAFFOLD collapse at alpha=0.1, AUROC 0.6246) |
| downloaded `diabetes_raw.csv` | byte-identical to the copy the results were produced from |
| `churn.py` | reproduces the regime ordering |
| `best_single_baseline_results.json` | reproduces except **XGBoost AUROC 0.676882 -> 0.676166** (-7.2e-04) under XGBoost 3.4.1 |

Update 2026-12-18: `federated_methods.py` now also records the two tree models'
AUROC on the same 80/20 holdout as the federated anchors
(`anchors.holdout_trees`), so the paper's tree-vs-averageable ceiling gap is
measured under one protocol. The script was rerun and every pre-existing value
in `federated_methods_results.json` is unchanged; only that key was added.

The XGBoost drift is a library-version effect, an order of magnitude below that
model's own CV standard deviation (+/-0.0064). It does not move the ranking, the
selected model, or the tuned threshold, all of which reproduce exactly. The
committed JSON is kept as the archived artifact rather than being overwritten.

This was checked the way a reviewer would: clone the repository fresh, run every
entry point in an environment matching `requirements.txt` exactly, and let the
code fetch the data itself. The 30-seed grid regenerated
`mlp_amplification_results.json` byte-for-byte identical to the archived copy,
on a software stack well ahead of the one the results were originally produced
on. (An earlier check on 2026-09-18, at 5 seeds, also built the virtualenv from
scratch.)

The executed notebooks carry their embedded results, so the studies and findings
can be read without running anything. `consent_churn_study.ipynb` is the
original 5-seed study and is kept as executed; the 30-seed numbers above come
from `mlp_amplification_study.py`, whose results `mlp_amplification.ipynb` reads.
