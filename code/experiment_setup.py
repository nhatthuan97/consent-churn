"""Shared experiment setup: one definition of how the data is split and how
silos are formed.

Every experiment in this repo starts from the same two steps -- an 80/20
stratified split with the numeric columns standardised on train statistics,
and a Dirichlet partition of the training set into K silos. Those two steps
used to be copy-pasted into `federated_methods.py`, `churn.py` and
`mlp_amplification_study.py` as byte-identical blocks. That is a hazard rather
than a convenience: the silo partition is what the central "who leaves matters
more than how many" result is measured against, so three copies means a change
to it can silently make the demo and the study disagree about what a silo is.

Both functions are deterministic in their seed; behaviour is unchanged from the
copies they replace, and `mlp_amplification_results.json` still regenerates
byte-for-byte identical.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

# best_single_baseline owns the preprocessing (load_xy / NUMERIC).
sys.path.insert(0, str(Path(__file__).resolve().parent / "01_baseline_fullscale"))

# --------------------------------------------------------------------------- #
# Where generated artifacts go. Everything a script produces lands under
# <repo>/results/ -- the JSON metric dumps at the top, the figures built from
# them in results/figures/. The LaTeX documents read straight out of that same
# directory, so a rerun of the experiments updates the papers with no copying
# and nothing to keep in sync by hand.
# --------------------------------------------------------------------------- #
CODE_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = CODE_ROOT.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def results_path(name: str) -> Path:
    """Absolute path for a generated artifact, creating results/ if needed."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR / name


# The institutional covariate used for the non-label silo partition. Admission
# source separates encounters the way hospitals differ in practice: an
# emergency-driven population, a referral-driven one, and transfers/other.
# Codes follow the UCI data dictionary (7 = emergency room, 1 = physician
# referral); the remainder is everything else (clinic/HMO referral, transfers,
# unknown). The split is fixed by the data, not drawn per seed.
COVARIATE_COLUMN = "admission_source_id"
COVARIATE_SILOS = [("Emergency room", {"7"}),
                   ("Physician referral", {"1"}),
                   ("Transfer / other", None)]          # None = all remaining levels


def load_split_standardize(test_size=0.2, seed=0):
    """Load the cohort, split it stratified, standardise the numeric columns.

    Returns dict(Xtr, ytr, Xte, yte, nf, cov_tr, cov_te). Numeric columns are
    scaled with the TRAIN mean/sd only, so no test statistics leak into
    training. cov_* is the raw COVARIATE_COLUMN aligned with the split; it is
    carried along for partition_by_covariate() and does not enter X.
    """
    from sklearn.model_selection import train_test_split
    from best_single_baseline import load_xy, load_raw_column, NUMERIC

    X, y, feat = load_xy()
    cov = load_raw_column(COVARIATE_COLUMN)
    num_idx = [i for i, n in enumerate(feat) if n in NUMERIC]
    # Extra arrays do not change the split: the indices depend only on n, y,
    # test_size and random_state, so Xtr/ytr are the same as before cov was
    # carried along (verified byte-identical).
    Xtr, Xte, ytr, yte, ctr, cte = train_test_split(
        X, y, cov, test_size=test_size, stratify=y, random_state=seed)
    mu = Xtr[:, num_idx].mean(0); sd = Xtr[:, num_idx].std(0) + 1e-8
    Xtr = Xtr.copy(); Xte = Xte.copy()
    Xtr[:, num_idx] = (Xtr[:, num_idx] - mu) / sd
    Xte[:, num_idx] = (Xte[:, num_idx] - mu) / sd
    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, nf=X.shape[1],
                cov_tr=ctr, cov_te=cte)


def partition_by_covariate(cov, groups=COVARIATE_SILOS):
    """Silos defined by a real covariate rather than by the label.

    `groups` is a list of (name, set-of-levels); a None level set takes every
    row not claimed by an earlier group. Silos then differ in case mix the way
    institutions do, and in label balance only as a consequence -- the
    external-validity check on the label-only Dirichlet partition.
    """
    cov = np.asarray(cov).astype(str)
    taken = np.zeros(len(cov), bool); silos = []
    for _, levels in groups:
        m = ~taken if levels is None else (np.isin(cov, list(levels)) & ~taken)
        silos.append(np.sort(np.where(m)[0])); taken |= m
    return silos


def partition(y, k, alpha, seed=0):
    """Dirichlet label partition of the training indices into `k` silos.

    Drawing a separate Dirichlet proportion per class is what makes silos differ
    in class BALANCE, not just in size -- small alpha gives the positive-heavy /
    positive-light silos the whole-silo-exit experiment depends on.
    """
    rng = np.random.default_rng(seed); silos = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); pr = rng.dirichlet(alpha * np.ones(k))
        cuts = (np.cumsum(pr) * len(idx)).astype(int)[:-1]
        for s, ch in enumerate(np.split(idx, cuts)): silos[s].extend(ch.tolist())
    return [np.sort(np.array(s, int)) for s in silos]
