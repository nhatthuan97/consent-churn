"""Federated averaging methods for an averageable model (logistic regression).

Implements five server-side aggregation strategies on the same LogReg client so
they are compared apples-to-apples:

  FedAvg    -- weighted parameter average                (McMahan 2017)
  FedProx   -- FedAvg + client proximal term mu          (Li 2020)
  FedAvgM   -- server momentum on the aggregated delta   (Hsu 2019)
  FedAdam   -- adaptive server optimizer (FedOpt family) (Reddi 2021)
  SCAFFOLD  -- client control variates correct drift     (Karimireddy 2020)

All support class-weighting for the imbalance. Trees (RF/XGB) are NOT averageable,
so the federated ceiling is set by the best averageable model, not the best model.
"""
from __future__ import annotations
import numpy as np


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


def _class_weights(y, balanced):
    if not balanced:
        return None
    pos = y.mean()
    return (0.5 / pos, 0.5 / (1 - pos))          # (w_pos, w_neg), global


# --------------------------------------------------------------------------- #
# Client models. Both are encoded as ONE flat parameter vector so every
# aggregation method (deltas, proximal terms, control variates) is model-
# agnostic; only the local gradient and the predict function differ.
#   logreg : [w (nf), b]                                     -> nf + 1
#   mlp    : [W1 (nf*H), b1 (H), w2 (H), b2]  one ReLU layer -> nf*H + 2H + 1
# --------------------------------------------------------------------------- #
def _mlp_unpack(theta, nf, hidden):
    a = nf * hidden
    return (theta[:a].reshape(nf, hidden), theta[a:a + hidden],
            theta[a + hidden:a + 2 * hidden], theta[-1])


def _mlp_predict(theta, X, nf, hidden):
    W1, b1, w2, b2 = _mlp_unpack(theta, nf, hidden)
    h = np.maximum(X @ W1 + b1, 0.0)
    return sigmoid(h @ w2 + b2)


def init_theta(nf, model="logreg", hidden=32, seed=0):
    """Initial flat parameter vector. Logreg starts at zero (convex); the MLP
    needs symmetry-breaking He init, seeded so runs stay reproducible."""
    if model == "logreg":
        return np.zeros(nf + 1)
    rng = np.random.default_rng(seed + 424242)
    W1 = rng.normal(0.0, np.sqrt(2.0 / nf), (nf, hidden))
    w2 = rng.normal(0.0, np.sqrt(1.0 / hidden), hidden)
    return np.concatenate([W1.ravel(), np.zeros(hidden), w2, [0.0]])


def _local_update(theta0, X, y, *, epochs, lr, l2, bs, rng, cw,
                  prox_mu=0.0, c_corr=None, model="logreg", hidden=32):
    """One client's local SGD from theta0. Returns (theta, n_steps).

    prox_mu : FedProx proximal pull toward theta0.
    c_corr  : SCAFFOLD correction vector (c_global - c_client), added to grad.
    """
    theta = theta0.copy()
    n = len(y)
    nf = X.shape[1]
    sw = np.ones(n) if cw is None else np.where(y == 1, cw[0], cw[1])
    steps = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            bi = order[s:s + bs]
            Xb, yb, sb = X[bi], y[bi], sw[bi]
            den = sb.sum()
            if model == "logreg":
                w, b = theta[:-1], theta[-1]
                err = (sigmoid(Xb @ w + b) - yb) * sb
                grad = np.concatenate([Xb.T @ err / den + l2 * w, [err.sum() / den]])
            else:
                W1, b1, w2, b2 = _mlp_unpack(theta, nf, hidden)
                z1 = Xb @ W1 + b1
                h = np.maximum(z1, 0.0)
                err = (sigmoid(h @ w2 + b2) - yb) * sb / den   # dL/dz2, weighted mean
                gw2 = h.T @ err + l2 * w2
                dh = np.outer(err, w2)
                dh[z1 <= 0] = 0.0
                gW1 = Xb.T @ dh + l2 * W1
                grad = np.concatenate([gW1.ravel(), dh.sum(0), gw2, [err.sum()]])
            if prox_mu:
                grad = grad + prox_mu * (theta - theta0)
            if c_corr is not None:
                grad = grad + c_corr
            theta = theta - lr * grad
            steps += 1
    return theta, steps


def federated_train(X, y, silos, Xte, *, method="fedavg", nf,
                    rounds=40, local_epochs=1, lr=0.1, l2=1e-4, bs=256,
                    balanced=True, seed=0, round_silos=None,
                    model="logreg", hidden=32,
                    prox_mu=0.1, server_momentum=0.9,
                    server_lr=0.05, adam_b1=0.9, adam_b2=0.99, adam_eps=1e-3):
    """Train with the chosen aggregation method; return test probabilities.

    round_silos : optional callable r -> list of K active-index arrays for round r
                  (consent churn). If None, the static `silos` participate every
                  round. Silos with 0 active patients this round contribute nothing;
                  aggregation weights are recomputed each round from active sizes.
    model       : "logreg" (default) or "mlp" (one ReLU hidden layer of `hidden`
                  units). Same flat-vector aggregation either way.
    """
    cw = _class_weights(y, balanced)
    theta = init_theta(nf, model, hidden, seed)
    dim = len(theta)

    # method state
    v = np.zeros(dim)                    # FedAvgM velocity
    m_a = np.zeros(dim); v_a = np.zeros(dim)                # FedAdam moments
    c_global = np.zeros(dim)
    c_clients = [np.zeros(dim) for _ in silos]              # SCAFFOLD

    for r in range(rounds):
        cur = round_silos(r) if round_silos is not None else silos
        sizes_r = np.array([len(s) for s in cur], float)
        if sizes_r.sum() == 0:            # nobody consents this round -> skip
            continue
        wts = sizes_r / sizes_r.sum()
        deltas = []                       # client model deltas (theta_k - theta)
        dc = []                           # SCAFFOLD control-variate deltas
        for sid, idx in enumerate(cur):
            if len(idx) == 0:
                deltas.append(np.zeros(dim)); dc.append(np.zeros(dim)); continue
            rng = np.random.default_rng(seed + 1000 * r + sid)
            c_corr = (c_global - c_clients[sid]) if method == "scaffold" else None
            th_k, steps = _local_update(
                theta, X[idx], y[idx], epochs=local_epochs, lr=lr, l2=l2, bs=bs,
                rng=rng, cw=cw, prox_mu=(prox_mu if method == "fedprox" else 0.0),
                c_corr=c_corr, model=model, hidden=hidden)
            deltas.append(th_k - theta)
            if method == "scaffold":
                # Option II: c_i+ = c_i - c + (x - y_i)/(K * lr)
                new_ci = c_clients[sid] - c_global + (theta - th_k) / (steps * lr)
                dc.append(new_ci - c_clients[sid])
                c_clients[sid] = new_ci

        avg_d = np.average(np.stack(deltas), axis=0, weights=wts)

        if method in ("fedavg", "fedprox"):
            theta = theta + avg_d
        elif method == "fedavgm":
            v = server_momentum * v + avg_d
            theta = theta + v
        elif method == "fedadam":
            m_a = adam_b1 * m_a + (1 - adam_b1) * avg_d
            v_a = adam_b2 * v_a + (1 - adam_b2) * (avg_d ** 2)
            theta = theta + server_lr * m_a / (np.sqrt(v_a) + adam_eps)
        elif method == "scaffold":
            theta = theta + avg_d           # server_lr_g = 1
            c_global = c_global + np.average(np.stack(dc), axis=0,
                                             weights=np.ones(len(silos)))
        else:
            raise ValueError(method)

    if model == "mlp":
        return _mlp_predict(theta, Xte, nf, hidden)
    return sigmoid(Xte @ theta[:-1] + theta[-1])


METHODS = ["fedavg", "fedprox", "fedavgm", "fedadam", "scaffold"]


if __name__ == "__main__":
    # standalone sanity check: IID should ~match centralized; skew should hurt
    import sys, warnings; warnings.filterwarnings("ignore")
    from pathlib import Path
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiment_setup import load_split_standardize, partition

    d = load_split_standardize()
    Xtr, ytr, Xte, yte, nf = d["Xtr"], d["ytr"], d["Xte"], d["yte"], d["nf"]

    import json
    from experiment_setup import results_path

    out, composition = {}, {}
    for alpha in (10.0, 0.5, 0.1):
        silos = partition(ytr, 3, alpha, 0)
        composition[str(alpha)] = [dict(n=int(len(s)), pos=int(ytr[s].sum()))
                                   for s in silos]
        print(f"\nalpha={alpha}")
        out[str(alpha)] = {}
        for meth in METHODS:
            p_ = federated_train(Xtr, ytr, silos, Xte, method=meth, nf=nf, seed=0)
            auroc = float(roc_auc_score(yte, p_))
            out[str(alpha)][meth] = auroc
            print(f"  {meth:<10s} AUROC={auroc:.4f}")

    # Reference anchors on the same (seed-0) partition: the averageable ceilings
    # (one silo holding all training data) and the local-only floor (each
    # alpha=0.5 silo trained alone). The MLP config is the one the churn grid uses.
    whole = [np.arange(len(ytr))]
    ceil_lr = float(roc_auc_score(yte, federated_train(
        Xtr, ytr, whole, Xte, method="fedavg", nf=nf, seed=0)))
    ceil_mlp = float(roc_auc_score(yte, federated_train(
        Xtr, ytr, whole, Xte, method="fedavg", nf=nf, seed=0,
        model="mlp", hidden=64, lr=0.05)))
    floor = [float(roc_auc_score(yte, federated_train(
        Xtr, ytr, [s], Xte, method="fedavg", nf=nf, seed=0)))
        for s in partition(ytr, 3, 0.5, 0)]
    # Tree ceilings on the SAME 80/20 holdout, so the gap between the best
    # centralized model and the best averageable model is measured under one
    # protocol. (The multi-model benchmark in best_single_baseline.py is 5-fold
    # CV over the whole cohort; mixing the two protocols in one comparison was
    # a reviewer-visible inconsistency.) Trees ignore feature scaling, so the
    # standardized matrices are fine.
    from best_single_baseline import build_models
    pos = ytr.mean()
    zoo = build_models((1 - pos) / pos)
    holdout_trees = {}
    for name in ("RandomForest (balanced)", "XGBoost (scale_pos_weight)"):
        m = zoo[name].fit(Xtr, ytr)
        holdout_trees[name] = float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))
    anchors = dict(central_logreg=ceil_lr, central_mlp=ceil_mlp,
                   local_floor_a0_5=floor, holdout_trees=holdout_trees)
    print(f"\nceiling logreg={ceil_lr:.4f}  mlp={ceil_mlp:.4f}  "
          f"floor(alpha=0.5) mean={np.mean(floor):.4f} min={min(floor):.4f}")
    print("holdout trees: " + "  ".join(f"{k}={v:.4f}" for k, v in holdout_trees.items()))

    # Persist rather than only print: the aggregation-method figure used to carry
    # these numbers transcribed by hand, which silently goes stale.
    dest = results_path("federated_methods_results.json")
    dest.write_text(json.dumps(dict(alphas=out, k=3, seed=0, rounds=40,
                                    anchors=anchors, composition=composition,
                                    n_features=int(nf)), indent=1))
    print(f"\nwrote {dest}")
