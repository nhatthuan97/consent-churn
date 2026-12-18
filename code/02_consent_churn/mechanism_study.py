"""Mechanism study: what does "who leaves" actually mean?

The main churn grid (mlp_amplification_study.py) shows that a positive-heavy
silo's exit costs far more than removing the same headcount at random. Two
questions that result cannot answer on its own, both raised in review:

  1. Is the excess cost just the positives the silo takes with it?  A second
     control removes the exit's exact number of positives AND negatives, drawn
     at random across silos (class-matched). If exit ~= class-matched, the
     damage is class balance; if exit > class-matched, a coherent slice costs
     more than its label counts.
  2. Does any of this survive silos that are not defined by the label?  The
     same conditions are rerun on silos formed from a real institutional
     covariate -- admission source (emergency / referral / transfer-other) --
     where silos differ in case mix and only incidentally in label balance.
     The three per-patient regimes at 70% are included so the regime ordering
     can be checked on those silos too.

Grid (per client model, 30 seeds, FedAvg, class-weighted, 40 rounds, K=3):
  Dirichlet alpha in {0.5, 0.1}: none, exit-heavy, exit-light, count-matched,
                                 class-matched                      (5 x 2 x 30)
  covariate silos:               the same five + transient/permanent/biased 70%
                                                                    (8 x 30)
  = 540 runs per model, 1,080 in total (~8 min on 10 workers).

Usage:  ~/venvs/ds/bin/python mechanism_study.py
Writes results/mechanism_study_results.json. Deterministic to the seed.
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_baseline_fullscale"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from churn import (evaluate_run, no_churn, transient_schedule, permanent_schedule,
                   biased_permanent_schedule, whole_silo_schedule,
                   matched_random_schedule, class_matched_schedule)
from experiment_setup import (load_split_standardize, partition, partition_by_covariate,
                              results_path, COVARIATE_COLUMN, COVARIATE_SILOS)

SEEDS = list(range(int(os.environ.get("MECH_SEEDS", "30"))))
ROUNDS = 40
K = 3
RATE = 0.7
PARTITIONS = [("dirichlet", 0.5), ("dirichlet", 0.1), ("covariate", COVARIATE_COLUMN)]
MODELS = {"logreg": dict(model="logreg", hidden=32, lr=0.1),
          "mlp":    dict(model="mlp", hidden=64, lr=0.05)}
RESULTS = results_path("mechanism_study_results.json")

_DATA = {}


def _silos(part, ytr, cov_tr, seed):
    kind, arg = part
    if kind == "dirichlet":
        return partition(ytr, K, arg, seed)
    return partition_by_covariate(cov_tr)


def _build_schedule(spec, silos, ytr, seed):
    kind = spec[0]
    if kind == "none":
        return no_churn(silos), {}
    if kind == "transient":
        return transient_schedule(silos, RATE, seed=seed), {"rate": RATE}
    if kind == "permanent":
        return permanent_schedule(silos, RATE, ROUNDS, seed=seed), {"rate": RATE}
    if kind == "biased":
        return biased_permanent_schedule(silos, ytr, RATE, ROUNDS, seed=seed), {"rate": RATE}
    pos_ct = [int(ytr[s].sum()) for s in silos]
    hi, lo = int(np.argmax(pos_ct)), int(np.argmin(pos_ct))
    n_hi, p_hi = len(silos[hi]), pos_ct[hi]
    if kind == "whole_silo":
        sid = hi if spec[1] == "heavy" else lo
        return (whole_silo_schedule(silos, [sid]),
                {"which": spec[1], "silo": sid, "n_removed": len(silos[sid]),
                 "pos_removed": pos_ct[sid]})
    if kind == "matched":
        return (matched_random_schedule(silos, n_hi, seed=seed),
                {"n_removed": n_hi, "pos_removed_expected": round(n_hi * ytr.mean(), 1)})
    if kind == "class_matched":
        return (class_matched_schedule(silos, ytr, p_hi, n_hi - p_hi, seed=seed),
                {"n_removed": n_hi, "pos_removed": p_hi})
    raise ValueError(spec)


def _run_one(job):
    part, model_name, seed, spec = job
    d = _DATA
    silos = _silos(part, d["ytr"], d["cov_tr"], seed)
    sched, extra = _build_schedule(spec, silos, d["ytr"], seed)
    m = evaluate_run(d["Xtr"], d["ytr"], d["Xte"], d["yte"], silos, d["nf"],
                     sched, seed=seed, rounds=ROUNDS, **MODELS[model_name])
    return dict(partition=part[0], arg=str(part[1]), model=model_name, seed=seed,
                regime=spec[0], **extra, **m)


def build_jobs():
    jobs = []
    for part in PARTITIONS:
        specs = [("none",), ("whole_silo", "heavy"), ("whole_silo", "light"),
                 ("matched",), ("class_matched",)]
        if part[0] == "covariate":
            specs += [("transient",), ("permanent",), ("biased",)]
        for model in MODELS:
            for seed in SEEDS:
                for spec in specs:
                    jobs.append((part, model, seed, spec))
    return jobs


def _pkey(part):
    return f"{part[0]}_{part[1]}"


def summarize(rows):
    from scipy import stats
    base = {(r["partition"], r["arg"], r["model"], r["seed"]): r["AUROC"]
            for r in rows if r["regime"] == "none"}

    def series(part, model, pred):
        out = {}
        for r in rows:
            if (r["partition"], r["arg"]) == (part[0], str(part[1])) and r["model"] == model and pred(r):
                out[r["seed"]] = r["AUROC"] - base[(r["partition"], r["arg"], model, r["seed"])]
        return out

    def paired(a, b):
        seeds = sorted(set(a) & set(b))
        x = np.array([a[s] for s in seeds]); y = np.array([b[s] for s in seeds])
        d = x - y
        t = stats.ttest_rel(x, y)
        try:
            wp = float(stats.wilcoxon(x, y).pvalue)
        except ValueError:
            wp = float("nan")
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        return dict(n=len(seeds), a_mean=float(x.mean()), b_mean=float(y.mean()),
                    paired_diff=float(d.mean()), paired_sd=float(d.std(ddof=1)),
                    t=float(t.statistic), p_ttest=float(t.pvalue), p_wilcoxon=wp,
                    ci95=[float(lo), float(hi)], n_correct_direction=int((d < 0).sum()))

    out = {}
    for part in PARTITIONS:
        for model in MODELS:
            cond = {
                "exit_heavy":    series(part, model, lambda r: r["regime"] == "whole_silo" and r["which"] == "heavy"),
                "exit_light":    series(part, model, lambda r: r["regime"] == "whole_silo" and r["which"] == "light"),
                "count_matched": series(part, model, lambda r: r["regime"] == "matched"),
                "class_matched": series(part, model, lambda r: r["regime"] == "class_matched"),
            }
            if part[0] == "covariate":
                for reg in ("transient", "permanent", "biased"):
                    cond[reg] = series(part, model, lambda r, reg=reg: r["regime"] == reg)
            s = {k: [float(np.mean(list(v.values()))), float(np.std(list(v.values())))]
                 for k, v in cond.items()}
            s["baseline_auroc"] = float(np.mean([base[(part[0], str(part[1]), model, sd)] for sd in SEEDS]))
            s["paired"] = {
                "exit_vs_count":   paired(cond["exit_heavy"], cond["count_matched"]),
                "exit_vs_class":   paired(cond["exit_heavy"], cond["class_matched"]),
                "class_vs_count":  paired(cond["class_matched"], cond["count_matched"]),
            }
            out[f"{_pkey(part)}__{model}"] = s
    return out


def composition(d):
    """Silo sizes / positives for the covariate partition (fixed) and the
    seed-0 Dirichlet partitions, for the paper's prose."""
    out = {}
    for part in PARTITIONS:
        silos = _silos(part, d["ytr"], d["cov_tr"], 0)
        names = [n for n, _ in COVARIATE_SILOS] if part[0] == "covariate" else [f"silo {i}" for i in range(K)]
        out[_pkey(part)] = [dict(name=n, n=int(len(s)), pos=int(d["ytr"][s].sum()))
                            for n, s in zip(names, silos)]
    return out


def print_summary(S):
    for key, s in S.items():
        print(f"\n== {key}   baseline AUROC {s['baseline_auroc']:.4f}")
        for k in ("exit_heavy", "exit_light", "count_matched", "class_matched",
                  "transient", "permanent", "biased"):
            if k in s:
                print(f"  {k:<14s} dAUROC {s[k][0]:+.4f} ({s[k][1]:.4f})")
        for k, v in s["paired"].items():
            print(f"  paired {k:<15s} diff {v['paired_diff']:+.4f}  CI [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]"
                  f"  p={v['p_ttest']:.2g}  dir {v['n_correct_direction']}/{v['n']}")


def main():
    global _DATA
    _DATA = load_split_standardize()
    jobs = build_jobs()
    print(f"{len(jobs)} runs, {os.cpu_count()} cores", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=10, mp_context=mp.get_context("fork")) as ex:
        for i, row in enumerate(ex.map(_run_one, jobs, chunksize=2)):
            rows.append(row)
            if (i + 1) % 40 == 0:
                print(f"  {i + 1}/{len(jobs)} done", flush=True)
    S = summarize(rows)
    RESULTS.write_text(json.dumps(dict(
        config=dict(seeds=SEEDS, rounds=ROUNDS, rate=RATE, k=K, partitions=[list(map(str, p)) for p in PARTITIONS],
                    covariate=dict(column=COVARIATE_COLUMN,
                                   silos=[[n, sorted(l) if l else None] for n, l in COVARIATE_SILOS]),
                    models=MODELS),
        composition=composition(_DATA), summary=S, runs=rows), indent=1))
    print(f"\nwrote {RESULTS}")
    print_summary(S)


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    main()
