"""Generate the paper's results tables and prose macros straight from the JSON.

Every number in the paper comes from here. Nothing is typed by hand, because a
hand-typed number goes stale the moment the grid is rerun -- and this project has
already been bitten by exactly that (a figure annotation read "1.5x" while its
own bars showed 3.6x, prose quoting 5-seed values survived a 30-seed rerun, and
a hand-typed "p<10^-4" sat beside a computed p of 1.05e-4).

Inputs (all under results/):
    mlp_amplification_results.json   the 1,200-run churn grid + paired tests
    best_single_baseline_results.json the centralized model ranking
    federated_methods_results.json    aggregators, reference anchors, partitions

Run:  ~/venvs/ds/bin/python make_tables.py
Writes results/tables/*.tex (seven tables + macros.tex). This is the single
source of every number in paper/paper.tex and in the ProjectThesis documents
(dissertation, defense deck, grant), which \\input{} them from here.
"""
from __future__ import annotations
import json
import statistics as st
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "tables"
OUT.mkdir(parents=True, exist_ok=True)

res = json.loads((RESULTS / "mlp_amplification_results.json").read_text())
base = json.loads((RESULTS / "best_single_baseline_results.json").read_text())
fm = json.loads((RESULTS / "federated_methods_results.json").read_text())
S, PT, CFG, RUNS = res["summary"], res["paired_tests"], res["config"], res["runs"]
NSEED = len(CFG["seeds"])


def num(x, places=3, sign=False):
    """Fixed-point number that never prints as -0.000."""
    if round(x, places) == 0:
        x = 0.0
    return f"{x:+.{places}f}" if sign else f"{x:.{places}f}"


def pval(p):
    """p-value for prose: 4 decimals when >= 1e-3, else a x10^k form."""
    if p != p:                       # nan (a 1-seed smoke run)
        return "\\text{--}"
    if p >= 1e-3:
        return f"{p:.4f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def f(pair, places=3):
    m, sd = pair
    return f"${num(m, places)}$ ({sd:.3f})"


def write(name, body):
    (OUT / name).write_text(body)


# --------------------------------------------------------------------------- #
# Table 1: centralized ceiling
# --------------------------------------------------------------------------- #
rows = "\n".join(
    f"{r['model'].replace('_',' ')} & ${r['AUROC']:.4f}$ & ${r['AUROC_std']:.4f}$ & ${r['PR_AUC']:.4f}$ \\\\"
    for r in base["ranking"])
write("ceiling.tex", f"""\\begin{{tabular}}{{lrrr}}
\\toprule
Model & AUROC & sd & PR-AUC \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
""")

# --------------------------------------------------------------------------- #
# Table 2: the three regimes at maximum stress, both clients
# --------------------------------------------------------------------------- #
CONDS = [
    ("Transient (rejoin), 70\\% churn",                 lambda m: S[m]["transient"]["0.7"]),
    ("Permanent, random, 70\\%",                        lambda m: S[m]["permanent"]["0.7"]),
    ("Permanent, biased, 70\\%",                        lambda m: S[m]["biased"]["0.7"]),
    ("Whole-silo exit, positive-light ($\\alpha{=}0.1$)", lambda m: S[m]["whole_silo_light_a0.1"]),
    ("Whole-silo exit, positive-heavy ($\\alpha{=}0.1$)", lambda m: S[m]["whole_silo_heavy_a0.1"]),
    ("\\emph{Count-matched random control} ($\\alpha{=}0.1$)",
                                                        lambda m: S[m]["matched_a0.1"]),
]
rows = "\n".join(f"{label} & {f(get('logreg'))} & {f(get('mlp'))} \\\\" for label, get in CONDS)
write("regimes.tex", f"""\\begin{{tabular}}{{lrr}}
\\toprule
Condition & LogReg client & MLP client \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
""")

# --------------------------------------------------------------------------- #
# Table 3: the isolation test, paired
# --------------------------------------------------------------------------- #
def prow(key, label):
    v = PT[key]
    return (f"{label} & ${v['whole_silo_mean']:+.4f}$ & ${v['matched_mean']:+.4f}$ & "
            f"${v['paired_diff']:+.4f}$ & $[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]$ & "
            f"${pval(v['p_ttest'])}$ & {v['n_correct_direction']}/{v['n']} \\\\")

rows = "\n".join([
    prow("logreg_a0.1", "LogReg, $\\alpha{=}0.1$"),
    prow("logreg_a0.5", "LogReg, $\\alpha{=}0.5$"),
    prow("mlp_a0.1",    "MLP, $\\alpha{=}0.1$"),
    prow("mlp_a0.5",    "MLP, $\\alpha{=}0.5$"),
])
write("isolation.tex", f"""\\begin{{tabular}}{{lrrrrrr}}
\\toprule
Setting & Silo exit & Matched & Paired diff. & 95\\% CI & $p$ & Dir. \\\\
\\midrule
{rows}
\\bottomrule
\\end{{tabular}}
""")

# --------------------------------------------------------------------------- #
# Table 4: the full rate sweep
# --------------------------------------------------------------------------- #
RATES = [str(r) for r in CFG["rates"]]
head = " & ".join(f"\\multicolumn{{1}}{{c}}{{{r}}}" for r in RATES)
lines = []
for reg, label in (("transient", "Transient (rejoin)"),
                   ("permanent", "Permanent, random"),
                   ("biased", "Permanent, biased")):
    for model, mlab in (("logreg", "LogReg"), ("mlp", "MLP")):
        cells = " & ".join(f(S[model][reg][r]) for r in RATES)
        lines.append(f"{label} & {mlab} & {cells} \\\\")
    lines.append("\\addlinespace")
write("sweep.tex", f"""\\begin{{tabular}}{{ll{'r'*len(RATES)}}}
\\toprule
 & & \\multicolumn{{{len(RATES)}}}{{c}}{{Consent-churn rate}} \\\\
\\cmidrule(l){{3-{2+len(RATES)}}}
Regime & Client & {head} \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
""")

# --------------------------------------------------------------------------- #
# Table 5: aggregation methods on the reference (seed-0) partition
# --------------------------------------------------------------------------- #
FMA = fm["alphas"]
METHODS = ["fedavg", "fedprox", "fedavgm", "fedadam", "scaffold"]
NICE = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedavgm": "FedAvgM",
        "fedadam": "FedAdam", "scaffold": "SCAFFOLD"}
alphas = ["10.0", "0.5", "0.1"]
rows = [f"{NICE[m]} & " + " & ".join(f"${FMA[a][m]:.4f}$" for a in alphas) + " \\\\"
        for m in METHODS]
write("methods.tex", f"""\\begin{{tabular}}{{lrrr}}
\\toprule
Aggregator & $\\alpha{{=}}10$ & $\\alpha{{=}}0.5$ & $\\alpha{{=}}0.1$ \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}
""")

# --------------------------------------------------------------------------- #
# Derived quantities the prose quotes
# --------------------------------------------------------------------------- #
comp = fm["composition"]
N_TRAIN = sum(s["n"] for s in comp["0.1"])
POS_TRAIN = sum(s["pos"] for s in comp["0.1"])
NF = fm["n_features"]
HIDDEN = CFG["models"]["mlp"]["hidden"]

# whole-silo heavy exits at alpha=0.1 (logreg arm; partitions are model-independent)
heavy = {r["seed"]: r for r in RUNS if r["model"] == "logreg" and r["regime"] == "whole_silo"
         and r.get("which") == "heavy" and r["alpha"] == 0.1}
mean_removed = st.mean(r["n_removed"] for r in heavy.values())
mean_pos = st.mean(r["pos_removed"] for r in heavy.values())
n_extreme = sum(r["n_removed"] / N_TRAIN > 0.8 for r in heavy.values())

# robustness subset: seeds where the exiting silo holds at most half the training set
base_auc = {(r["model"], r["alpha"], r["seed"]): r["AUROC"] for r in RUNS if r["regime"] == "none"}
def delta(r): return r["AUROC"] - base_auc[(r["model"], r["alpha"], r["seed"])]
matched = {r["seed"]: r for r in RUNS if r["model"] == "logreg" and r["regime"] == "matched"
           and r["alpha"] == 0.1}
sub = [s for s in heavy if heavy[s]["n_removed"] / N_TRAIN <= 0.5]
sub_a = [delta(heavy[s]) for s in sub]
sub_b = [delta(matched[s]) for s in sub]
sub_t = stats.ttest_rel(sub_a, sub_b)
sub_diff = st.mean(a - b for a, b in zip(sub_a, sub_b))

# reference partition (seed 0) and anchors
anc = fm["anchors"]
floor = anc["local_floor_a0_5"]
p01 = comp["0.1"]
small = min(p01, key=lambda s: s["n"]); big = max(p01, key=lambda s: s["n"])
dense = max(p01, key=lambda s: s["pos"] / s["n"])
four = [m for m in METHODS if m != "scaffold"]
spread = max(max(FMA[a][m] for m in four) - min(FMA[a][m] for m in four) for a in alphas)
maxgain = max(FMA[a][m] - FMA[a]["fedavg"] for a in alphas for m in METHODS)
tree = base["ranking"][0]["AUROC"]
lr_central = [r for r in base["ranking"] if r["model"].startswith("LogReg")][0]["AUROC"]

# model-capacity check: conditions where the MLP delta differs from the logreg
# delta by more than the logreg standard deviation
def _cells(m):
    s = S[m]; out = []
    for reg in ("transient", "permanent", "biased"):
        out += [s[reg][r] for r in RATES]
    out += [s[k] for k in sorted(s) if k.startswith(("whole_silo", "matched"))]
    return out
_pairs = list(zip(_cells("logreg"), _cells("mlp")))
n_exceed = sum(abs(m[0] - l[0]) > l[1] for l, m in _pairs)


def ceil3(x):
    """Round a bound AWAY from zero to 3 d.p., so 'within X' is never false."""
    import math
    return f"{math.ceil(abs(x) * 1000) / 1000:.3f}"


# --------------------------------------------------------------------------- #
# Table 6: the model-capacity check as a PAIRED test. Both clients run on the
# same seeds, partitions and schedules, so for each condition the per-seed
# difference (MLP delta - logreg delta) is the right quantity; "within one sd"
# compared two marginal means against a per-run sd and was too loose a bar.
# --------------------------------------------------------------------------- #
def _ckey(r):
    k = [r["regime"]]
    if "rate" in r: k.append(r["rate"])
    if "which" in r: k.append(r["which"])
    k.append(r["alpha"]); return tuple(k)

_cond = {}
for r in RUNS:
    if r["regime"] == "none": continue
    _cond.setdefault(_ckey(r), {}).setdefault(r["model"], {})[r["seed"]] = (
        delta(r), r["PR_AUC"] - [b for b in RUNS if b["regime"] == "none" and b["model"] == r["model"]
                                 and b["alpha"] == r["alpha"] and b["seed"] == r["seed"]][0]["PR_AUC"])

def _label(k):
    reg = k[0]
    # rate-sweep rows are all at alpha=0.5 (stated in the caption) -- keep them short
    if reg == "transient":  return f"Transient, {int(k[1]*100)}\\%"
    if reg == "permanent":  return f"Permanent random, {int(k[1]*100)}\\%"
    if reg == "biased":     return f"Permanent biased, {int(k[1]*100)}\\%"
    if reg == "whole_silo": return f"Silo exit, positive-{k[1]} ($\\alpha{{=}}{k[2]}$)"
    if reg == "matched":    return f"Count-matched control ($\\alpha{{=}}{k[1]}$)"
    raise ValueError(k)

_order = ([("transient", r, 0.5) for r in CFG["rates"]] + [("permanent", r, 0.5) for r in CFG["rates"]]
          + [("biased", r, 0.5) for r in CFG["rates"]]
          + [("whole_silo", w, a) for a in (0.5, 0.1) for w in ("light", "heavy")]
          + [("matched", a) for a in (0.5, 0.1)])
cap_rows, cap_stats = [], []
for k in _order:
    v = _cond[k]; seeds = sorted(set(v["logreg"]) & set(v["mlp"]))
    a = [v["logreg"][s][0] for s in seeds]; b = [v["mlp"][s][0] for s in seeds]
    d = [y - x for x, y in zip(a, b)]
    tt = stats.ttest_rel(b, a)
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=st.mean(d), scale=stats.sem(d))
    cap_stats.append(dict(key=k, lr=st.mean(a), mlp=st.mean(b), diff=st.mean(d), lo=lo, hi=hi, p=tt.pvalue))
    cap_rows.append(f"{_label(k)} & ${st.mean(a):+.4f}$ & ${st.mean(b):+.4f}$ & ${st.mean(d):+.4f}$ & "
                    f"$[{lo:+.4f}, {hi:+.4f}]$ & ${pval(tt.pvalue)}$ \\\\")
write("capacity.tex", f"""\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Condition & LogReg $\\Delta$ & MLP $\\Delta$ & Paired diff. & 95\\% CI & $p$ \\\\
\\midrule
{chr(10).join(cap_rows)}
\\bottomrule
\\end{{tabular}}
""")
cap_sig = sum(c["p"] < 0.05 for c in cap_stats)
cap_maxdiff = max(abs(c["diff"]) for c in cap_stats)
cap_cimax = max(max(abs(c["lo"]), abs(c["hi"])) for c in cap_stats)
cap_worst = min(cap_stats, key=lambda c: c["diff"])          # MLP loses most relative to logreg
cap_biased = max(abs(c["diff"]) for c in cap_stats if c["key"][0] == "biased")

# --------------------------------------------------------------------------- #
# Table 7: the silo-level conditions in PR-AUC, both clients, plus the paired
# isolation test in PR-AUC. The paper promises PR-AUC as an imbalance-sensitive
# check, so it has to actually appear.
# --------------------------------------------------------------------------- #
def _pr(k, m):
    v = _cond[k][m]; xs = [v[s][1] for s in sorted(v)]
    return f"${num(st.mean(xs))}$ ({st.pstdev(xs):.3f})"
PR_CONDS = [("Transient (rejoin), 70\\% churn", ("transient", 0.7, 0.5)),
            ("Permanent, random, 70\\%", ("permanent", 0.7, 0.5)),
            ("Permanent, biased, 70\\%", ("biased", 0.7, 0.5)),
            ("Whole-silo exit, positive-light ($\\alpha{=}0.1$)", ("whole_silo", "light", 0.1)),
            ("Whole-silo exit, positive-heavy ($\\alpha{=}0.1$)", ("whole_silo", "heavy", 0.1)),
            ("\\emph{Count-matched random control} ($\\alpha{=}0.1$)", ("matched", 0.1))]
write("prauc.tex", f"""\\begin{{tabular}}{{lrr}}
\\toprule
Condition & LogReg client & MLP client \\\\
\\midrule
{chr(10).join(f"{lab} & {_pr(k, 'logreg')} & {_pr(k, 'mlp')} \\\\" for lab, k in PR_CONDS)}
\\bottomrule
\\end{{tabular}}
""")
_h, _m = _cond[("whole_silo", "heavy", 0.1)]["logreg"], _cond[("matched", 0.1)]["logreg"]
_s = sorted(set(_h) & set(_m))
_pa = [_h[s][1] for s in _s]; _pb = [_m[s][1] for s in _s]
pr_t = stats.ttest_rel(_pa, _pb)

# per-silo local-only floor on the seed-0 alpha=0.5 partition, with the
# composition of the silo that produces the near-chance number
_floor_sorted = sorted(floor)
_bad_i = floor.index(min(floor)); _bad = comp["0.5"][_bad_i]

# tree ceiling on the same 80/20 holdout as every federated anchor
tree_holdout = max(anc["holdout_trees"].values())

# --------------------------------------------------------------------------- #
# Tables 8-9 + macros: the mechanism study (class-matched control; covariate
# silos). Optional: skipped if mechanism_study.py has not been run yet.
# --------------------------------------------------------------------------- #
MECH = RESULTS / "mechanism_study_results.json"
mech_macros = {}
if MECH.exists():
    M = json.loads(MECH.read_text()); MS, MC = M["summary"], M["composition"]
    PNAME = {"dirichlet_0.5": "Dirichlet, $\\alpha{=}0.5$",
             "dirichlet_0.1": "Dirichlet, $\\alpha{=}0.1$",
             "covariate_admission_source_id": "Admission source"}

    def pci(v):
        return f"${v['paired_diff']:+.3f}$ $[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]$ & ${pval(v['p_ttest'])}$"

    rows = []
    for pk in ("dirichlet_0.5", "dirichlet_0.1", "covariate_admission_source_id"):
        for model, mlab in (("logreg", "LogReg"), ("mlp", "MLP")):
            s = MS[f"{pk}__{model}"]; P = s["paired"]
            rows.append(f"{PNAME[pk]} & {mlab} & ${num(s['exit_heavy'][0])}$ & ${num(s['count_matched'][0])}$ & "
                        f"${num(s['class_matched'][0])}$ & {pci(P['exit_vs_class'])} & {pci(P['class_vs_count'])} \\\\")
        rows.append("\\addlinespace")
    write("mechanism.tex", f"""\\begin{{tabular}}{{@{{}}llrrrrrrr@{{}}}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{$\\Delta$AUROC}} & \\multicolumn{{2}}{{c}}{{Exit $-$ class-matched}} & \\multicolumn{{2}}{{c}}{{Class- $-$ count-matched}} \\\\
\\cmidrule(lr){{3-5}} \\cmidrule(lr){{6-7}} \\cmidrule(l){{8-9}}
Silos & Client & Exit & Count-m. & Class-m. & diff.\\ [95\\% CI] & $p$ & diff.\\ [95\\% CI] & $p$ \\\\
\\midrule
{chr(10).join(rows[:-1])}
\\bottomrule
\\end{{tabular}}
""")

    cov_lr, cov_mlp = MS["covariate_admission_source_id__logreg"], MS["covariate_admission_source_id__mlp"]
    COV_CONDS = [("Transient (rejoin), 70\\% churn", "transient"),
                 ("Permanent, random, 70\\%", "permanent"),
                 ("Permanent, biased, 70\\%", "biased"),
                 ("Whole-silo exit, positive-light", "exit_light"),
                 ("Whole-silo exit, positive-heavy", "exit_heavy"),
                 ("\\emph{Count-matched random control}", "count_matched"),
                 ("\\emph{Class-matched random control}", "class_matched")]
    write("covregimes.tex", f"""\\begin{{tabular}}{{lrr}}
\\toprule
Condition & LogReg client & MLP client \\\\
\\midrule
{chr(10).join(f"{lab} & {f(cov_lr[k])} & {f(cov_mlp[k])} \\\\" for lab, k in COV_CONDS)}
\\bottomrule
\\end{{tabular}}
""")

    cc = MC["covariate_admission_source_id"]
    heavy_c = max(cc, key=lambda s: s["pos"]); light_c = min(cc, key=lambda s: s["pos"])
    ntr_c = sum(s["n"] for s in cc)
    d01, cv = MS["dirichlet_0.1__logreg"], cov_lr
    mech_macros = {
        "mechseed":        str(len(M["config"]["seeds"])),
        "mechruns":        f"{len(M['runs']):,}".replace(",", "{,}"),
        # Dirichlet alpha=0.1, logreg: does the class-matched control explain the exit?
        "classmatched":    num(d01["class_matched"][0]),
        "exitclassdiff":   num(d01["paired"]["exit_vs_class"]["paired_diff"]),
        "exitclasslo":     num(d01["paired"]["exit_vs_class"]["ci95"][0]),
        "exitclasshi":     num(d01["paired"]["exit_vs_class"]["ci95"][1]),
        "pexitclass":      pval(d01["paired"]["exit_vs_class"]["p_ttest"]),
        "classcountdiff":  num(d01["paired"]["class_vs_count"]["paired_diff"]),
        "pclasscount":     pval(d01["paired"]["class_vs_count"]["p_ttest"]),
        # covariate silos (admission source), logreg
        "covheavyname":    heavy_c["name"].replace("&", "\\&"),
        "covlightname":    light_c["name"].replace("&", "\\&"),
        "covheavyn":       f"{heavy_c['n']:,}".replace(",", "{,}"),
        "covheavypct":     f"{heavy_c['n'] / ntr_c * 100:.0f}",
        "covheavypos":     f"{heavy_c['pos'] / heavy_c['n'] * 100:.1f}",
        "covlightn":       f"{light_c['n']:,}".replace(",", "{,}"),
        "covlightpos":     f"{light_c['pos'] / light_c['n'] * 100:.1f}",
        "covbaseline":     f"{cv['baseline_auroc']:.3f}",
        "covexit":         num(cv["exit_heavy"][0]),
        "covexitlight":    num(cv["exit_light"][0]),
        "covcount":        num(cv["count_matched"][0]),
        "covclass":        num(cv["class_matched"][0]),
        "covtransient":    num(cv["transient"][0]),
        "covpermanent":    num(cv["permanent"][0]),
        "covbiased":       num(cv["biased"][0]),
        "covexitcountdiff": num(cv["paired"]["exit_vs_count"]["paired_diff"]),
        "pcovexitcount":   pval(cv["paired"]["exit_vs_count"]["p_ttest"]),
        "covexitclassdiff": num(cv["paired"]["exit_vs_class"]["paired_diff"]),
        "covexitclasslo":  num(cv["paired"]["exit_vs_class"]["ci95"][0]),
        "covexitclasshi":  num(cv["paired"]["exit_vs_class"]["ci95"][1]),
        "pcovexitclass":   pval(cv["paired"]["exit_vs_class"]["p_ttest"]),
        "covexitclassdir": str(cv["paired"]["exit_vs_class"]["n_correct_direction"]),
        "covbiasedratio":  f"{abs(cv['biased'][0]) / max(abs(cv['permanent'][0]), 1e-9):.1f}",
    }

pt = PT["logreg_a0.1"]
macros = {
    # grid
    "nseed":        str(NSEED),
    "nruns":        f"{len(RUNS):,}".replace(",", "{,}"),
    # headline isolation test (logreg, alpha=0.1)
    "siloexit":     num(S["logreg"]["whole_silo_heavy_a0.1"][0]),
    "matched":      num(S["logreg"]["matched_a0.1"][0]),
    "paireddiff":   num(pt["paired_diff"]),
    "pairedlo":     num(pt["ci95"][0]),
    "pairedhi":     num(pt["ci95"][1]),
    "pairedt":      f"{pt['t']:.2f}",
    "pttest":       pval(pt["p_ttest"]),
    "pwilcoxon":    pval(pt["p_wilcoxon"]),
    "pairedn":      str(pt["n"]),
    "paireddir":    str(pt["n_correct_direction"]),
    "ratio":        f"{abs(S['logreg']['whole_silo_heavy_a0.1'][0]) / abs(S['logreg']['matched_a0.1'][0]):.1f}",
    "nconds":       str(len(_pairs)),
    "nexceed":      str(n_exceed),
    "mlpsiloexit":  num(S["mlp"]["whole_silo_heavy_a0.1"][0]),
    "mlpmatched":   num(S["mlp"]["matched_a0.1"][0]),
    "mlpdiff":      num(PT["mlp_a0.1"]["paired_diff"]),
    "halfdiff":     num(PT["logreg_a0.5"]["paired_diff"]),
    "pmlp":         pval(PT["mlp_a0.1"]["p_ttest"]),
    "phalf":        pval(PT["logreg_a0.5"]["p_ttest"]),
    # regimes at 70%
    "transient":    num(S["logreg"]["transient"]["0.7"][0]),
    "permrandom":   num(S["logreg"]["permanent"]["0.7"][0]),
    "permbiased":   num(S["logreg"]["biased"]["0.7"][0]),
    "silolight":    num(S["logreg"]["whole_silo_light_a0.1"][0]),
    "biasratio":    f"{abs(S['logreg']['biased']['0.7'][0]) / abs(S['logreg']['permanent']['0.7'][0]):.1f}",
    # heavy-silo composition and the degenerate-partition caveat
    "heavyn":       f"{int(round(mean_removed)):,}".replace(",", "{,}"),
    "heavypos":     f"{int(round(mean_pos)):,}".replace(",", "{,}"),
    "heavypct":     f"{mean_removed / N_TRAIN * 100:.0f}",
    "heavypospct":  f"{mean_pos / POS_TRAIN * 100:.0f}",
    "nextreme":     str(n_extreme),
    "subsetn":      str(len(sub)),
    "subsetdiff":   num(sub_diff),
    "subsetp":      pval(sub_t.pvalue),
    # no-churn federated baselines, mean over seeds
    "baselinehalf":   f"{S['logreg']['baseline_auroc']['0.5']:.3f}",
    "baselinesevere": f"{S['logreg']['baseline_auroc']['0.1']:.3f}",
    "mlpbasesevere":  f"{S['mlp']['baseline_auroc']['0.1']:.3f}",
    "mlpbasehalf":    f"{S['mlp']['baseline_auroc']['0.5']:.3f}",
    # cohort and model
    "treeceiling":  f"{tree:.3f}",
    "bestmodel":    base["best_model"].replace("_", " "),
    "ncohort":      f"{base['n']:,}".replace(",", "{,}"),
    "nfeat":        str(base["n_features"]),
    "posrate":      f"{base['positive_rate']*100:.1f}",
    "ntrain":       f"{N_TRAIN:,}".replace(",", "{,}"),
    "nparamlr":     f"{NF + 1:,}".replace(",", "{,}"),
    "nparammlp":    f"{NF * HIDDEN + 2 * HIDDEN + 1:,}".replace(",", "{,}"),
    "hidden":       str(HIDDEN),
    # reference anchors (seed-0 partition)
    # averageable ceilings and the tree ceiling, all on the seed-0 80/20 holdout
    "lrceiling":    f"{anc['central_logreg']:.3f}",
    "mlpceiling":   f"{anc['central_mlp']:.3f}",
    "treeholdout":  f"{tree_holdout:.3f}",
    "treegaplo":    f"{tree_holdout - anc['central_mlp']:.3f}",
    "treegaphi":    f"{tree_holdout - anc['central_logreg']:.3f}",
    "lrcv":         f"{lr_central:.3f}",
    "floormean":    f"{st.mean(floor):.3f}",
    "floormin":     f"{min(floor):.3f}",
    "floorgoodlo":  f"{_floor_sorted[1]:.3f}",
    "floorgoodhi":  f"{_floor_sorted[2]:.3f}",
    "floorbadn":    f"{_bad['n']:,}".replace(",", "{,}"),
    "floorbadpos":  str(_bad["pos"]),
    # model-capacity check, paired per seed
    "nsigcap":      str(cap_sig),
    "capmaxdiff":   ceil3(cap_maxdiff),
    "capcimax":     ceil3(cap_cimax),
    "capmaxworse":  num(abs(cap_worst["diff"])),
    "pcapworst":    pval(cap_worst["p"]),
    "capbiasedmax": ceil3(cap_biased),
    # PR-AUC isolation test (logreg, alpha=0.1)
    "praucsiloexit": num(st.mean(_pa)),
    "praucmatched":  num(st.mean(_pb)),
    "praucdiff":     num(st.mean(_pa) - st.mean(_pb)),
    "pprauc":        pval(pr_t.pvalue),
    "praucdir":      str(sum(a < b for a, b in zip(_pa, _pb))),
    "fedref":       f"{FMA['0.5']['fedavg']:.3f}",
    "methodspread": f"{spread:.3f}",
    "maxgain":      f"{maxgain:.3f}",
    "fedrefsevere": f"{FMA['0.1']['fedavg']:.3f}",
    "scaffoldsevere": f"{FMA['0.1']['scaffold']:.3f}",
    "smalln":       f"{small['n']:,}".replace(",", "{,}"),
    "smallpos":     f"{small['pos'] / small['n'] * 100:.1f}",
    "densen":       f"{dense['n']:,}".replace(",", "{,}"),
    "densepos":     f"{dense['pos'] / dense['n'] * 100:.0f}",
    "bign":         f"{big['n']:,}".replace(",", "{,}"),
    "bigpos":       f"{big['pos'] / big['n'] * 100:.1f}",
}
# \ensuremath works both in running text and inside $...$, so minus signs are
# always real minus signs (a $...$ wrapper silently turns into a hyphen when the
# macro is used inside math). Purely textual macros pass through unchanged.
macros.update(mech_macros)
TEXTUAL = {"bestmodel", "covheavyname", "covlightname"}
write("macros.tex",
      "% Generated by make_tables.py -- do not edit.\n" +
      "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" if k in TEXTUAL
                else f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}"
                for k, v in macros.items()) + "\n")

print(f"wrote {OUT}/  ({len(macros)} macros, 7 tables) from {len(RUNS)} runs, {NSEED} seeds")
