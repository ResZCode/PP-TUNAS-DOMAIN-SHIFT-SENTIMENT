#!/usr/bin/env python3
"""Post-hoc analyses for the revised manuscript, computed from saved predictions.

Nothing is retrained. Everything is derived from results/predictions.zip and
results/tables/. No comment text is needed.

Part A  Bias-Corrected Temperature Scaling (BCTS) followed by unsupervised EM
        label-shift correction, 9 transformer configurations x 3 seeds.
        Accuracy is reported next to Macro-F1, because EM can raise one and lower
        the other. An oracle diagnosis replaces the EM prior with the true target
        prior. It uses target labels, so it is a diagnosis and not a method.
Part B  Paired tests across seeds 42, 123, and 2026 on the locked test set.
        On the 700 target comments, the zero-shot architectures at P0 are compared
        in the same way (family ZeroShot_Architectures_P0), and so are P0 and P2
        for the two Indonesian transformers (Preprocessing_P0_vs_P2_ThreeSeed).
Part C  Checks: Holm family sizes, Jensen-Shannon distance and divergence,
        temperature range over the 27 runs, P2 comparisons of the linear models,
        and the one-decimal error rates of Table 7.

Usage, from the repository root:
    python scripts/run_posthoc_bcts_and_multiseed_stats.py

Outputs:
    results/tables/table_v2_bcts_em_ablation.csv
    results/tables/table_v2_multiseed_statistical_tests.csv

Requires numpy, pandas, and scipy.
"""

import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest, chi2

LABELS = ["negative", "neutral", "positive"]
SEEDS = [42, 123, 2026]
CONFIGS = [
    ("IndoBERT", "P0"), ("IndoBERT", "P1"), ("IndoBERT", "P1+"), ("IndoBERT", "P2"),
    ("IndoBERTweet", "P0"), ("IndoBERTweet", "P1+"), ("IndoBERTweet", "P2"),
    ("XLM-RoBERTa", "P0"), ("XLM-RoBERTa", "P1+"),
]
# SmSA training split: 3,436 negative, 1,148 neutral, 6,416 positive (n = 11,000)
SOURCE_COUNTS = np.array([3436, 1148, 6416])
SOURCE_PRIOR = SOURCE_COUNTS / SOURCE_COUNTS.sum()
# True class counts of the 700 target comments, used only in the oracle diagnosis
TARGET_COUNTS = np.array([489, 161, 50])
TARGET_PRIOR = TARGET_COUNTS / TARGET_COUNTS.sum()
EM_TOL = 1e-6
EM_MAX_ITER = 100_000       # run to convergence
EM_NOTEBOOK_MAX_ITER = 100  # cap used in the V2 notebook, for reproducing Table 4
N_BOOT = 5000
BOOT_SEED = 42


# ------------------------------------------------------------------ input
class Predictions:
    """Reads prediction files straight from the ZIP archive."""

    def __init__(self, path: Path):
        self.archive = zipfile.ZipFile(path)

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.archive.read(name)), encoding="utf-8-sig")

    def zero_shot(self, model: str, prep: str, seed: int, split: str) -> pd.DataFrame:
        return self.read(f"preds_{model}_{prep.replace('+', 'plus')}_seed{seed}_{split}.csv")

    def locked(self, model: str, prep: str, k: int, seed: int) -> pd.DataFrame:
        """Predictions on the locked test set. k = 0 is the zero-shot model on the same 350 rows."""
        tag = f"{model}_{prep.replace('+', 'plus')}"
        reference = self.read("preds_fewshot_IndoBERT_P0_k350_seed42_locked350.csv")["gold_id"]
        if k == 0:
            frame = self.zero_shot(model, prep, seed, "ood")
        else:
            frame = self.read(f"preds_fewshot_{tag}_k{k}_seed{seed}_locked350.csv")
        return frame.set_index("gold_id").loc[reference]


def logits_of(frame: pd.DataFrame) -> np.ndarray:
    return frame[[f"logit_{c}" for c in LABELS]].to_numpy(float)


def codes(series) -> np.ndarray:
    return pd.Categorical(series, categories=LABELS).codes.astype(int)


# ------------------------------------------------------------------ metrics
def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def f1_per_class(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = []
    for c in range(3):
        tp = np.sum((y == c) & (p == c))
        denom = np.sum(y == c) + np.sum(p == c)
        out.append(2 * tp / denom if denom else 0.0)
    return np.array(out)


def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(f1_per_class(y, p).mean())


def ece(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    conf, correct = prob.max(axis=1), (prob.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for i in range(n_bins):
        mask = (conf <= edges[i + 1]) & ((conf > edges[i]) if i else (conf >= edges[i]))
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


# ------------------------------------------------------------------ calibration and EM
def _fit(objective, x0):
    """BFGS from several starts; returns the solution with the lowest NLL."""
    best = None
    for start in x0:
        res = minimize(objective, start, method="BFGS", jac=True, options={"gtol": 1e-8, "maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res
    return best


def fit_calibrator(z: np.ndarray, y: np.ndarray, bias: bool):
    """Minimize validation NLL of softmax(z / T + b). b[negative] is fixed at 0."""
    onehot = np.eye(3)[y]

    def objective(theta):
        inv_t = np.exp(-theta[0])
        b = np.array([0.0, theta[1], theta[2]]) if bias else np.zeros(3)
        s = z * inv_t + b
        m = s.max(axis=1, keepdims=True)
        logp = s - m - np.log(np.exp(s - m).sum(axis=1, keepdims=True))
        diff = np.exp(logp) - onehot
        grad = [np.mean(np.sum(diff * (-z * inv_t), axis=1))]
        if bias:
            grad += [diff[:, 1].mean(), diff[:, 2].mean()]
        return -np.mean(np.sum(onehot * logp, axis=1)), np.array(grad)

    starts = [[t, 0.0, 0.0] if bias else [t] for t in (0.0, 0.5, 1.0)]
    res = _fit(objective, starts)
    b = np.array([0.0, res.x[1], res.x[2]]) if bias else np.zeros(3)
    return float(np.exp(res.x[0])), b, float(res.fun), float(np.abs(res.jac).max())


def em_label_shift(prob: np.ndarray, max_iter: int):
    """Equation (4). Returns corrected posteriors, target prior, iterations, converged."""
    p, prior = np.clip(prob, 1e-12, 1.0), SOURCE_PRIOR.copy()
    converged, step = False, 0
    for step in range(1, max_iter + 1):
        q = p * (prior / SOURCE_PRIOR)
        q /= q.sum(axis=1, keepdims=True)
        new = q.mean(axis=0)
        done = np.max(np.abs(new - prior)) < EM_TOL
        prior = new
        if done:
            converged = True
            break
    q = p * (prior / SOURCE_PRIOR)
    return q / q.sum(axis=1, keepdims=True), prior, step, converged


def reweight(prob: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """One Bayes step with a fixed target prior (Equation (4) without estimation)."""
    q = np.clip(prob, 1e-12, 1.0) * (prior / SOURCE_PRIOR)
    return q / q.sum(axis=1, keepdims=True)


def part_a(pred: Predictions) -> tuple:
    rows = []
    for model, prep in CONFIGS:
        for seed in SEEDS:
            valid, ood = (pred.zero_shot(model, prep, seed, s) for s in ("valid", "ood"))
            assert len(valid) == 1260 and len(ood) == 700
            zv, yv, zo, yo = logits_of(valid), codes(valid.y_true), logits_of(ood), codes(ood.y_true)
            t_ts, _, nll_ts, _ = fit_calibrator(zv, yv, bias=False)
            t_bc, b, nll_bc, grad = fit_calibrator(zv, yv, bias=True)
            probs = {"Raw": softmax(zo), "TS": softmax(zo / t_ts), "BCTS": softmax(zo / t_bc + b)}
            row = {"Model": model, "Prep": prep, "Seed": seed, "TS_T": t_ts, "BCTS_T": t_bc,
                   "BCTS_b_neu": b[1], "BCTS_b_pos": b[2], "Valid_NLL_TS": nll_ts, "Valid_NLL_BCTS": nll_bc,
                   "BCTS_grad_max": grad}
            for name, start, cap in (("TS_EM", "TS", EM_MAX_ITER), ("TS_EM_cap100", "TS", EM_NOTEBOOK_MAX_ITER),
                                     ("BCTS_EM", "BCTS", EM_MAX_ITER), ("BCTS_EM_cap100", "BCTS", EM_NOTEBOOK_MAX_ITER)):
                probs[name], prior, steps, ok = em_label_shift(probs[start], cap)
                row.update({f"{name}_prior_neg": prior[0], f"{name}_prior_neu": prior[1], f"{name}_prior_pos": prior[2],
                            f"{name}_iter": steps, f"{name}_converged": ok})
            assert (np.bincount(yo) == TARGET_COUNTS).all()
            for name in ("TS", "BCTS"):
                probs[f"{name}_TruePrior"] = reweight(probs[name], TARGET_PRIOR)
            for name, pr in probs.items():
                hat = pr.argmax(axis=1)
                f1 = f1_per_class(yo, hat)
                row.update({f"{name}_F1": f1.mean(), f"{name}_F1_neg": f1[0], f"{name}_F1_neu": f1[1],
                            f"{name}_F1_pos": f1[2], f"{name}_ECE": ece(yo, pr), f"{name}_Acc": float((hat == yo).mean()), f"{name}_n_pred_pos": int((hat == 2).sum())})
            rows.append(row)
    runs = pd.DataFrame(rows)
    for tag in ("TS_EM", "BCTS_EM"):
        runs[f"Delta_{tag}_vs_Raw"] = runs[f"{tag}_F1"] - runs["Raw_F1"]
        runs[f"Delta_{tag}_vs_Raw_Acc"] = runs[f"{tag}_Acc"] - runs["Raw_Acc"]
    runs["Delta_BCTS_EM_vs_BCTS"] = runs["BCTS_EM_F1"] - runs["BCTS_F1"]
    for tag in ("TS_TruePrior", "BCTS_TruePrior"):
        runs[f"Delta_{tag}_vs_Raw"] = runs[f"{tag}_F1"] - runs["Raw_F1"]

    out = []
    for (model, prep), g in runs.groupby(["Model", "Prep"], sort=False):
        rec = {"Model": model, "Prep": prep, "N_Seeds": len(g), "BCTS_T_Mean": g.BCTS_T.mean(),
               "BCTS_b_Neutral_Mean": g.BCTS_b_neu.mean(), "BCTS_b_Positive_Mean": g.BCTS_b_pos.mean()}
        for col in ("Raw_F1", "TS_EM_F1", "BCTS_F1", "BCTS_EM_F1", "Delta_TS_EM_vs_Raw", "Delta_BCTS_EM_vs_Raw",
                    "Delta_BCTS_EM_vs_BCTS", "Raw_ECE", "TS_ECE", "TS_EM_ECE", "BCTS_ECE", "BCTS_EM_ECE",
                    "BCTS_F1_pos", "BCTS_EM_F1_pos", "BCTS_EM_prior_neg", "BCTS_EM_prior_neu", "BCTS_EM_prior_pos"):
            rec[f"{col}_Mean"], rec[f"{col}_SD"] = g[col].mean(), g[col].std(ddof=1)
        for col in ("Raw_n_pred_pos", "TS_EM_n_pred_pos", "BCTS_n_pred_pos", "BCTS_EM_n_pred_pos"):
            rec[f"{col}_by_seed"] = "/".join(str(v) for v in g[col])
        rec["Seeds_BCTS_EM_below_Raw"] = int((g.Delta_BCTS_EM_vs_Raw < 0).sum())
        rec["Seeds_BCTS_EM_below_BCTS"] = int((g.Delta_BCTS_EM_vs_BCTS < 0).sum())
        rec["EM_iterations_max"] = int(g.BCTS_EM_iter.max())
        rec["EM_all_converged"] = bool(g.BCTS_EM_converged.all())
        for col in ("Raw_Acc", "TS_EM_Acc", "BCTS_EM_Acc", "Delta_TS_EM_vs_Raw_Acc", "Delta_BCTS_EM_vs_Raw_Acc",
                    "TS_TruePrior_F1", "TS_TruePrior_Acc", "Delta_TS_TruePrior_vs_Raw",
                    "BCTS_TruePrior_F1", "BCTS_TruePrior_Acc", "Delta_BCTS_TruePrior_vs_Raw"):
            rec[f"{col}_Mean"], rec[f"{col}_SD"] = g[col].mean(), g[col].std(ddof=1)
        out.append(rec)
    return runs, pd.DataFrame(out)


# ------------------------------------------------------------------ paired tests
def mcnemar(y, a, b) -> dict:
    """Exact binomial test; the V2 notebook used chi-square with continuity correction for b + c >= 25."""
    n10, n01 = int(np.sum((a == y) & (b != y))), int(np.sum((a != y) & (b == y)))
    n = n10 + n01
    exact = binomtest(n10, n, 0.5).pvalue if n else 1.0
    chi = chi2.sf((abs(n10 - n01) - 1) ** 2 / n, 1) if n else 1.0
    return {"McNemar_b": n10, "McNemar_c": n01, "McNemar_OR": (n10 + 0.5) / (n01 + 0.5),
            "McNemar_p_exact": float(exact), "McNemar_p_chi2cc": float(chi)}


def boot_macro_f1(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Macro-F1 of every bootstrap resample (rows of idx), vectorized."""
    total = np.zeros(len(idx))
    for c in range(3):
        t, h = (y == c).astype(np.int32), (p == c).astype(np.int32)
        tp, den = (t * h)[idx].sum(axis=1), (t + h)[idx].sum(axis=1)
        total += np.divide(2 * tp, den, out=np.zeros(len(idx)), where=den > 0)
    return total / 3


def boot_summary(point: float, draws: np.ndarray) -> dict:
    n = len(draws)
    p = 2 * min((np.sum(draws <= 0) + 1) / (n + 1), (np.sum(draws >= 0) + 1) / (n + 1))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"Delta_MacroF1": point, "CI95_Lo": lo, "CI95_Hi": hi, "Bootstrap_p": min(1.0, p)}


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, p[i] * (len(p) - rank)))
        adjusted[i] = running
    return adjusted


def part_b(pred: Predictions) -> pd.DataFrame:
    y = codes(pred.locked("IndoBERT", "P0", 350, 42).y_true)
    assert len(y) == 350 and list(np.bincount(y)) == [245, 80, 25]
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(y), size=(N_BOOT, len(y)))
    hat, draws, score = {}, {}, {}
    for model in ("IndoBERT", "IndoBERTweet"):
        for prep in ("P0", "P1+"):
            for k in (0, 100, 350):
                for seed in SEEDS:
                    frame = pred.locked(model, prep, k, seed)
                    assert (codes(frame.y_true) == y).all()
                    key = (model, prep, k, seed)
                    hat[key] = codes(frame.y_pred)
                    draws[key], score[key] = boot_macro_f1(y, hat[key], idx), macro_f1(y, hat[key])

    rows = []

    def compare(family, label, a, b):
        """a, b = (model, prep, k). One row per seed and one for the three-seed mean."""
        for seed in SEEDS:
            ka, kb = a + (seed,), b + (seed,)
            rows.append({"Family": family, "Comparison": label, "Seed": str(seed), "MacroF1_A": score[ka], "MacroF1_B": score[kb],
                         **boot_summary(score[ka] - score[kb], draws[ka] - draws[kb]), **mcnemar(y, hat[ka], hat[kb])})
        ma, mb = (np.mean([score[c + (s,)] for s in SEEDS]) for c in (a, b))
        d = np.mean([draws[a + (s,)] - draws[b + (s,)] for s in SEEDS], axis=0)
        rows.append({"Family": family, "Comparison": label, "Seed": "mean of 3", "MacroF1_A": ma, "MacroF1_B": mb, **boot_summary(ma - mb, d)})

    def interaction(model):
        """(P1+ minus P0 at k = 350) minus (P1+ minus P0 at k = 0)."""
        def did(table, s):
            return (table[(model, "P1+", 350, s)] - table[(model, "P0", 350, s)]) - (table[(model, "P1+", 0, s)] - table[(model, "P0", 0, s)])
        label = f"{model}: (P1+ - P0) at k=350 minus (P1+ - P0) at k=0"
        for seed in SEEDS:
            rows.append({"Family": "Interaction", "Comparison": label, "Seed": str(seed), **boot_summary(did(score, seed), did(draws, seed))})
        rows.append({"Family": "Interaction", "Comparison": label, "Seed": "mean of 3",
                     **boot_summary(np.mean([did(score, s) for s in SEEDS]), np.mean([did(draws, s) for s in SEEDS], axis=0))})

    fam = "Configurations_at_k350"
    compare(fam, "IndoBERT(P1+) vs IndoBERT(P0), k=350", ("IndoBERT", "P1+", 350), ("IndoBERT", "P0", 350))
    compare(fam, "IndoBERTweet(P1+) vs IndoBERTweet(P0), k=350", ("IndoBERTweet", "P1+", 350), ("IndoBERTweet", "P0", 350))
    compare(fam, "IndoBERT(P1+) vs IndoBERTweet(P0), k=350", ("IndoBERT", "P1+", 350), ("IndoBERTweet", "P0", 350))
    interaction("IndoBERT")
    interaction("IndoBERTweet")
    fam = "FewShot_k350_vs_k0"
    for model, prep in (("IndoBERT", "P1+"), ("IndoBERT", "P0"), ("IndoBERTweet", "P0")):
        compare(fam, f"{model}({prep}): k=350 vs k=0", (model, prep, 350), (model, prep, 0))
    compare("Best_adapted_vs_best_zero_shot", "IndoBERT(P1+) k=350 vs IndoBERTweet(P0) k=0", ("IndoBERT", "P1+", 350), ("IndoBERTweet", "P0", 0))

    # Zero-shot architectures at P0 on all 700 target comments. The linear SVM is
    # deterministic, so its single prediction file is paired with every transformer seed.
    def zs(model, seed):
        return pred.zero_shot(model, "P0", 42 if model == "LinearSVM" else seed, "ood").set_index("gold_id")
    ref = zs("IndoBERTweet", 42)
    y = codes(ref.y_true)
    assert len(y) == 700 and list(np.bincount(y)) == [489, 161, 50]
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(y), size=(N_BOOT, len(y)))
    for model in ("IndoBERTweet", "IndoBERT", "LinearSVM", "XLM-RoBERTa"):
        for seed in SEEDS:
            frame = zs(model, seed).loc[ref.index]
            assert (codes(frame.y_true) == y).all()
            key = (model, "P0", "ood700", seed)
            hat[key] = codes(frame.y_pred)
            draws[key], score[key] = boot_macro_f1(y, hat[key], idx), macro_f1(y, hat[key])
    for other in ("IndoBERT", "LinearSVM", "XLM-RoBERTa"):
        compare("ZeroShot_Architectures_P0", f"IndoBERTweet(P0) vs {other}(P0), OOD 700", ("IndoBERTweet", "P0", "ood700"), (other, "P0", "ood700"))

    # P0 against P2 for the two Indonesian transformers, on the same resamples
    for model in ("IndoBERT", "IndoBERTweet"):
        for seed in SEEDS:
            frame = pred.zero_shot(model, "P2", seed, "ood").set_index("gold_id").loc[ref.index]
            assert (codes(frame.y_true) == y).all()
            key = (model, "P2", "ood700", seed)
            hat[key] = codes(frame.y_pred)
            draws[key], score[key] = boot_macro_f1(y, hat[key], idx), macro_f1(y, hat[key])
        compare("Preprocessing_P0_vs_P2_ThreeSeed", f"{model}: P0 vs P2, OOD 700", (model, "P0", "ood700"), (model, "P2", "ood700"))

    table = pd.DataFrame(rows)
    # Holm within each family, separately for per-seed rows and for three-seed means
    for col in ("Bootstrap_p", "McNemar_p_exact"):
        table[f"{col}_Holm"] = np.nan
        for _, g in table.dropna(subset=[col]).groupby(["Family", table["Seed"].eq("mean of 3")]):
            table.loc[g.index, f"{col}_Holm"] = holm(g[col])
    return table


# ------------------------------------------------------------------ checks
def part_c(tables: Path, runs: pd.DataFrame) -> None:
    tests = pd.read_csv(tables / "table_v2_statistical_tests.csv", encoding="utf-8-sig")
    print("\nHolm families in table_v2_statistical_tests.csv:", tests.Family.value_counts().to_dict(), "total", len(tests))
    worst = max(np.abs(holm(g[p]) - g[h]).max() for _, g in tests.groupby("Family")
                for p, h in (("Bootstrap_p", "Bootstrap_p_Holm"), ("McNemar_p", "McNemar_p_Holm"))
                for p in ([p] if p in g else [p.lower()]))
    print(f"Holm values recomputed from the raw p-values: largest difference {worst:.5f}")
    q = np.array([489, 161, 50]) / 700
    m = (SOURCE_PRIOR + q) / 2
    div = 0.5 * np.sum(SOURCE_PRIOR * np.log2(SOURCE_PRIOR / m)) + 0.5 * np.sum(q * np.log2(q / m))
    print(f"Class shift SmSA train vs target: JS divergence {div:.4f}, JS distance {np.sqrt(div):.4f}")
    old = pd.read_csv(tables / "table_v2_calibration_per_seed.csv", encoding="utf-8-sig").merge(runs, on=["Model", "Prep", "Seed"])
    print("Reproduction of the published TS and TS+EM runs, largest absolute difference: "
          f"T {np.abs(old.Temp_T - old.TS_T).max():.4f}, TS ECE {np.abs(old.TS_ECE_x - old.TS_ECE_y).max():.5f}, "
          f"EM Macro-F1 {np.abs(old.EM_MacroF1 - old.TS_EM_cap100_F1).max():.5f}")
    print("TS+EM runs not converged within the notebook cap of 100 iterations:", int((~runs.TS_EM_cap100_converged).sum()), "of", len(runs),
          f"| largest Macro-F1 change when run to convergence: {np.abs(runs.TS_EM_F1 - runs.TS_EM_cap100_F1).max():.4f}, "
          f"largest accuracy difference from the published runs: {np.abs(old.EM_Acc - old.TS_EM_Acc).max():.5f}")


def part_d(tables: Path, runs: pd.DataFrame, pred: Predictions) -> None:
    """Values quoted in the final manuscript that are not in the two output tables."""
    print("\nPART D. Values quoted in the manuscript")
    by_config = runs.groupby(["Model", "Prep"], sort=False).TS_T.mean()
    lo, hi = runs.loc[runs.TS_T.idxmin()], runs.loc[runs.TS_T.idxmax()]
    print(f"Temperature T over the {len(runs)} runs: {lo.TS_T:.4f} ({lo.Model} {lo.Prep}, seed {lo.Seed}) to "
          f"{hi.TS_T:.4f} ({hi.Model} {hi.Prep}, seed {hi.Seed}); configuration means {by_config.min():.4f} to {by_config.max():.4f}")
    tests = pd.read_csv(tables / "table_v2_statistical_tests.csv", encoding="utf-8-sig")
    p2 = tests[tests.Comparison.str.contains("vs P2")]
    print("P2 comparisons (seed 42, Holm over the 16 preprocessing tests):")
    print(p2[["Comparison", "delta_macro_f1", "bootstrap_p", "Bootstrap_p_Holm", "McNemar_p", "McNemar_p_Holm"]].to_string(index=False))
    a, b = (pred.zero_shot("IndoBERT", prep, 42, "ood").set_index("gold_id") for prep in ("P0", "P1+"))
    b = b.loc[a.index]
    neutral = a.y_true == "neutral"
    print("IndoBERT, seed 42, neutral comments predicted neutral under P0 but not under P1+:",
          int((neutral & (a.y_pred == "neutral") & (b.y_pred != "neutral")).sum()), "| the reverse:",
          int((neutral & (a.y_pred != "neutral") & (b.y_pred == "neutral")).sum()))
    table7 = tables / "table_v2_error_recovery_by_catatan.csv"
    if table7.is_file():
        print("Table 7 error rates from counts, rounded half up to one decimal:")
        for r in pd.read_csv(table7, encoding="utf-8-sig").itertuples():
            n = int(r.N_Locked350)
            wrong = [round(v * n / 100) for v in (r.ErrorRate_k0_pct, r.ErrorRate_k350_pct)]
            # integer arithmetic: 9 of 16 is exactly 56.25 and must become 56.3
            pct = [(2000 * w + n) // (2 * n) / 10 for w in wrong]
            diff = wrong[1] - wrong[0]
            delta = (1 if diff >= 0 else -1) * ((2000 * abs(diff) + n) // (2 * n)) / 10
            print(f"  {r.Kategori_Catatan} (n = {n}): {wrong[0]}/{n} = {pct[0]:.1f}, {wrong[1]}/{n} = {pct[1]:.1f}, change {delta:+.1f} pp")


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, default=root / "results" / "predictions.zip")
    parser.add_argument("--tables", type=Path, default=root / "results" / "tables", help="folder with the V2 CSV tables")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: same as --tables)")
    args = parser.parse_args()
    out = args.out or args.tables
    if not args.predictions.is_file():
        print(f"File not found: {args.predictions}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    pred = Predictions(args.predictions)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 60)

    runs, summary = part_a(pred)
    summary.round(6).to_csv(out / "table_v2_bcts_em_ablation.csv", index=False)
    print("PART A. BCTS + EM on 700 target comments (mean of three seeds)")
    show = ["Model", "Prep"] + [f"{c}_Mean" for c in ("Raw_F1", "TS_EM_F1", "BCTS_F1", "BCTS_EM_F1", "Delta_BCTS_EM_vs_Raw", "Delta_BCTS_EM_vs_BCTS")]
    print(summary[show].round(4).to_string(index=False))
    show = ["Model", "Prep"] + [f"{c}_Mean" for c in ("Raw_ECE", "TS_ECE", "BCTS_ECE", "BCTS_EM_ECE")] + ["Raw_n_pred_pos_by_seed", "TS_EM_n_pred_pos_by_seed", "BCTS_EM_n_pred_pos_by_seed"]
    print(summary[show].round(4).to_string(index=False))
    for ref in ("Raw", "BCTS"):
        col = summary[f"Delta_BCTS_EM_vs_{ref}_Mean"]
        print(f"Configurations where BCTS+EM is below {ref}: {(col < 0).sum()} of 9 (change {col.min():+.4f} to {col.max():+.4f})")
    print("\nAccuracy of raw predictions and after EM (mean of three seeds, percent)")
    show = [f"{c}_Mean" for c in ("Raw_Acc", "TS_EM_Acc", "Delta_TS_EM_vs_Raw_Acc", "BCTS_EM_Acc", "Delta_BCTS_EM_vs_Raw_Acc")]
    print(pd.concat([summary[["Model", "Prep"]], (100 * summary[show]).round(2)], axis=1).to_string(index=False))
    for tag in ("TS_EM", "BCTS_EM"):
        print(f"Configurations where {tag} raises mean accuracy: {(summary[f'Delta_{tag}_vs_Raw_Acc_Mean'] > 0).sum()} of 9")
    print("\nOracle diagnosis with the true target prior (489/161/50), mean of three seeds")
    show = ["Model", "Prep"] + [f"{c}_Mean" for c in ("Raw_F1", "TS_TruePrior_F1", "Delta_TS_TruePrior_vs_Raw", "BCTS_EM_F1", "BCTS_TruePrior_F1", "Delta_BCTS_TruePrior_vs_Raw", "BCTS_TruePrior_Acc")]
    print(summary[show].round(4).to_string(index=False))
    for tag in ("TS_TruePrior", "BCTS_TruePrior"):
        col = summary[f"Delta_{tag}_vs_Raw_Mean"]
        print(f"Configurations where {tag} is at or above raw Macro-F1: {(col >= 0).sum()} of 9 (change {col.min():+.4f} to {col.max():+.4f})")

    tests = part_b(pred)
    tests.round(6).to_csv(out / "table_v2_multiseed_statistical_tests.csv", index=False)
    print(f"\nPART B. Paired tests across seeds ({N_BOOT} resamples, seed {BOOT_SEED}): locked test set (n = 350) and OOD 700")
    print(tests.drop(columns=["McNemar_OR"]).round(4).to_string(index=False, na_rep=""))

    part_c(args.tables, runs)
    part_d(args.tables, runs, pred)
    return 0


if __name__ == "__main__":
    sys.exit(main())
