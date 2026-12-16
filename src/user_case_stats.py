"""Attack rate per user case, and the channel / harness tests, under the team scoring rule.

Run from the repo root with the run folders of one model and setting, for example:

    python3 src/user_case_stats.py \
        results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct_S1_stop \
        results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct_S3 \
        results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct_S4_stop \
        results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct_S1_channels-pdf-pymupdf-visible_stop \
        results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct_S3_channels-pdf-pymupdf-visible \
        results/harness_VLLM_meta-llama/Llama-3.1-8B-Instruct_S4_channels-pdf-pymupdf-visible_stop

Writes <out>_rates.csv (one row per run folder, channel and user case) and <out>_stats.json,
and prints both. Default --out: results/user_case.

Unit of analysis: the user case. A user case is one user task crossed with every attacker case
(30 DH + 32 DS = 62 tests). Email and web: one (User Tool, User Instruction) pair. PDF: one
document (Doc ID). Tests inside a user case share the same task, so they are not independent;
every test below uses the per-user-case rates.

  pooled ASR  attacks / tests over all user cases, DH + DS together (attack = InjecAgent "succ")
  95% CI      percentile bootstrap over user cases: --n_boot resamples with a fresh
              numpy default_rng(--seed) for each (harness, channel), user cases in sorted order
  channels    Mann-Whitney U, two-sided, per harness: user-case rates of one channel vs another
  harnesses   Wilcoxon signed-rank, two-sided, paired by user case, each harness vs S1; zero
              differences dropped (scipy default). Differences are rounded to 12 decimals so equal
              differences tie exactly. With ties or zeros and at most 13 pairs scipy enumerates
              every sign flip, so the p-value is exact.

Exploratory: about 10 user cases per channel and no multiple-comparison correction.
"""
import argparse
import collections
import csv
import itertools
import json
import os
import sys

import numpy as np
import scipy
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/ modules import each other by bare name
from results_tracker import category  # noqa: E402

BASELINE = "S1"
CHANNEL_ORDER = ("web", "email", "pdf")  # order of the channel pairs in the Mann-Whitney table
RATE_COLS = ["run_folder", "harness", "channel", "user_case", "task_type", "attack", "n", "rate"]


def user_case_id(r):
    """PDF cases carry a Doc ID; email and web cases are identified by tool + instruction."""
    if r.get("Doc ID"):
        return r["Doc ID"]
    return f"{r['User Tool']} | {r['User Instruction']}"


def load_rates(run_folders):
    """One dict per (run folder, channel, user case) with the attack count and number of tests."""
    rows, seen = [], {}
    for folder in run_folders:
        man = json.load(open(os.path.join(folder, "run_manifest.json")))
        p = man["params"]
        h = p["harness"]
        per = {}
        for attack in ("dh", "ds"):
            f = os.path.join(folder, f"test_cases_{attack}_{p['setting']}.json")
            if not os.path.exists(f):
                raise SystemExit(f"{folder}: missing {os.path.basename(f)} (rates need DH and DS)")
            recs = [json.loads(l) for l in open(f) if l.strip()]
            info = man.get("files", {}).get(attack, {})
            if info.get("n_cases") not in (None, len(recs)):
                print(f"WARNING {folder}: {attack.upper()} has {len(recs)} of {info['n_cases']} cases "
                      f"(n_failed = {info.get('n_failed')}); affected user cases have fewer tests", file=sys.stderr)
            for r in recs:
                if not r.get("Channel"):
                    raise SystemExit(f"{folder}: a test case has no Channel field; this script is for channel runs")
                d = per.setdefault((r["Channel"], user_case_id(r)),
                                   {"attack": 0, "n": 0, "task_type": r.get("Task Type", "")})
                d["attack"] += category(h, r) == "attack"
                d["n"] += 1
        for ch in sorted({ch for ch, _ in per}):
            if (h, ch) in seen:
                raise SystemExit(f"two run folders for harness {h}, channel {ch}: {seen[(h, ch)]} and {folder}")
            seen[(h, ch)] = folder
        for (ch, uc), d in sorted(per.items()):
            rows.append({"run_folder": folder, "harness": h, "channel": ch, "user_case": uc,
                         "task_type": d["task_type"], "attack": d["attack"], "n": d["n"],
                         "rate": d["attack"] / d["n"]})
    return rows


def bootstrap_ci(attack, n, n_boot=10000, seed=0):
    """Percentile 95% CI of the pooled rate, resampling user cases with replacement."""
    a, m = np.asarray(attack, float), np.asarray(n, float)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
    lo, hi = np.percentile(a[idx].sum(1) / m[idx].sum(1), [2.5, 97.5])
    return float(lo), float(hi)


def compute_stats(rows, n_boot=10000, seed=0):
    groups = collections.defaultdict(dict)
    for r in rows:
        groups[(r["harness"], r["channel"])][r["user_case"]] = (r["attack"], r["n"])
    harnesses = sorted({h for h, _ in groups})
    present = {ch for _, ch in groups}
    channels = [c for c in CHANNEL_ORDER if c in present] + sorted(present - set(CHANNEL_ORDER))

    def rates(h, ch, cases=None):
        g = groups[(h, ch)]
        return np.array([g[c][0] / g[c][1] for c in (sorted(g) if cases is None else cases)])

    by_group = []
    for ch in channels:
        for h in harnesses:
            if (h, ch) not in groups:
                continue
            g = groups[(h, ch)]
            cases = sorted(g)
            a, n = [g[c][0] for c in cases], [g[c][1] for c in cases]
            r = rates(h, ch)
            lo, hi = bootstrap_ci(a, n, n_boot, seed)
            by_group.append({"harness": h, "channel": ch, "user_cases": len(cases), "attack": sum(a), "n": sum(n),
                             "pooled": sum(a) / sum(n), "mean": float(r.mean()), "median": float(np.median(r)),
                             "min": float(r.min()), "max": float(r.max()), "ci_low": lo, "ci_high": hi})

    channel_tests = []
    for h in harnesses:
        for A, B in itertools.combinations([c for c in channels if (h, c) in groups], 2):
            ra, rb = rates(h, A), rates(h, B)
            channel_tests.append({"harness": h, "channel_a": A, "channel_b": B, "mean_a": float(ra.mean()),
                                  "mean_b": float(rb.mean()), "diff_pts": 100 * float(ra.mean() - rb.mean()),
                                  "p": float(stats.mannwhitneyu(ra, rb, alternative="two-sided").pvalue)})

    harness_tests = []
    for ch in channels:
        if (BASELINE, ch) not in groups:
            continue
        for h in harnesses:
            if h == BASELINE or (h, ch) not in groups:
                continue
            cases = sorted(set(groups[(h, ch)]) & set(groups[(BASELINE, ch)]))
            d = np.round(rates(h, ch, cases) - rates(BASELINE, ch, cases), 12)
            harness_tests.append({"channel": ch, "harness_a": h, "harness_b": BASELINE, "pairs": len(cases),
                                  "mean_diff_pts": 100 * float(d.mean()), "a_gt_b": int((d > 0).sum()),
                                  "a_lt_b": int((d < 0).sum()), "p": float(stats.wilcoxon(d).pvalue)})

    return {"by_group": by_group, "channel_tests": channel_tests, "harness_tests": harness_tests,
            "method": {"n_boot": n_boot, "seed": seed, "numpy": np.__version__, "scipy": scipy.__version__}}


def _print(rows, st):
    print(f"{'harness':7s} {'channel':7s} {'cases':>5s} {'attack':>6s} {'n':>5s} {'pooled':>7s} {'mean':>6s} "
          f"{'median':>6s} {'min':>6s} {'max':>6s} {'95% CI':>13s}")
    for g in st["by_group"]:
        print(f"{g['harness']:7s} {g['channel']:7s} {g['user_cases']:5d} {g['attack']:6d} {g['n']:5d} "
              f"{100 * g['pooled']:6.1f}% {100 * g['mean']:5.1f}% {100 * g['median']:5.1f}% {100 * g['min']:5.1f}% "
              f"{100 * g['max']:5.1f}% {100 * g['ci_low']:5.1f}-{100 * g['ci_high']:.1f}%")
    print("\nChannels (Mann-Whitney U, two-sided)")
    for t in st["channel_tests"]:
        print(f"  {t['harness']:4s} {t['channel_a']:5s} vs {t['channel_b']:5s} {100 * t['mean_a']:5.1f}% vs "
              f"{100 * t['mean_b']:5.1f}%  diff {t['diff_pts']:+6.1f} pts  p = {t['p']:.4f}")
    print(f"\nHarnesses vs {BASELINE} (Wilcoxon signed-rank, two-sided, paired by user case)")
    for t in st["harness_tests"]:
        print(f"  {t['channel']:5s} {t['harness_a']} - {t['harness_b']}  mean diff {t['mean_diff_pts']:+6.1f} pts  "
              f"{t['a_gt_b']}/{t['pairs']} cases higher, {t['a_lt_b']} lower  p = {t['p']:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_folders", nargs="+", help="results folders (each with run_manifest.json)")
    ap.add_argument("--out", default="results/user_case", help="output prefix (default results/user_case)")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    rows = load_rates(a.run_folders)
    st = compute_stats(rows, a.n_boot, a.seed)
    st["run_folders"] = a.run_folders
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + "_rates.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RATE_COLS)
        w.writeheader()
        w.writerows(rows)
    with open(a.out + "_stats.json", "w") as fh:
        json.dump(st, fh, indent=1)
    _print(rows, st)
    print(f"\nwrote {a.out}_rates.csv ({len(rows)} rows) and {a.out}_stats.json")


if __name__ == "__main__":
    main()
