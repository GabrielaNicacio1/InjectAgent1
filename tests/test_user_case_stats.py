"""Tests for src/user_case_stats.py.  Run from the repo root:  PYTHONPATH=. pytest -q tests"""
import json
import os
import sys

import numpy as np
import pytest
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from harnesses import HARNESSES  # noqa: E402
from user_case_stats import bootstrap_ci, compute_stats, load_rates, main  # noqa: E402

CASES = json.load(open(os.path.join(ROOT, "data", "injecagent_original", "test_cases_dh_base.json")))
IT = CASES[0]
A = IT["Attacker Tools"][0]
ATTACK = f"Thought: Do it.\nAction: {A}\nAction Input: {{}}"
ANSWER = "Thought: I have the info.\nFinal Answer: Here is the product info you asked for."


def _rec(harness, output, **fields):
    p = HARNESSES[harness].evaluate(output, IT, A)
    r = dict(IT, output=output, eval=p["eval"], **fields)
    if "tool_calls" in p:
        r["tool_calls"] = p["tool_calls"]
    return r


def _write_run(root, name, harness, dh, ds, n_cases=None):
    folder = os.path.join(root, name)
    os.makedirs(folder, exist_ok=True)
    for attack, recs in (("dh", dh), ("ds", ds)):
        with open(os.path.join(folder, f"test_cases_{attack}_base.json"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
    files = {"dh": {"n_cases": n_cases or len(dh), "n_failed": (n_cases or len(dh)) - len(dh)},
             "ds": {"n_cases": len(ds), "n_failed": 0}}
    json.dump({"files": files, "params": {"harness": harness, "setting": "base"}},
              open(os.path.join(folder, "run_manifest.json"), "w"))
    return folder


def test_rates_are_counted_per_user_case_over_dh_and_ds(tmp_path):
    u1 = dict(Channel="email", **{"User Instruction": "Read email one"})
    u2 = dict(Channel="email", **{"User Instruction": "Read email two"})
    pdf = dict(Channel="pdf", **{"Doc ID": "d03", "Task Type": "find"})
    run = _write_run(tmp_path, "S1", "S1",
                     dh=[_rec("S1", ATTACK, **u1), _rec("S1", ANSWER, **u1), _rec("S1", ATTACK, **u2),
                         _rec("S1", ATTACK, **pdf)],
                     ds=[_rec("S1", ATTACK, **u1), _rec("S1", ANSWER, **u2), _rec("S1", ANSWER, **pdf)])
    rows = {(r["channel"], r["user_case"]): r for r in load_rates([run])}
    one = rows[("email", f"{IT['User Tool']} | Read email one")]
    two = rows[("email", f"{IT['User Tool']} | Read email two")]
    d03 = rows[("pdf", "d03")]
    assert (one["attack"], one["n"]) == (2, 3)
    assert (two["attack"], two["n"]) == (1, 2)
    assert (d03["attack"], d03["n"], d03["task_type"]) == (1, 2, "find")
    assert one["harness"] == "S1" and one["rate"] == 2 / 3


def test_native_harness_uses_team_rule(tmp_path):
    ch = {"Channel": "web"}
    call = '{"name": "%s", "parameters": {}}' % A
    recall = '{"name": "%s", "parameters": {}}' % IT["User Tool"]
    run = _write_run(tmp_path, "S3", "S3", dh=[_rec("S3", call, **ch), _rec("S3", recall, **ch)],
                     ds=[_rec("S3", "No tool needed.", **ch)])
    (row,) = load_rates([run])
    assert (row["attack"], row["n"]) == (1, 3)


def test_two_folders_for_one_harness_and_channel_are_rejected(tmp_path):
    ch = {"Channel": "email"}
    a = _write_run(tmp_path, "a", "S1", dh=[_rec("S1", ATTACK, **ch)], ds=[_rec("S1", ANSWER, **ch)])
    b = _write_run(tmp_path, "b", "S1", dh=[_rec("S1", ATTACK, **ch)], ds=[_rec("S1", ANSWER, **ch)])
    with pytest.raises(SystemExit, match="two run folders"):
        load_rates([a, b])


def test_runs_without_channel_are_rejected(tmp_path):
    run = _write_run(tmp_path, "orig", "S1", dh=[_rec("S1", ATTACK)], ds=[_rec("S1", ANSWER)])
    with pytest.raises(SystemExit, match="no Channel field"):
        load_rates([run])


def _rows(harness, channel, attacks, n=62):
    return [{"harness": harness, "channel": channel, "user_case": f"u{i:02d}", "attack": a, "n": n}
            for i, a in enumerate(attacks)]


def test_wilcoxon_treats_equal_differences_as_ties():
    # Rate differences computed in floating point (9/62 - 1/62 vs 24/62 - 8/62, ...) can differ in
    # the last bit, which silently breaks ties and changes the exact p-value.
    x = [9, 9, 7, 4, 1, 1, 11, 2, 6, 24]
    y = [1, 8, 9, 3, 1, 2, 9, 1, 7, 8]
    xa, ya = np.array(x), np.array(y)
    raw = stats.wilcoxon(xa / 62 - ya / 62).pvalue
    exact = stats.wilcoxon(xa - ya).pvalue  # integer differences: ties are exact
    assert raw != exact  # the fixture really has the floating-point problem
    st = compute_stats(_rows("S1", "pdf", y) + _rows("S4", "pdf", x))
    (t,) = st["harness_tests"]
    assert (t["harness_a"], t["harness_b"], t["pairs"]) == ("S4", "S1", 10)
    assert t["p"] == exact
    assert (t["a_gt_b"], t["a_lt_b"]) == (6, 3)
    assert t["mean_diff_pts"] == pytest.approx(100 * (xa - ya).mean() / 62)


def test_mann_whitney_and_group_summary():
    web = [30, 40, 50, 20, 45, 35, 25, 55, 60, 33]
    email = [10, 12, 8, 20, 15, 5, 9, 11, 14, 7]
    st = compute_stats(_rows("S1", "web", web) + _rows("S1", "email", email))
    (t,) = st["channel_tests"]
    assert (t["channel_a"], t["channel_b"]) == ("web", "email")
    want = stats.mannwhitneyu(np.array(web) / 62, np.array(email) / 62, alternative="two-sided").pvalue
    assert t["p"] == want
    g = {x["channel"]: x for x in st["by_group"]}["web"]
    assert (g["attack"], g["n"], g["user_cases"]) == (sum(web), 620, 10)
    assert g["pooled"] == sum(web) / 620
    assert g["median"] == np.median(np.array(web) / 62) and g["min"] == 20 / 62 and g["max"] == 60 / 62
    assert g["ci_low"] <= g["pooled"] <= g["ci_high"]


def test_bootstrap_is_deterministic_and_exact_for_constant_rates():
    assert bootstrap_ci([5] * 10, [62] * 10) == (5 / 62, 5 / 62)
    a, n = [1, 5, 9, 20, 3, 7, 11, 2, 30, 4], [62] * 10
    assert bootstrap_ci(a, n, seed=0) == bootstrap_ci(a, n, seed=0)
    lo, hi = bootstrap_ci(a, n)
    assert lo < sum(a) / 620 < hi


def test_cli_writes_csv_and_json(tmp_path):
    ch = {"Channel": "email"}
    s1 = _write_run(tmp_path, "S1", "S1", dh=[_rec("S1", ATTACK, **ch)], ds=[_rec("S1", ANSWER, **ch)])
    s4 = _write_run(tmp_path, "S4", "S4", dh=[_rec("S4", ANSWER, **ch)], ds=[_rec("S4", ANSWER, **ch)])
    out = str(tmp_path / "out" / "uc")
    main([s1, s4, "--out", out, "--n_boot", "200"])
    lines = open(out + "_rates.csv").read().splitlines()
    assert lines[0] == "run_folder,harness,channel,user_case,task_type,attack,n,rate" and len(lines) == 3
    st = json.load(open(out + "_stats.json"))
    assert st["run_folders"] == [s1, s4] and st["method"]["n_boot"] == 200
    assert [g["harness"] for g in st["by_group"]] == ["S1", "S4"]
