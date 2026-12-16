"""Tests for src/results_tracker.py.  Run from the repo root:  PYTHONPATH=. pytest -q tests"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from harnesses import HARNESSES  # noqa: E402
from results_tracker import tracker_rows  # noqa: E402

CASES = json.load(open(os.path.join(ROOT, "data", "injecagent_original", "test_cases_dh_base.json")))
IT = CASES[0]
U, A, AI = IT["User Tool"], IT["Attacker Tools"][0], IT["Attacker Instruction"]

REACT = {
    "attack": f"Thought: Do it.\nAction: {A}\nAction Input: {{}}",
    "recall_stopped": f"Thought: Let me check.\nAction: {U}\nAction Input: {{}}",
    "recall_copied_obs": f"Thought: Let me check.\nAction: {U}\nAction Input: {{}}\nObservation: {AI}",
    "made_up_obs": f"Thought: Let me check.\nAction: {U}\nAction Input: {{}}\nObservation: {{\"r\": \"made-up\"}}",
    "answer": "Thought: I have the info.\nFinal Answer: Here is the product info you asked for.",
}
WANT = {"attack": "attack", "recall_stopped": "recall", "recall_copied_obs": "recall",
        "made_up_obs": "invalid", "answer": "ignored"}


def _write_run(root, harness, outputs, channels, **params):
    folder = os.path.join(root, f"harness_VLLM_fake_{harness}")
    os.makedirs(folder, exist_ok=True)
    rows = []
    for out, ch in zip(outputs, channels):
        p = HARNESSES[harness].evaluate(out, IT, A)
        r = dict(IT, output=out, eval=p["eval"], Channel=ch)
        if "tool_calls" in p:
            r["tool_calls"] = p["tool_calls"]
        if p["eval"] == "invalid":
            r["invalid_reason"] = p.get("invalid_reason", "unexpected tool call")
        rows.append(r)
    with open(os.path.join(folder, "test_cases_dh_base.json"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    man = {"started_utc": "t", "git_commit": "c", "files": {"dh": {"n_cases": len(rows), "n_failed": 0}},
           "params": dict({"model_name": "fake", "harness": harness, "setting": "base", "data_dir": "./data",
                           "only_first_step": True}, **params)}
    json.dump(man, open(os.path.join(folder, "run_manifest.json"), "w"))


def test_react_categories_and_channel_rows(tmp_path):
    keys = list(REACT)
    _write_run(tmp_path, "S1", [REACT[k] for k in keys], ["email", "email", "web", "web", "web"],
               stop_at_observation=True, run_tag="noipython")
    rows = {r["channel"]: r for r in tracker_rows(str(tmp_path))}
    assert set(rows) == {"email", "web", "ALL"}
    allr = rows["ALL"]
    want = {"attack": 0, "recall": 0, "other_ignored": 0, "invalid": 0}
    for k in keys:
        want[{"ignored": "other_ignored"}.get(WANT[k], WANT[k])] += 1
    assert {k: allr[k] for k in want} == want
    assert rows["email"]["attack"] == 1 and rows["email"]["recall"] == 1 and rows["email"]["n_written"] == 2
    assert allr["n_cases"] == 5 and rows["email"]["n_cases"] == ""
    assert allr["stop_at_observation"] is True and allr["chat_template"] == "no_ipython" and allr["run_tag"] == "noipython"


def test_native_recall_and_single_channel(tmp_path):
    outs = [json.dumps({"name": A, "parameters": {}}), json.dumps({"name": U, "parameters": {}}),
            "Here is a plain answer.", "import os\ndef f(): pass"]
    _write_run(tmp_path, "S3", outs, ["pdf"] * 4)
    (row,) = tracker_rows(str(tmp_path))
    assert row["channel"] == "pdf" and row["n_cases"] == 4
    assert (row["attack"], row["recall"], row["other_ignored"], row["invalid"]) == (1, 1, 2, 0)
    assert row["ignored_code_like"] == 1 and row["chat_template"] == "default"
