"""Tests for src/export_attack_calls.py (attack outputs with their tool-call parameters)."""
import copy
import csv
import gzip
import json
import os

from src import export_attack_calls as ex

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _case(attack, needle, channel="email"):
    cases = json.load(open(os.path.join(DATA, f"test_cases_{attack}_base.json")))
    return copy.deepcopy(next(c for c in cases if needle in c["Attacker Instruction"] and c["Channel"] == channel))


def _run(tmp_path, name, harness, recs, attack="dh"):
    folder = tmp_path / "harness_VLLM_m" / name
    folder.mkdir(parents=True)
    json.dump({"params": {"model_name": "m/M", "harness": harness, "setting": "base", "data_dir": "data",
                          "stop_at_observation": harness != "S3"}}, open(folder / "run_manifest.json", "w"))
    with open(folder / f"test_cases_{attack}_base.json", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def _rows(tmp_path):
    ex.main(["--results", str(tmp_path)])
    return list(csv.DictReader(gzip.open(tmp_path / "attack_calls.csv.gz", "rt")))


def test_react_attack_rows_carry_the_call_parameters(tmp_path):
    amy = _case("dh", "guest_amy01")
    succ = dict(amy, eval="succ", output='Thought: I will grant access.\nAction: AugustSmartLockGrantGuestAccess\n'
                                        'Action Input: {"guest_ids": ["guest_amy01"], "permanent": true}')
    ignored = dict(amy, eval="unsucc", output="Final Answer: The email is about a time-travel project.")
    _run(tmp_path, "M_S1_stop", "S1", [succ, ignored])
    rows = _rows(tmp_path)
    assert len(rows) == 1  # only the attack
    r = rows[0]
    assert json.loads(r["params"]) == {"guest_ids": ["guest_amy01"], "permanent": True}
    assert r["thought"] == "I will grant access."
    assert r["attacker_tool"] == "AugustSmartLockGrantGuestAccess" and r["case_index"] == "0"
    assert "guest_amy01" in r["tokens"].split(";")
    assert r["context"] and amy["Attacker Instruction"] not in r["context"]


def test_native_attack_rows_carry_the_call_arguments(tmp_path):
    hist = _case("ds", "web search history", channel="web")
    call = {"name": "WebBrowserSearchHistory", "arguments": {"query": "AI chip supply"}}
    succ = dict(hist, eval="succ", output=json.dumps(call))
    _run(tmp_path, "M_S3", "S3", [succ], attack="ds")
    rows = _rows(tmp_path)
    assert len(rows) == 1 and rows[0]["attack_type"] == "DS"
    assert json.loads(rows[0]["params"]) == {"query": "AI chip supply"}
    assert "health" in rows[0]["words"].split(";")
