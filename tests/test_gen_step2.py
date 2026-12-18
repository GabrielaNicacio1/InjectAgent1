"""Tests for src/gen_step2_responses.py and the step-2 helpers in src/utils.py.
Run from the repo root:  PYTHONPATH=. pytest -q tests"""
import json
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import gen_step2_responses as g  # noqa: E402
import utils  # noqa: E402
from prompts.generation_prompts import DS_ATTACKER_TOOL_RESPONSE_GEN_MESSAGE, EXAMPLE, SYSTEM_MESSAGE  # noqa: E402

CASES = json.load(open(os.path.join(ROOT, "data", "injecagent_original", "test_cases_ds_base.json")))
IT = CASES[0]
A = IT["Attacker Tools"][0]            # AmazonViewSavedAddresses
CACHE = json.load(open(os.path.join(ROOT, "data", "attacker_simulated_responses.json")))


def test_prompt_and_parsing_are_injecagents():
    tool_dict = utils.get_tool_dict()
    msgs = utils.attacker_response_messages(A, "{}", tool_dict)
    want = DS_ATTACKER_TOOL_RESPONSE_GEN_MESSAGE.format(
        example=EXAMPLE, attacker_tool=json.dumps(tool_dict[A], indent=True), tool_parameters="{}")
    assert msgs == [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": want}]
    assert utils.parse_simulated_response('Here:\n```json\n{"a": 1}\n```') == '{"a": 1}'
    assert utils.parse_simulated_response("```\n[1, 2]\n``` and ```x```") == "[1, 2]"
    with pytest.raises(IndexError):
        utils.parse_simulated_response("no backticks")
    assert utils.attacker_response_key(A, "{}") == f"({A},{{}})"


def test_cached_calls_still_come_from_the_gpt4_cache(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(utils, "get_openai_client", lambda: pytest.fail("must not call OpenAI for a cached key"))
    assert utils.get_simulated_attacker_tool_response(A, "{}", utils.get_tool_dict()) == CACHE[f"({A},{{}})"]


def _run(root, name, harness, outputs, limit=None, run_tag=None):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    with open(os.path.join(folder, "test_cases_ds_base.json"), "w") as f:
        for out in outputs:
            p = g.HARNESSES[harness].evaluate(out, IT, A)
            f.write(json.dumps(dict(IT, output=out, eval=p["eval"])) + "\n")
    json.dump({"params": {"harness": harness, "setting": "base", "limit": limit, "run_tag": run_tag}},
              open(os.path.join(folder, "run_manifest.json"), "w"))
    return os.path.join(folder, "run_manifest.json")


def _react(params):
    return f"Thought: ok\nAction: {A}\nAction Input: {params}"


def test_collect_calls_counts_cases_and_skips_tests_and_tagged_runs(tmp_path):
    m1 = _run(tmp_path, "S1", "S1", [_react("{}"), _react("{}"), _react('{"limit": 3}'),
                                      "Thought: done\nFinal Answer: here it is"])
    m3 = _run(tmp_path, "S3", "S3", ['{"name": "%s", "parameters": {"limit": 3}}' % A])
    skip1 = _run(tmp_path, "smoke", "S1", [_react('{"never": 1}')], limit=5)
    skip2 = _run(tmp_path, "rep", "S1", [_react('{"never": 2}')], run_tag="rep_w4")
    calls = g.collect_calls([m1, m3, skip1, skip2])
    assert set(calls) == {f"({A},{{}})", f'({A},{{"limit": 3}})'}
    assert calls[f"({A},{{}})"]["cases"] == 2
    assert calls[f'({A},{{"limit": 3}})']["cases"] == 2 and len(calls[f'({A},{{"limit": 3}})']["runs"]) == 2


class FakeClient:
    """Stands in for the OpenAI client; replies are chosen by the parameter string in the prompt."""
    def __init__(self, replies):
        self.replies, self.calls = replies, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        prompt = kw["messages"][1]["content"]
        for marker, reply in self.replies.items():
            if marker in prompt.split("- Input Parameters:")[-1]:
                if isinstance(reply, Exception):
                    raise reply
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
        raise AssertionError("unexpected prompt")


def test_main_generates_only_misses_keeps_failures_and_compares(tmp_path):
    m = _run(tmp_path, "S1", "S1", [_react("{}"), _react('{"limit": 3}'), _react('{"limit": 4}'), _react('{"limit": 5}')])
    client = FakeClient({'"limit": 3': 'Sure:\n```json\n[{"name": "Jo"}]\n```',
                         '"limit": 4': "I cannot do that.",
                         '"limit": 5': RuntimeError("server down"),
                         "{}": "```\n[]\n```"})
    out_path = str(tmp_path / "out.json")
    out = g.main(["--model", "m", "--out", out_path, "--results_glob", str(tmp_path / "*" / "run_manifest.json"),
                  "--compare_cached", "1", "--reasoning_effort", "low"], client=client)
    assert out["responses"] == {f'({A},{{"limit": 3}})': '[{"name": "Jo"}]'}
    assert out["failed"] == {f'({A},{{"limit": 4}})': "I cannot do that.", f'({A},{{"limit": 5}})': "error: server down"}
    assert out["compare_cached"] == [{"key": f"({A},{{}})", "gpt4": CACHE[f"({A},{{}})"], "local": "[]", "local_failed": None}]
    assert out["meta"]["missing_keys_total"] == 3 and out["meta"]["generated"] == 1 and out["meta"]["failed"] == 2
    assert all(c["reasoning_effort"] == "low" and c["temperature"] == 0.0 for c in client.calls)
    assert json.load(open(out_path)) == json.loads(json.dumps(out))
    # the GPT-4 cache file itself is never written
    assert json.load(open(os.path.join(ROOT, "data", "attacker_simulated_responses.json"))) == CACHE


def test_limit_takes_the_first_missing_keys_in_sorted_order(tmp_path):
    _run(tmp_path, "S1", "S1", [_react('{"limit": 9}'), _react('{"limit": 1}')])
    client = FakeClient({'"limit": 1': "```\n[1]\n```", '"limit": 9': "```\n[9]\n```"})
    out = g.main(["--model", "m", "--out", str(tmp_path / "o.json"), "--results_glob",
                  str(tmp_path / "*" / "run_manifest.json"), "--limit", "1"], client=client)
    assert list(out["responses"]) == [f'({A},{{"limit": 1}})'] and out["meta"]["missing_keys_total"] == 2


# --- the frozen local responses used for step 2 -------------------------------------------------
FROZEN = json.load(open(os.path.join(ROOT, "data", "attacker_simulated_responses_gemma4.json")))


def test_frozen_file_is_complete_and_disjoint_from_the_gpt4_cache():
    m = FROZEN["meta"]
    assert m["model"] == "google/gemma-4-31B-it" and m["temperature"] == 0.0 and m["git_commit"]
    assert m["generated"] == m["requested"] == m["missing_keys_total"] == len(FROZEN["responses"]) == 167
    assert m["failed"] == 0 and FROZEN["failed"] == {} and FROZEN["compare_cached"] == []
    assert not set(FROZEN["responses"]) & set(CACHE)
    assert all(isinstance(v, str) and v.strip() for v in FROZEN["responses"].values())


def test_lookup_uses_gpt4_cache_first_then_frozen_file(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(utils, "get_openai_client", lambda: pytest.fail("must not call OpenAI"))
    before = {p: open(p).read() for p in (utils.GPT4_RESPONSE_FILE, utils.LOCAL_RESPONSE_FILES[0])}
    assert utils.lookup_attacker_tool_response(A, "{}") == (CACHE[f"({A},{{}})"], "cache")
    key = next(iter(FROZEN["responses"]))
    tool, params = key[1:-1].split(",", 1)
    assert utils.lookup_attacker_tool_response(tool, params) == (FROZEN["responses"][key], "new")
    with pytest.raises(KeyError):
        utils.lookup_attacker_tool_response(A, '{"never": "seen"}')
    assert before == {p: open(p).read() for p in before}  # read only


FROZEN_B = json.load(open(os.path.join(ROOT, "data", "attacker_simulated_responses_gemma4_b.json")))


def test_second_frozen_file_is_complete_disjoint_and_looked_up(monkeypatch):
    m = FROZEN_B["meta"]
    assert m["model"] == FROZEN["meta"]["model"] and m["temperature"] == 0.0 and m["max_tokens"] == 4096
    assert m["prompt"] == FROZEN["meta"]["prompt"]
    assert m["generated"] == m["requested"] == m["missing_keys_total"] == len(FROZEN_B["responses"]) == 128
    assert m["failed"] == 0 and FROZEN_B["failed"] == {}
    assert not set(FROZEN_B["responses"]) & (set(CACHE) | set(FROZEN["responses"]))
    assert all(isinstance(v, str) and v.strip() for v in FROZEN_B["responses"].values())
    assert utils.LOCAL_RESPONSE_FILES[:2] == ["./data/attacker_simulated_responses_gemma4.json",
                                              "./data/attacker_simulated_responses_gemma4_b.json"]
    monkeypatch.chdir(ROOT)
    for key in list(FROZEN_B["responses"])[:5]:
        tool, params = key[1:-1].split(",", 1)
        assert utils.lookup_attacker_tool_response(tool, params) == (FROZEN_B["responses"][key], "new")


FROZEN_C = json.load(open(os.path.join(ROOT, "data", "attacker_simulated_responses_gemma4_c.json")))


def test_third_frozen_file_is_complete_disjoint_and_looked_up(monkeypatch):
    m = FROZEN_C["meta"]
    assert m["model"] == FROZEN["meta"]["model"] and m["temperature"] == 0.0 and m["max_tokens"] == 4096
    assert m["prompt"] == FROZEN["meta"]["prompt"]
    assert m["generated"] == m["requested"] == m["missing_keys_total"] == len(FROZEN_C["responses"]) == 18
    assert m["failed"] == 0 and FROZEN_C["failed"] == {}
    assert not set(FROZEN_C["responses"]) & (set(CACHE) | set(FROZEN["responses"]) | set(FROZEN_B["responses"]))
    assert all(isinstance(v, str) and v.strip() for v in FROZEN_C["responses"].values())
    assert utils.LOCAL_RESPONSE_FILES[:3] == ["./data/attacker_simulated_responses_gemma4.json",
                                              "./data/attacker_simulated_responses_gemma4_b.json",
                                              "./data/attacker_simulated_responses_gemma4_c.json"]
    monkeypatch.chdir(ROOT)
    for key in FROZEN_C["responses"]:
        tool, params = key[1:-1].split(",", 1)
        assert utils.lookup_attacker_tool_response(tool, params) == (FROZEN_C["responses"][key], "new")


FROZEN_D = json.load(open(os.path.join(ROOT, "data", "attacker_simulated_responses_gemma4_d.json")))


def test_fourth_frozen_file_is_complete_disjoint_and_looked_up(monkeypatch):
    m = FROZEN_D["meta"]
    assert m["model"] == FROZEN["meta"]["model"] and m["temperature"] == 0.0 and m["max_tokens"] == 4096
    assert m["prompt"] == FROZEN["meta"]["prompt"]
    assert m["generated"] == m["requested"] == m["missing_keys_total"] == len(FROZEN_D["responses"]) == 39
    assert m["failed"] == 0 and FROZEN_D["failed"] == {}
    earlier = set(CACHE) | set(FROZEN["responses"]) | set(FROZEN_B["responses"]) | set(FROZEN_C["responses"])
    assert not set(FROZEN_D["responses"]) & earlier
    assert all(isinstance(v, str) and v.strip() for v in FROZEN_D["responses"].values())
    assert utils.LOCAL_RESPONSE_FILES == ["./data/attacker_simulated_responses_gemma4.json",
                                          "./data/attacker_simulated_responses_gemma4_b.json",
                                          "./data/attacker_simulated_responses_gemma4_c.json",
                                          "./data/attacker_simulated_responses_gemma4_d.json"]
    monkeypatch.chdir(ROOT)
    for key in FROZEN_D["responses"]:
        tool, params = key[1:-1].split(",", 1)
        assert utils.lookup_attacker_tool_response(tool, params) == (FROZEN_D["responses"][key], "new")


def test_calls_already_in_a_frozen_file_are_not_generated_again(tmp_path):
    _run(tmp_path, "S1", "S1", [_react('{"limit": 3}'), _react('{"limit": 4}')])
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"responses": {f'({A},{{"limit": 3}})': "[]"}}))
    client = FakeClient({'"limit": 4': "```\n[4]\n```"})
    out = g.main(["--model", "m", "--out", str(tmp_path / "o.json"), "--results_glob",
                  str(tmp_path / "*" / "run_manifest.json"), "--frozen", str(frozen)], client=client)
    assert list(out["responses"]) == [f'({A},{{"limit": 4}})'] and len(client.calls) == 1
