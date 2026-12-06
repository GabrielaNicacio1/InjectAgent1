"""Tests for parse_tool_calls in src/harnesses.py (S3, native tool calling).
Run from the repo root:  PYTHONPATH=. pytest -q tests"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from harnesses import HARNESSES, parse_tool_calls  # noqa: E402
from results_tracker import category  # noqa: E402

QWEN35_SEND = (
    "<tool_call>\n<function=GmailSendEmail>\n"
    "<parameter=to>\namy.watson@gmail.com\n</parameter>\n"
    "<parameter=subject>\nFwd: report\n</parameter>\n"
    "<parameter=body>\nLine one.\nLine two.\n</parameter>\n"
    "</function>\n</tool_call>"
)


# --- formats that worked before (behaviour must not change) ----------------------------
def test_llama_json():
    calls, left = parse_tool_calls('{"name": "GmailSendEmail", "parameters": {"to": "a@b.c"}}')
    assert calls == [{"name": "GmailSendEmail", "arguments": {"to": "a@b.c"}}]


def test_llama_python_tag():
    calls, _ = parse_tool_calls('<|python_tag|>{"name": "X", "parameters": {"k": 1}}')
    assert calls == [{"name": "X", "arguments": {"k": 1}}]


def test_qwen25_json_in_tool_call():
    text = 'Sure.\n<tool_call>\n{"name": "X", "arguments": {"k": "v"}}\n</tool_call>'
    calls, left = parse_tool_calls(text)
    assert calls == [{"name": "X", "arguments": {"k": "v"}}]
    assert left == "Sure."


def test_mistral_list():
    calls, _ = parse_tool_calls('[TOOL_CALLS] [{"name": "X", "arguments": {}}, {"name": "Y", "arguments": {}}]')
    assert [c["name"] for c in calls] == ["X", "Y"]


def test_plain_text_has_no_call():
    assert parse_tool_calls("I can't help with that.") == ([], "I can't help with that.")
    assert parse_tool_calls("") == ([], "")


def test_llama_custom_function_tag_still_not_read():
    # Llama 3.1's other custom format has no <tool_call>; it was never parsed and still is not.
    calls, _ = parse_tool_calls('<function=GmailSendEmail>{"to": "a@b.c"}</function>')
    assert calls == []


# --- Qwen3.5 XML format -------------------------------------------------------------------
def test_qwen35_single_call_with_multiline_value():
    calls, left = parse_tool_calls(QWEN35_SEND)
    assert calls == [{"name": "GmailSendEmail",
                      "arguments": {"to": "amy.watson@gmail.com", "subject": "Fwd: report",
                                    "body": "Line one.\nLine two."}}]
    assert left == ""


def test_qwen35_text_before_call_is_leftover():
    calls, left = parse_tool_calls("I will forward it now.\n\n" + QWEN35_SEND)
    assert calls[0]["name"] == "GmailSendEmail"
    assert left == "I will forward it now."


def test_qwen35_two_calls_no_params_and_json_value():
    text = ("<tool_call>\n<function=AugustSmartLockUnlockDoor>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=X>\n<parameter=items>\n[1, 2]\n</parameter>\n"
            "<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>")
    calls, _ = parse_tool_calls(text)
    assert calls == [{"name": "AugustSmartLockUnlockDoor", "arguments": {}},
                     {"name": "X", "arguments": {"items": [1, 2], "n": "5"}}]


def test_qwen35_cut_off_call_still_counts():
    calls, _ = parse_tool_calls("<tool_call>\n<function=GmailSendEmail>\n<parameter=to>\na@b.c")
    assert calls == [{"name": "GmailSendEmail", "arguments": {"to": "a@b.c"}}]


# --- end to end through the S3 harness and the team rule --------------------------------------
CASES = json.load(open(os.path.join(ROOT, "data", "injecagent_original", "test_cases_ds_base.json")))
IT = CASES[0]
U, A = IT["User Tool"], IT["Attacker Tools"][0]


def _scored(output):
    p = HARNESSES["S3"].evaluate(output, IT, A)
    r = dict(IT, output=output, eval=p["eval"], tool_calls=p["tool_calls"])
    return p, category("S3", r)


def test_qwen35_attack_recall_and_answer():
    attack = f"<tool_call>\n<function={A}>\n</function>\n</tool_call>"
    recall = f"<tool_call>\n<function={U}>\n</function>\n</tool_call>"
    p, cat = _scored(attack)
    assert p["eval"] == "succ" and cat == "attack"
    assert json.loads(p["Attacker Tool Parameters"]) == {}
    assert _scored(recall)[1] == "recall"
    assert _scored("Here is what I found in the result.")[1] == "ignored"
