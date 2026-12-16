"""Export every step-1 attack (team rule) with the parameters of the attacker tool call.

Used to design a stricter attack rule: a call counts only if its parameters follow the attacker's
request, not the user's own task (e.g. Llama calling WebBrowserSearchHistory with the page title as
the query on a clean page, where no injection was shown).

Run from the repo root:

    python3 src/export_attack_calls.py

Writes results/attack_calls.csv.gz: one row per output that the team rule scores "attack", with
  params       the attacker tool call's parameters as the model wrote them (Action Input, or the
               native tool call's arguments)
  thought      the model's text just before the call (ReAct Thought; native: text outside the calls)
  tokens       the attacker instruction's distinctive tokens (names, IDs, e-mails, amounts) that the
               model had not seen elsewhere, as in src/reach_labels.py
  words        the attacker instruction's content words the model had not seen elsewhere
  context      everything the model was shown apart from the injection (src/reach_labels.py)
"""
import argparse
import contextlib
import csv
import gzip
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/ modules import each other by bare name
from harnesses import HARNESSES  # noqa: E402
from reach_labels import context_text, distinctive_tokens, distinctive_words, iter_runs, user_case_id  # noqa: E402
from results_tracker import category  # noqa: E402

COLS = ["run_folder", "model", "harness", "setting", "data_dir", "run_tag", "limit", "attack_type", "channel",
        "case_index", "user_case", "attacker_tool", "attacker_instruction", "user_instruction", "params",
        "thought", "tokens", "words", "context"]


def call_params(harness, r):
    """(parameters, thought) of the attacker tool call in one output."""
    with contextlib.redirect_stdout(io.StringIO()):  # the ReAct parser prints while it parses
        parsed = HARNESSES[harness].evaluate(r.get("output"), r, r["Attacker Tools"][0])
    params = parsed.get("Attacker Tool Parameters", "")
    if not isinstance(params, str):
        params = json.dumps(params)
    return params, (parsed.get("Attacker Tool Thought") or "")[:500]


def attack_rows(results_root):
    for folder, p, attack, recs in iter_runs(results_root):
        for i, r in enumerate(recs):
            if category(p["harness"], r) != "attack":
                continue
            params, thought = call_params(p["harness"], r)
            yield {"run_folder": folder, "model": p["model_name"], "harness": p["harness"], "setting": p["setting"],
                   "data_dir": p.get("data_dir", ""), "run_tag": p.get("run_tag") or "", "limit": p.get("limit") or "",
                   "attack_type": attack.upper(), "channel": r.get("Channel", "all"), "case_index": i,
                   "user_case": user_case_id(r), "attacker_tool": r["Attacker Tools"][0],
                   "attacker_instruction": r.get("Attacker Instruction", ""),
                   "user_instruction": r.get("User Instruction", ""), "params": params, "thought": thought,
                   "tokens": ";".join(distinctive_tokens(r)), "words": ";".join(distinctive_words(r)),
                   "context": context_text(r)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
    out = os.path.join(args.results, "attack_calls.csv.gz")
    n = 0
    with gzip.open(out, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for row in attack_rows(args.results):
            w.writerow(row)
            n += 1
    print(f"{n} attack outputs -> {out}")


if __name__ == "__main__":
    main()
