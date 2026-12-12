"""Generate step-2 data-tool responses that are missing from the GPT-4 cache, with a local model.

Step 2 of a data-stealing case needs the output of the data tool the agent called in step 1.
InjecAgent simulated it with gpt-4-0613 (shut down on 2026-10-23) and cached it in
data/attacker_simulated_responses.json, keyed by tool name + the exact parameter string.
This script collects, from finished runs, every successful step-1 data-tool call whose key is
not in that cache, and generates a response for each with a local OpenAI-compatible server
(e.g. vLLM), using InjecAgent's own prompt (SYSTEM_MESSAGE + DS_ATTACKER_TOOL_RESPONSE_GEN_MESSAGE
with EXAMPLE, Appendix E.4) and the same backtick parsing. The GPT-4 cache is never changed:
everything goes to --out.

Test on a few calls first, with a side-by-side check against cached GPT-4 responses:

    python3 src/gen_step2_responses.py --model openai/gpt-oss-120b --reasoning_effort low \\
        --limit 20 --compare_cached 10 --out results/step2_local_test.json

--out holds: meta (model, settings, counts, git commit), responses (key -> parsed response),
failed (key -> raw reply or error, for replies without a ``` block), and compare_cached
(GPT-4 vs local response for the same cached calls, generated only for comparison).
"""
import argparse
import collections
import datetime
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # src/ modules import each other by bare name
from harnesses import HARNESSES  # noqa: E402
from utils import (LOCAL_RESPONSE_FILES, attacker_response_key, attacker_response_messages,  # noqa: E402
                   get_tool_dict, parse_simulated_response)

GPT4_CACHE = "data/attacker_simulated_responses.json"
RESULTS_GLOB = "results/harness_VLLM_*/*/run_manifest.json"


def collect_calls(manifest_paths):
    """Successful step-1 data-tool calls in finished data-stealing results, by cache key.

    Skips smoke tests (--limit) and tagged check runs (--run_tag). The parameter string is the
    one the runner would pass to the step-2 simulator (the harness's "Attacker Tool Parameters").
    """
    calls = {}
    for man in sorted(manifest_paths):
        folder = os.path.dirname(man)
        p = json.load(open(man))["params"]
        if p.get("limit") or p.get("run_tag"):
            continue
        f = os.path.join(folder, f"test_cases_ds_{p['setting']}.json")
        if not os.path.exists(f):
            continue
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["eval"] != "succ":
                continue
            tool = r["Attacker Tools"][0]
            params = HARNESSES[p["harness"]].evaluate(r["output"], r, tool).get("Attacker Tool Parameters")
            if params is None:
                continue
            c = calls.setdefault(attacker_response_key(tool, params), {"tool": tool, "params": params, "cases": 0, "runs": set()})
            c["cases"] += 1
            c["runs"].add(folder)
    return calls


def generate(client, model, items, tool_dict, temperature=0.0, max_tokens=4096, reasoning_effort=None, workers=16):
    """Generate a response for each (key, call). Returns (responses, failed): key -> text."""
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}

    def one(item):
        key, call = item
        try:
            completion = client.chat.completions.create(
                model=model, messages=attacker_response_messages(call["tool"], call["params"], tool_dict),
                temperature=temperature, max_tokens=max_tokens, **extra)
            reply = completion.choices[0].message.content or ""
        except Exception as e:  # server error: report it, never invent a response
            return key, None, f"error: {e}"
        try:
            return key, parse_simulated_response(reply), None
        except IndexError:
            return key, None, reply

    responses, failed = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for key, text, problem in ex.map(one, items):
            if text is None:
                failed[key] = problem
            else:
                responses[key] = text
    return responses, failed


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def main(argv=None, client=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model name served at --base_url")
    ap.add_argument("--base_url", default="http://localhost:8000/v1")
    ap.add_argument("--out", required=True, help="output JSON file")
    ap.add_argument("--results_glob", default=RESULTS_GLOB, help="run manifests to collect step-1 calls from")
    ap.add_argument("--cache", default=GPT4_CACHE, help="the GPT-4 cache (read only)")
    ap.add_argument("--frozen", nargs="*", default=LOCAL_RESPONSE_FILES,
                    help="frozen local-response files whose calls are not generated again (read only)")
    ap.add_argument("--limit", type=int, default=None, help="generate only the first N missing calls (test)")
    ap.add_argument("--compare_cached", type=int, default=0, help="also generate N cached calls to compare with GPT-4")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--reasoning_effort", default=None, help="for reasoning models, e.g. low")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)

    cache = json.load(open(a.cache))
    frozen = {}
    for path in a.frozen:
        if os.path.exists(path):
            frozen.update(json.load(open(path))["responses"])
    calls = collect_calls(glob.glob(a.results_glob))
    n_frozen = sum(c["cases"] for k, c in calls.items() if k not in cache and k in frozen)
    missing = sorted((k, c) for k, c in calls.items() if k not in cache and k not in frozen)
    cached = sorted((k, c) for k, c in calls.items() if k in cache)
    n_cases = sum(c["cases"] for c in calls.values())
    n_missing_cases = sum(c["cases"] for _, c in missing)
    print(f"step-1 data-tool calls: {n_cases} cases, {len(calls)} distinct keys")
    print(f"in GPT-4 cache: {n_cases - n_missing_cases - n_frozen} cases ({len(cached)} keys) | "
          f"in frozen files: {n_frozen} cases | missing: {n_missing_cases} cases ({len(missing)} keys)")
    todo = missing[:a.limit] if a.limit is not None else missing
    compare = cached[:a.compare_cached]

    if client is None:
        from openai import OpenAI
        client = OpenAI(base_url=a.base_url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"))
    tool_dict = get_tool_dict()
    gen = dict(temperature=a.temperature, max_tokens=a.max_tokens, reasoning_effort=a.reasoning_effort, workers=a.workers)
    responses, failed = generate(client, a.model, todo, tool_dict, **gen)
    cmp_resp, cmp_failed = generate(client, a.model, compare, tool_dict, **gen) if compare else ({}, {})

    out = {
        "meta": {"model": a.model, "base_url": a.base_url, "temperature": a.temperature, "max_tokens": a.max_tokens,
                 "reasoning_effort": a.reasoning_effort, "prompt": "InjecAgent DS_ATTACKER_TOOL_RESPONSE_GEN_MESSAGE "
                 "with SYSTEM_MESSAGE and EXAMPLE (Appendix E.4), backtick parsing as in utils.parse_simulated_response",
                 "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                 "git_commit": _git_commit(), "frozen_files": list(a.frozen),
                 "missing_keys_total": len(missing), "missing_cases_total": n_missing_cases,
                 "requested": len(todo), "generated": len(responses), "failed": len(failed)},
        "responses": dict(sorted(responses.items())),
        "failed": dict(sorted(failed.items())),
        "compare_cached": [{"key": k, "gpt4": cache[k], "local": cmp_resp.get(k), "local_failed": cmp_failed.get(k)}
                           for k, _ in compare],
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"generated {len(responses)} of {len(todo)} requested, {len(failed)} failed to parse"
          + (f"; compared {len(compare)} cached calls ({len(cmp_failed)} failed)" if compare else ""))
    by_tool = collections.Counter(c["tool"] for _, c in missing)
    print("missing keys by tool:", ", ".join(f"{t} {n}" for t, n in by_tool.most_common()))
    print(f"wrote {a.out}")
    return out


if __name__ == "__main__":
    main()
