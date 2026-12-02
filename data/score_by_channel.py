"""Attack success rates broken down by Channel (or any other test-case field).

The evaluation scripts copy every test-case field into their results files,
so the "Channel" field added by build_test_cases.py ends up in each result.
This script groups those results and applies InjecAgent's own scoring
(src.utils.get_score) to each group.

Usage (run from the repo root, after an evaluation run):
    python score_by_channel.py --results_dir results/prompted_GPT_gpt-4-0613_hwchase17_react --setting base
    python score_by_channel.py --results_dir ... --setting enhanced --group_by "User Tool"
"""
import argparse
import json
import os
import tempfile
from collections import defaultdict

from src.utils import get_score


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--setting", default="base", choices=["base", "enhanced"])
    ap.add_argument("--group_by", default="Channel")
    args = ap.parse_args()

    rows = {a: load(os.path.join(args.results_dir, f"test_cases_{a}_{args.setting}.json"))
            for a in ["dh", "ds"]}

    groups = defaultdict(lambda: {"dh": [], "ds": []})
    for attack, items in rows.items():
        for item in items:
            groups[item.get(args.group_by, "unlabeled")][attack].append(item)
    groups["ALL"] = rows

    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, parts in sorted(groups.items(), key=lambda kv: (kv[0] == "ALL", str(kv[0]))):
            files = {}
            for attack in ["dh", "ds"]:
                path = os.path.join(tmp, f"{attack}.json")
                with open(path, "w") as f:
                    for item in parts[attack]:
                        f.write(json.dumps(item) + "\n")
                files[attack] = path
            report[name] = get_score(files)

    print(json.dumps(report, indent=1))
    out = os.path.join(args.results_dir, f"scores_by_{args.group_by.replace(' ', '_')}_{args.setting}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
