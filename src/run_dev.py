#!/usr/bin/env python3
"""Run a dev set through the real evaluator: same grader, same 5 threads.

    cd src
    ../.venv/bin/python run_dev.py             # the 20 tuning items of dev_set.py (default)
    ../.venv/bin/python run_dev.py --holdout   # the 10 held-out items; run once, before submitting
    ../.venv/bin/python run_dev.py --all       # all 30
    ../.venv/bin/python run_dev.py --json      # the 9-category set in dev_set_30.json
    ../.venv/bin/python run_dev.py --json51    # dev_set_51.json: the same 30 + 21 new items (--json50 still works)
"""
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict

from data_paths import DATA_XML as DATA, missing_data_message
from evaluator import Evaluator
from qa_agent import answer_detailed

HERE = os.path.dirname(os.path.abspath(__file__))


class RecordingAnswer:
    """answer() for the evaluator that also keeps each question's AnswerResult,
    so a pipeline error can't pass for an "I don't know"."""

    def __init__(self):
        self.results = {}
        self._lock = threading.Lock()

    def __call__(self, question, file_path):
        result = answer_detailed(question, file_path)
        with self._lock:
            self.results[question] = result
        return result.text


def normalized_match(expected, actual):
    """A grader-free check: does the expected answer's text appear in the actual answer?"""
    norm = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
    e, a = norm(expected), norm(actual)
    return bool(e) and e in a


def load(args):
    if "--json" in args or "--json50" in args or "--json51" in args:
        name = "dev_set_51.json" if ("--json50" in args or "--json51" in args) else "dev_set_30.json"
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            items = json.load(f)
        return [{"question": i["question"], "answer": i["answer"], "difficulty": i["difficulty"],
                 "group": i["category"], "trap": i.get("notes", "")} for i in items]
    from dev_set import DEV
    if "--all" in args:
        keep = DEV
    elif "--holdout" in args:
        keep = [d for d in DEV if d["holdout"]]
    else:
        keep = [d for d in DEV if not d["holdout"]]
    return [{"question": d["question"], "answer": d["answer"], "difficulty": d["difficulty"],
             "group": f'{d["type"]}/{d["tag"]}', "trap": d.get("trap", "")} for d in keep]


def main():
    if not os.path.exists(DATA):
        print(missing_data_message())
        return 2
    items = load(sys.argv[1:])
    by_q = {i["question"]: i for i in items}
    recorder = RecordingAnswer()
    start = time.time()
    summary = Evaluator(items, verbose=False).run_evaluation(recorder, DATA, max_workers=5)
    elapsed = time.time() - start

    groups = defaultdict(lambda: [0, 0])
    fails = []
    for r in summary["detailed_results"]:
        item = by_q[r["question"]]
        ok = bool(r.get("is_correct"))
        names = {item["group"], item["group"].split("/")[0]}
        for g in names:
            groups[g][0] += ok
            groups[g][1] += 1
        if not ok:
            fails.append((item, r))

    print(f"\n{summary['correct_answers']}/{summary['total_questions']} correct "
          f"({summary['accuracy']:.1f}%) in {elapsed:.0f}s")
    for g in sorted(groups):
        c, n = groups[g]
        print(f"  {g:<28} {c}/{n}")
    slow = sorted(summary["detailed_results"], key=lambda r: -r.get("time", 0))[:3]
    print("slowest: " + ", ".join(f"{r.get('time', 0):.0f}s" for r in slow))
    modes = Counter(r.mode for r in recorder.results.values())
    print("modes: " + ", ".join(f"{m} {n}" for m, n in sorted(modes.items())))
    errored = {q: r for q, r in recorder.results.items() if r.error}
    degraded = sum(1 for r in recorder.results.values() if r.degraded)
    if degraded:
        print(f"degraded (BM25 only): {degraded}")

    # The grader is an LLM; list where it disagrees with a plain text match so a
    # flaky grade is visible instead of silently moving the score.
    disagree = []
    for r in summary["detailed_results"]:
        item = by_q[r["question"]]
        if item["answer"] == "I don't know":
            continue
        text_ok = normalized_match(item["answer"], str(r.get("actual", "")))
        if text_ok != bool(r.get("is_correct")):
            disagree.append((item, r, text_ok))
    for item, r, text_ok in disagree:
        print(f"\n[GRADER vs TEXT MATCH] grader={'correct' if r.get('is_correct') else 'wrong'} "
              f"text_match={text_ok}")
        print(f"  Q: {item['question'][:200]}")
        print(f"  expected: {item['answer']}   got: {r.get('actual')}")

    for q, res in errored.items():
        print(f"\n[PIPELINE ERROR] mode={res.mode} error={res.error}")
        print(f"  Q: {q[:200]}")

    for item, r in fails:
        res = recorder.results.get(r["question"])
        if res is not None and res.error:
            kind = f"PIPELINE ERROR -> {res.mode}"
        elif "don't know" in str(r.get("actual", "")).lower():
            kind = "FALSE IDK"
        else:
            kind = "FABRICATED" if item["answer"] == "I don't know" else "WRONG FACT"
        print(f"\n[{kind}] {item['group']}")
        print(f"  Q: {item['question'][:200]}")
        print(f"  expected: {item['answer']}")
        print(f"  got:      {r.get('actual')}   {('ERROR: ' + r['error']) if r.get('error') else ''}")
        print(f"  grader:   {r.get('grading_reason', '')}")
        if item["trap"]:
            print(f"  trap:     {item['trap'][:200]}")
    return 0 if not fails and not errored else 1


if __name__ == "__main__":
    sys.exit(main())
