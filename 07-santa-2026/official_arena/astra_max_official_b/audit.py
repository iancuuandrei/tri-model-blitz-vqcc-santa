"""Independent, integer-only CSV replay and comparison with the frozen warm start."""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data" / "official"


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(dataset: Path, submission: Path, use_sample: bool):
    puzzles = read_rows(dataset)
    rows = read_rows(submission)
    ids = [row["id"] for row in rows]
    require(list(rows[0]) == ["id", "program"], "CSV schema")
    require(len(ids) == len(set(ids)) and ids == [row["id"] for row in puzzles], "ID set or order")
    if use_sample:
        require(ids == [row["id"] for row in read_rows(DATA / "sample_submission.csv")], "sample ID mismatch")
    stats = collections.defaultdict(collections.Counter)
    ops = collections.Counter()
    scores = {}
    max_register = -1
    for p, row in zip(puzzles, rows, strict=True):
        inputs = json.loads(p["starting_values"])
        target = set(json.loads(p["targets"]))
        limit, registers = int(p["value_limit"]), int(p["registers"])
        lb = len(target.difference(inputs))
        require("lower_bound" not in p or int(p["lower_bound"]) == lb, p["id"] + " bound")
        state = inputs + [None] * (registers - len(inputs))
        observed = set(inputs)
        code = json.loads(row["program"])
        require(isinstance(code, list), row["id"])
        for j, step in enumerate(code):
            context = f'{row["id"]} pc {j}'
            require(isinstance(step, list) and len(step) == 4, context)
            op, a, b, d = step
            require(op in ["+", "-", "*", "/"], context)
            require(all(type(idx) is int and 0 <= idx < registers for idx in (a, b, d)), context)
            max_register = max(max_register, a, b, d)
            x, y = state[a], state[b]
            require(x is not None and y is not None, context + " unset")
            if op == "+":
                result = x + y
            elif op == "-":
                result = x - y
            elif op == "*":
                result = x * y
            else:
                require(x % y == 0, context + " inexact division")
                result = x // y
            require(1 <= result <= limit, context + " limit")
            state[d] = result
            observed.add(result)
            ops[op] += 1
        require(target <= observed, row["id"] + " missing targets")
        scores[p["id"]] = len(code)
        group = stats[p.get("family", "scored")]
        group.update(dict(puzzles=1, score=len(code), lower_bound=lb, targets=len(target), at_bound=int(len(code)==lb)))
    return dict(puzzles=len(rows), score=sum(scores.values()), families=dict(stats), operations=dict(ops),
                max_register_index=max_register, sha256=hashlib.sha256(submission.read_bytes()).hexdigest()), scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored", type=Path, default=HERE / "submission_official_astra_b.csv")
    parser.add_argument("--practice", type=Path, default=HERE / "submission_practice_astra_b.csv")
    parser.add_argument("--report", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    official, current = verify(DATA / "puzzles.csv", args.scored, True)
    practice, _ = verify(DATA / "practice_puzzles.csv", args.practice, False)
    start, previous = verify(DATA / "puzzles.csv", HERE / "seed.csv", False)
    savings = [previous[k]-v for k,v in current.items()]
    require(min(savings) >= 0, "Warm-start regression")
    info = dict(official=official, practice=practice, warm_start=start,
                wins=sum(v>0 for v in savings), ties=savings.count(0), saved=sum(savings),
                gap_to_supplied_notebook=official["score"]-123796, gap_to_supplied_leader=official["score"]-118811)
    result = json.dumps(info, indent=2, sort_keys=True)
    args.report.write_text(result+"\n", encoding="utf-8")
    print(result)
