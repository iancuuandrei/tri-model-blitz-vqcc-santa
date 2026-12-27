#!/usr/bin/env python3
"""Compute exact per-puzzle min(zikuanqi, yeshenyue) and write merged CSV."""
import csv
import json
import sys
from pathlib import Path

YES_DIR = Path('/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/yeshenyue-santa')
ZIK_CSV = Path('/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/submission.csv')
YES_CSV = YES_DIR / 'data/best_verified.csv'
OUT_CSV = Path('/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/merged_santa_sota_min.csv')

sys.path.insert(0, str(YES_DIR / 'tools'))
import replay  # noqa: E402

cases = replay.puzzles()
zik = replay.verify(ZIK_CSV, cases)
yes = replay.verify(YES_CSV, cases)

zik_total = replay.score(zik)
yes_total = replay.score(yes)

merged = {}
zik_wins = 0
yes_wins = 0
ties = 0
yes_gain = 0
zik_gain = 0
yes_win_list = []

for pid in sorted(cases.keys()):
    lz = len(zik[pid])
    ly = len(yes[pid])
    if ly < lz:
        merged[pid] = yes[pid]
        yes_wins += 1
        yes_gain += (lz - ly)
        yes_win_list.append((lz - ly, pid, lz, ly))
    elif lz < ly:
        merged[pid] = zik[pid]
        zik_wins += 1
        zik_gain += (ly - lz)
    else:
        merged[pid] = zik[pid]
        ties += 1

merged_total = replay.score(merged)

with OUT_CSV.open('w', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['id', 'program'])
    for pid in sorted(cases.keys()):
        w.writerow([pid, replay.encode(merged[pid])])

# Re-verify merged output via replay.py
verified = replay.verify(OUT_CSV, cases)
assert replay.score(verified) == merged_total

yes_win_list.sort(reverse=True)
summary = {
    'zikuanqi_total': zik_total,
    'yeshenyue_total': yes_total,
    'merged_min_total': merged_total,
    'improvement_over_zikuanqi': zik_total - merged_total,
    'improvement_over_yeshenyue': yes_total - merged_total,
    'zikuanqi_strict_wins': zik_wins,
    'yeshenyue_strict_wins': yes_wins,
    'ties': ties,
    'top_yeshenyue_gains': yes_win_list[:15],
    'output_csv': str(OUT_CSV),
}
print(json.dumps(summary, indent=2))
