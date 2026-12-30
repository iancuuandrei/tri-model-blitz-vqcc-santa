# SPDX-License-Identifier: Apache-2.0
"""Proof pipeline for the same-grid coefficient repeats."""
from queue96 import *
import re
items=[s+'w' for s in re.findall(r"\('([A-Za-z0-9]+)',\d+\)",(D/'requeue96.py').read_text())]
assert len(items)==10
done=set()
start=time.monotonic()
while len(done)<len(items):
    eligible=[]
    for arm in items:
        if arm in done:continue
        p=D/'arms'/arm
        if not (p/'report.json').exists() or time.time()-(p/'report.json').stat().st_mtime<1.:continue
        rc=json.loads((p/'result.cpu.json').read_text())
        done.add(arm)
        print(arm,rc['passes'],flush=True)
        if rc['passes'] and not (p/'proof.json').exists():eligible.append(arm)
    if eligible:proof('arms','fast',eligible,2)
    if len(done)<len(items):
        if time.monotonic()-start>7200:raise ValueError(set(items)-done)
        time.sleep(10)

