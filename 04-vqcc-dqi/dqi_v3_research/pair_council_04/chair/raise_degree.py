# SPDX-License-Identifier: Apache-2.0
"""Retest the independent Astra interpolation lemma at degree four and examine degree five."""
from pathlib import Path
import runpy,json
base=Path(__file__).resolve().parents[1]
a=runpy.run_path(str(base/'astra_domain'/'check.py'))
old=json.loads((base/'astra_domain'/'receipt.json').read_text(encoding="utf-8-sig"))["VERIFIED"]
initial=a['interpolation'](4,8)
assert initial['rank']==12951 and initial['powers_sha256']==old['interpolation']['powers_sha256']
checks=[initial]
for n in (7,8):
    result=a["interpolation"](5,n)
    checks.append(result or {"not_certified":True,"low_bits":n,"binary_degree":5})
    print(n,checks[-1],flush=True)
(base/'receipts'/'raise_degree.json').write_text(json.dumps({"VERIFIED":checks},indent=2)+"\n",encoding="utf-8")
