# SPDX-License-Identifier: Apache-2.0
"""Do not write inside the researcher's directory."""
from pathlib import Path
import runpy, json
root=Path(__file__).resolve().parents[1]
v=runpy.run_path(str(root/'astra'/'check.py'))['check']()
before=json.loads((root/'astra'/'EVIDENCE.json').read_text(encoding="utf-8-sig"))
assert before==json.loads(json.dumps(v))
print("VERIFIED Astra reproducible, prefixes",v['VERIFIED']['recovered_single_step_prefixes'])
