# SPDX-License-Identifier: Apache-2.0
"""Cross-check the high-rank batches in the same 4|7 C-4 geometry."""
from reduced import *
from window import GENERIC
root=Path('dense');root.mkdir(exist_ok=True)
report=[]
for k in GENERIC:
    try:
        row=build_reduced(k,'proto_plans',root,921)
        report.append(row)
    except (ValueError,RuntimeError) as e:
        print(k,e,flush=True)
        report.append(dict(k=k,reason=str(e)))
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
