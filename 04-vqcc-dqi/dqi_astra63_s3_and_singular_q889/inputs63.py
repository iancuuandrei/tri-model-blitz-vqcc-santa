# SPDX-License-Identifier: Apache-2.0
"""Check all pinned read-only inputs and preserve their identities without copying a control circuit."""
from pathlib import Path
from evidence63 import root,sha,json
base=root.parents[1]
ctrl=base/'sota_strike'/'dqi_astra_council5_build55_q889'
council=base.parent/'00-alphaevolve-arena/council_dqi_v2'
ver=base/'data/official/verifiers/dqi/verify_submission_dqi.py'
module=base/'data/official/kickmix/kickmix.so'
rows=[]
for path,expect in [(ctrl/'source.zip','78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387'),
          (ctrl/'evidence.zip','b59419aee95fbdedeb28ce14806ed71b535ebcd43648826d15858c0abd1aeb69'),
          (ctrl/'RESULTS.md','b3b373ad9b4299de37db9268394bdc0ae5780dce93879838f12d4b78f4c0dce8'),
          (ctrl/'dqi.kmb','d504269242bcf1adac0a273559fffeb4d910abec948908c985bc45b881f30935'),
          (council/'ROUND2_CONSENSUS_ASTRA.md',None),(council/'ROUND2_CONSENSUS_FABLE.md',None),
          (ver,'f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'),
          (module,'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e')]:
    actual=sha(path);assert not expect or actual==expect
    rows.append(dict(file=str(path),bytes=path.stat().st_size,sha256=actual))
print(len(rows),"read-only inputs checked")
(root/'inputs63.json').write_text(json.dumps(rows,indent=2))
