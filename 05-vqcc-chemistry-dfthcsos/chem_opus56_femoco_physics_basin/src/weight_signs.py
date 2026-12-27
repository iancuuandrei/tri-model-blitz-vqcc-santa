# SPDX-License-Identifier: Apache-2.0
"""Weight signs after removing the free sign of every column (rho, c)."""
import femoco as f
import guard

import json

import numpy as np

out = {}
for name in ("guarded", "cold43", "cold43_c45", "cold43_b170", "cold43_b200"):
    w = f.load_table(f.TABLES[name])["w"]
    s = np.where(w.sum(1, keepdims=True) < 0, -1.0, 1.0)
    c = w * s
    out[name] = dict(flipped_columns=int((s < 0).sum()), columns=int(s.size), negative_share_raw=float(abs(w[w < 0]).sum() / abs(w).sum()),
                     negative_share_canonical=float(abs(c[c < 0]).sum() / abs(c).sum()), trace_over_l1_canonical=float(c.sum() / abs(c).sum()),
                     l1=float(abs(w).sum()), lambda_h2_floor=float(0.25 * np.sum(abs(w).sum(1) ** 2)), l1_over_l2=float(abs(w).sum() / np.linalg.norm(w)))
    print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[name].items()})
(guard.WORK / "weight_signs.json").write_text(json.dumps(out, indent=1))
