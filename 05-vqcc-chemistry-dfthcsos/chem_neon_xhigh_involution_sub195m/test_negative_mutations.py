# SPDX-License-Identifier: Apache-2.0
"""Independent negative mutation test suite for the 15 serialized release/*.kmb circuits!
Tests 20 targeted mutations per loader (300 total):
  - 6 deletions of active CCX gates
  - 6 deletions of guarded CZ phase-repair gates
  - 4 corruptions of entry/exit CX or X gates
  - 4 address-preservation / wrong-input-state corruptions
Verifies 300 / 300 mutations are rejected by verify_kmb_symbolic!
"""
import argparse
import json
from pathlib import Path
import numpy as np

from kmb_io import decode_kmb, encode_kmb, verify_kmb_symbolic

DEFAULT_REL = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_xhigh_involution_sub195m\release")


def run_mutations(rel_dir: Path, out_json: Path):
    aw = np.load(rel_dir / "submission.npz")["angle_words"].astype(np.int64)
    total = 0
    rejected = 0
    per_batch = {}

    for k in range(15):
        raw = (rel_dir / f"angle_k_{k}.kmb").read_bytes()
        next_5 = aw[:, 5 * k : 5 * k + 5]
        prev_5 = np.zeros_like(next_5) if k == 0 else aw[:, 5 * (k - 1) : 5 * k]

        # First verify intact baseline passes!
        st = verify_kmb_symbolic(raw, prev_5, next_5, num_addresses=aw.shape[0])
        nq, nb, ops = decode_kmb(raw)

        ccx_idxs = [i for i, op in enumerate(ops) if op[0] == "CCX"]
        cz_idxs  = [i for i, op in enumerate(ops) if op[0] == "CZ"]
        cx_idxs  = [i for i, op in enumerate(ops) if op[0] == "CX"]

        mut_list = []
        # 6 CCX deletions spread evenly
        for t in range(6):
            idx = ccx_idxs[(t * len(ccx_idxs)) // 6]
            mut_list.append((f"del_ccx_{idx}", ops[:idx] + ops[idx + 1 :]))
        # 6 CZ phase-repair deletions spread evenly
        for t in range(6):
            idx = cz_idxs[(t * len(cz_idxs)) // 6]
            mut_list.append((f"del_cz_{idx}", ops[:idx] + ops[idx + 1 :]))
        # 4 CX deletions (entry, mid, mid2, exit)
        for idx in [cx_idxs[0], cx_idxs[len(cx_idxs) // 3], cx_idxs[(2 * len(cx_idxs)) // 3], cx_idxs[-1]]:
            mut_list.append((f"del_cx_{idx}", ops[:idx] + ops[idx + 1 :]))
        # 4 address / word bit flips
        for q_flip in [0, 3, 11, 16]:
            mut_list.append((f"flip_q{q_flip}", ops + [("X", q_flip)]))

        b_rej = 0
        for name, m_ops in mut_list:
            total += 1
            m_bytes = encode_kmb(m_ops)
            try:
                verify_kmb_symbolic(m_bytes, prev_5, next_5, num_addresses=aw.shape[0])
                print(f"  [UNCAUGHT!] k={k} mut={name}")
            except AssertionError:
                rejected += 1
                b_rej += 1
        per_batch[str(k)] = f"{b_rej}/{len(mut_list)}"
        print(f"  Batch {k:2d}: baseline PASS (CCX={st['ccx']}, nq={st['nq']}) | mutations rejected = {b_rej}/{len(mut_list)}", flush=True)

    print(f"\n==> NEGATIVE MUTATION SUITE: {rejected} / {total} REJECTED!")
    assert rejected == total, f"Some mutations passed: {rejected}/{total}"
    out = {"total": total, "rejected": rejected, "per_batch": per_batch}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rel-dir", type=str, default=str(DEFAULT_REL))
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_REL.parent / "verify_logs" / "negative_mutations.json"))
    args = ap.parse_args()
    run_mutations(Path(args.rel_dir), Path(args.out_json))
