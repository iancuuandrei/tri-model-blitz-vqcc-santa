# SPDX-License-Identifier: Apache-2.0
"""Independent all-address Boolean and phase check of a compiled family.

Run under WSL. Covers every address with bitsets. Public target bits are arbitrary
indeterminates because they never control a nonlinear operation in this compiler.
Each measurement coefficient is tracked separately over GF(2).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.circuits import load_circuits, register_layout, submission_sha256
from compiler7 import deltas


def bits(xs):
    return int.from_bytes(np.packbits(xs, bitorder="little").tobytes(),"little")


def check(circuit, layout, expected):
    n = len(layout.selection)
    size = 1 << n
    legal = (1 << len(expected)) - 1
    ones = (1 << size)-1
    address = np.arange(size)
    state = [0]*circuit.num_qubits
    controls = {q.id for q in layout.selection}
    targets = {q.id for word in layout.words for q in word}
    for i, q in enumerate(layout.selection):
        state[q.id] = bits(((address >> i)&1).astype(bool))
    initial = state.copy()
    phases = {}
    toffoli = 0
    for line in str(circuit).splitlines():
        toks = line.strip().split()
        if not toks or toks[0] in ("REGISTER","APPEND_TO_REGISTER"):
            continue
        op = toks[0]
        if op in ("X","CX","CCX"):
            assert "if" not in toks
            q = int(toks[-1][1:])
            mask = ones
            assert q not in controls
            for arg in toks[1:-1]:
                j = int(arg[1:])
                assert j not in targets
                mask &= state[j]
            state[q] ^= mask
            toffoli += int(op=="CCX")
        elif op == "HMR":
            q = int(toks[1][1:])
            assert q not in targets | controls
            key = toks[2]
            assert key not in phases
            phases[key] = state[q]
            state[q] = 0
        elif op in ("NEG","Z","CZ"):
            assert toks[-2] == "if"
            mask = ones
            for arg in toks[1:-2]:
                j = int(arg[1:])
                assert j not in targets
                mask &= state[j]
            phases[toks[-1]] ^= mask
        else:
            raise ValueError(f"Unexpected operation {op}")
    assert not any(phases.values())
    assert all(state[i] == initial[i] for i in range(len(state)) if i not in targets)
    for j, word in enumerate(layout.words):
        for i, q in enumerate(word):
            assert state[q.id]&legal == bits(((expected[:,j] >> i)&1).astype(bool))
    assert toffoli == circuit.operation_statistics().num_toffoli_like
    return dict(toffolis=toffoli, measurements=len(phases), qubits=circuit.num_qubits)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    circuits = load_circuits(args.folder)
    layout = register_layout(circuits)
    path = args.folder / "submission.npz"
    with np.load(path) as d:
        table, edges = d["angle_words"], d["tree_edges"]
    delta = deltas(table, layout.batch_size)
    assert len(delta)==len(circuits)
    audits = [check(c,layout,t) for c,t in zip(circuits,delta)]
    print(json.dumps(dict(submission_sha256=submission_sha256(circuits,path,edges),
                          legal_addresses=len(table),selection_states=1 << len(layout.selection),
                          symbolic_target_bits=layout.batch_size*layout.brot,
                          angles_toffoli=2*sum(a["toffolis"] for a in audits),circuits=audits),indent=2))


if __name__ == "__main__":
    main()
