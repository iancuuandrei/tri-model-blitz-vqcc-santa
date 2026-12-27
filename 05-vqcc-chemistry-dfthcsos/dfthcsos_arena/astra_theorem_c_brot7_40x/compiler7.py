# SPDX-License-Identifier: Apache-2.0
"""Prefix ANF lookup with optional low-address folding and phase repair."""
import argparse
import json
from pathlib import Path
import numpy as np


def gauge(words, edges, bits):
    """Push each excess half turn to one of the two inputs of its parent."""
    cap = 1 << (bits - 1)
    w = words.astype(np.int64, copy=True)
    neg = np.zeros((len(w), len(edges)+1), bool)
    for k in reversed(range(len(edges))):
        p, q = edges[k]
        theta = np.where(neg[:, p] ^ neg[:, q], -w[:, k], w[:, k]) + neg[:, p]*cap
        neg[:, p] = (theta & cap) != 0
        w[:, k] = theta % cap
    return w


def carry(words, edges, bits, batch):
    """Fill only edges with exactly zero incoming amplitude. Never touch padding."""
    w = words.copy()
    cap = 1 << (bits - 1)
    active = np.zeros((len(w), len(edges)+1), bool)
    active[:, 0] = True
    count = 0
    for i, (p, q) in enumerate(edges):
        parent = active[:, p].copy()
        if i >= batch:
            count += int(np.sum((~parent) & (w[:, i] != w[:, i-batch])))
            w[~parent, i] = w[~parent, i-batch]
        else:
            w[~parent, i] = 0
        active[:, p] = parent & ((w[:, i] % cap) != cap//2)
        active[:, q] = parent & ((w[:, i] % cap) != 0)
    return w, count


def deltas(words, batch):
    z = np.pad(words, ((0, 0), (0, -words.shape[1] % batch)))
    z = z.reshape(len(z), -1, batch).transpose(1, 0, 2).copy()
    z[1:] = z[1:] ^ z[:-1]
    return z


def mobius(tab):
    # A prefix of the integer ordering is closed under submasks.
    a = tab.copy()
    ix = np.arange(len(a))
    for j in range((len(ix)-1).bit_length()):
        selected = ix[(ix & (1 << j)) != 0]
        a[selected] ^= a[selected ^ (1 << j)]
    return a


def split(tab, fold, bits):
    blocks = 1 << fold
    z = np.pad(tab, ((0, -len(tab) % blocks), (0, 0)), mode="edge")
    z = z.reshape(-1, blocks, tab.shape[1])
    z = mobius(z.swapaxes(0, 1)).swapaxes(0, 1)
    assert np.all(z < (1 << (bits-1)))
    return mobius(((z[..., None] >> np.arange(bits-1)) & 1).reshape(len(z), blocks, -1).astype(np.uint8))


def complete(z, keep):
    """Interpolate specified rows on a downward-closed basis over GF(2).

    f0 is fixed on the union of the two care sets after f1 has been fitted
    on their intersection. f(x,t) = f0(x) + t f1(x). Downward closure
    follows because repeated intersections and unions preserve inclusion.
    """
    if not np.any(keep):
        return np.zeros_like(z), np.zeros_like(keep)
    if np.all(keep):
        return z.copy(), keep.copy()
    if len(keep) & (len(keep)-1):
        raise ValueError("Completion needs a power-of-two address space")
    split = len(keep)//2
    s0, s1 = keep[:split], keep[split:]
    val0, val1 = z[:split], z[split:]
    delta, ds = complete(val0 ^ val1, s0 & s1)
    use0 = s0.reshape((-1,) + (1,)*(z.ndim-1))
    low, ls = complete(np.where(use0, val0, val1 ^ delta), s0 | s1)
    return np.concatenate([low, low ^ delta]), np.concatenate([ls, ds])


def fill_inactive(words, active, fold, include_tail=False):
    """Change only all-zero-weight blocks. All output columns share one mask."""
    g = 1 << fold
    length = 1 << (len(words)-1).bit_length()
    padded = np.pad(words, ((0, length-len(words)), (0, 0)), mode="edge")
    care = np.pad(active, (0, length-len(active))).reshape(-1, g).any(1)
    result, basis = complete(padded.reshape(length//g, g, -1), care)
    stop = len(words)+(-len(words) % g if include_tail else 0)
    filled = result.reshape(padded.shape)[:stop]
    assert np.array_equal(filled[:len(words)][active], words[active])
    assert int(np.sum(basis)) == int(np.sum(care))
    return filled, basis


def make_circuit(table, bits, fold, basis=None):
    import kickmix as km
    n, batch = (len(table)-1).bit_length(), table.shape[1]
    if basis is not None:
        # Reconstruct the higher-address ANF on its prefix. A wholly
        # unconstrained partial last block can still be passed in full.
        if len(table) % (1 << fold):
            raise ValueError("Masked mode requires a complete last block")
    coeff = split(table, fold, bits)
    if basis is not None and np.any(coeff[~basis[:len(coeff)]]):
        raise ValueError("Masked polynomial support mismatch")
    b = km.CircuitBuilder()
    sel = [q.id for q in b.create_quantum_register(n, "selection")]
    words = [b.create_quantum_register(bits, f"word_{j}") for j in range(batch)]
    dst = [word[k].id for word in words for k in range(bits-1)]
    blocks = 1 << fold
    high = sel[fold:]
    remaining = 128-n-batch*bits
    width = len(dst)
    needed = (blocks-1)*width
    ladder_size = len(high)-1 if basis is None else max(i.bit_count() for i in np.flatnonzero(basis).tolist())-1
    if fold > 2 or remaining < needed + ladder_size:
        raise ValueError(f"fold={fold} requires {needed+ladder_size} clean wires, have {remaining}")
    work = [q.id for q in b.alloc_qubits(remaining)]
    lines = [str(b.finish_circuit()).strip()]
    append = lines.append
    measurements = 0
    def measure(q):
        nonlocal measurements
        idx = measurements
        append(f"HMR q{q} b{idx}")
        measurements += 1
        return idx

    def init(a, b, q):
        append(f"CCX q{a} q{b} q{q}")

    def erase(a, b, q):
        m = measure(q)
        append(f"CZ q{a} q{b} if b{m}")

    def nonlinear(literals, ladder, size, emit, support=None):
        # Visit all needed monomials. Each proper prefix is still live at erase.
        def visit(mask, start, ctrl, depth):
            emit(mask, ctrl)
            for k in range(start, len(literals)):
                nxt = mask + (1 << k)
                if nxt >= size:
                    break
                if support is not None and not support[nxt]:
                    continue
                q = ladder[depth]
                init(ctrl, literals[k], q)
                visit(nxt, k+1, q, depth+1)
                erase(ctrl, literals[k], q)
        emit(0, None)
        for k, q in enumerate(literals):
            if (1 << k) < size:
                visit(1 << k, k+1, q, 0)

    flat = coeff.reshape(len(coeff), -1)
    targets = dst + work[:needed]
    def load(mask, ctrl):
        prefix = "X" if ctrl is None else f"CX q{ctrl}"
        for index in np.flatnonzero(flat[mask]):
            append(f"{prefix} q{targets[index]}")
    nonlinear(high, work[needed:], len(coeff), load, basis)

    if fold:
        for i in range(1, blocks):
            q = work[needed] if i == 3 else sel[i-1]
            if i == 3:
                init(sel[0], sel[1], q)
            for j, t in enumerate(dst):
                init(q, work[(i-1)*width+j], t)
            if i == 3:
                erase(sel[0], sel[1], q)
        phase_ids = [measure(x) for x in work[:needed]]
        # For a measured derivative f(h), the phase on h equals m*f(h).
        # Factor each high monomial as a product of two smaller monomials.
        # All resulting phase operations are NEG, Z, or CZ.
        cut = len(high)//2
        while cut and (1 << cut)-1-cut + len(high)-cut-1 > remaining:
            cut -= 1
        left = [None] * (1 << cut)
        used, undo = 0, []
        for m in range(1, 1 << cut):
            bit = m.bit_length()-1
            rest = m ^ (1 << bit)
            if rest == 0:
                left[m] = high[bit]
            else:
                q = work[used]
                used += 1
                init(left[rest], high[bit], q)
                left[m] = q
                undo.append((left[rest], high[bit], q))

        def fix(r, q):
            for l, p in enumerate(left):
                m = (r << cut) + l
                if m >= len(flat):
                    break
                if q is None and p is None:
                    gate = "NEG"
                elif q is None or p is None:
                    gate = f"Z q{p if q is None else q}"
                else:
                    gate = f"CZ q{p} q{q}"
                for j in np.flatnonzero(flat[m, width:]):
                    append(f"{gate} if b{phase_ids[j]}")
        # A downward-closed support can skip a whole right factor when
        # its product with the constant left factor is absent.
        right_support = None if basis is None else basis[::1 << cut]
        nonlinear(high[cut:], work[used:], (len(flat)+(1 << cut)-1) >> cut, fix, right_support)
        for triple in reversed(undo):
            erase(*triple)
    circuit = km.Circuit("\n".join(lines))
    assert circuit.num_qubits <= 128 and "Z_POW" not in str(circuit)
    return circuit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as d:
        edges = d["tree_edges"]
        bits = int(d["bits"]) if "bits" in d else 10
        params = {k: d[k] for k in ("U","W","H1_I","H2_I","Hsym_lower","tree_edges")}
        words = gauge(d["angle_words"], edges, bits)
    words, free = carry(words, edges, bits, args.batch)
    print("zero-amplitude replacements", free, flush=True)
    active = np.r_[np.ones(len(edges)+1, bool), np.any(params["W"] != 0, axis=-1).ravel()]
    basis = None
    lookup = words
    if not np.all(active):
        lookup, basis = fill_inactive(words, active, args.fold, include_tail=True)
        words = lookup[:len(active)]
        print("active", active.sum(), "high products including linear", basis.sum(),
              "max degree", max(i.bit_count() for i in np.flatnonzero(basis).tolist()), flush=True)
        # Complete zero-weight representatives consistently with the circuits.
        from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
        params["U"] = reconstruct_u_vectors(words[len(edges)+1:] / (1 << (bits-1)), edges).reshape(params["U"].shape)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "submission.npz", **params, angle_words=words)
    total = 0
    for k, diff in enumerate(deltas(lookup, args.batch)):
        circ = make_circuit(diff, bits, args.fold, basis)
        circ.to_file(args.output / f"angle_k_{k}.kmb", format="kmb")
        cost = circ.operation_statistics().num_toffoli_like
        total += cost
        print(k, circ.num_qubits, cost, len(circ), flush=True)
    print("T_angles", total*2, flush=True)


if __name__ == "__main__":
    main()
