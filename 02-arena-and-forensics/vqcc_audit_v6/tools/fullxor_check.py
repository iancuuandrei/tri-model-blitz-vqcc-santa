# SPDX-License-Identifier: Apache-2.0
"""Independent Full-XOR check of a dfthcsos ANGLE_k family on arbitrary incoming target words.

SCORING_README (lines 240-245) defines ANGLE_k as the reversible XOR oracle
    |a>|z> -> |a>|z XOR delta[k, a]>,  delta[0,a] = batch[0,a], delta[k,a] = batch[k,a] XOR batch[k-1,a].
Google's verifier streams the family from z = 0, so it only ever feeds each circuit the previous
batch. A loader that is correct on that path can still be wrong for other z (public loaders that
borrow known word values did exactly that). This check feeds every circuit uniformly random z for
every valid address and checks, per shot: words == z XOR delta, selection unchanged, every other
qubit returned to 0 and no phase flip. HMR outcomes are drawn by the seeded kickmix simulator.

usage: python fullxor_check.py SUBMISSION_DIR_OR_ZIP OUT_JSON [--reps 4] [--seed 768065]
"""
import argparse, hashlib, io, json, sys, tempfile, time, zipfile
from pathlib import Path
import numpy as np
import kickmix as km


def load_family(src):
    src = Path(src)
    files = {}
    if src.suffix == '.zip':
        z = zipfile.ZipFile(src)
        for n in z.namelist():
            if n.endswith('/'):
                continue
            files[Path(n).name] = z.read(n)
    else:
        for p in src.iterdir():
            if p.is_file():
                files[p.name] = p.read_bytes()
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--reps', type=int, default=4, help='random target words per (loader, address)')
    ap.add_argument('--seed', type=int, default=768065)
    ap.add_argument('--batch', type=int, default=256)
    a = ap.parse_args()
    t0 = time.time()
    files = load_family(a.src)
    npz = np.load(io.BytesIO(files['submission.npz']))
    words = np.asarray(npz['angle_words'], dtype=np.int64)          # (A, 75)
    A, nwords = words.shape
    ks = sorted(int(n[len('angle_k_'):-4]) for n in files if n.startswith('angle_k_') and n.endswith('.kmb'))
    assert ks == list(range(len(ks))), ks
    tmp = Path(tempfile.mkdtemp(prefix='fullxor_'))
    circuits = []
    for k in ks:
        p = tmp / f'angle_k_{k}.kmb'
        p.write_bytes(files[f'angle_k_{k}.kmb'])
        circuits.append(km.Circuit.from_file(str(p), format='kmb'))
    regs = circuits[0].register_data
    sel = list(regs['selection'])
    J = len([n for n in regs if n.startswith('word_')])
    wregs = [list(regs[f'word_{j}']) for j in range(J)]
    brot = len(wregs[0])
    K = -(-nwords // J)
    pad = np.zeros((A, K * J), dtype=np.int64)
    pad[:, :nwords] = words
    batch = pad.reshape(A, K, J)
    delta = batch.copy()
    delta[:, 1:, :] ^= batch[:, :-1, :]
    assert K == len(ks), (K, len(ks))
    rng = np.random.default_rng(a.seed)
    report = dict(source=str(a.src), loaders=len(ks), addresses=A, J=J, brot=brot, reps=a.reps, seed=a.seed,
                  submission_npz_sha256=hashlib.sha256(files['submission.npz']).hexdigest(), per_loader={})
    total_bad = 0
    for k, c in enumerate(circuits):
        public = {q.id for q in sel} | {q.id for w in wregs for q in w}
        work = [km.q(i) for i in range(c.num_qubits) if i not in public]
        addrs = np.repeat(np.arange(A), a.reps)
        nshots = len(addrs)
        nb = -(-nshots // a.batch)
        addrs = np.concatenate([addrs, rng.integers(0, A, nb * a.batch - nshots)])
        bad = dict(value=0, selection=0, workspace=0, phase=0)
        for b in range(nb):
            ad = addrs[b * a.batch:(b + 1) * a.batch]
            z = rng.integers(0, 1 << brot, size=(len(ad), J))
            sim = km.Simulator(batch_size=a.batch, debug_print=False, counting_operations=False,
                               seed=int(rng.integers(0, 2**63)))
            sim.use_same_registers_as(c)
            sim.write_across_shots(km.array(sel), ((ad[None, :] >> np.arange(len(sel))[:, None]) & 1).astype(bool))
            for j in range(J):
                sim.write_across_shots(km.array(wregs[j]), ((z[:, j][None, :] >> np.arange(brot)[:, None]) & 1).astype(bool))
            sim.do(c)
            exp = z ^ delta[ad, k, :]
            got = np.zeros_like(z)
            for j in range(J):
                bits = sim.read_across_shots(km.array(wregs[j]))
                got[:, j] = (bits.astype(np.int64) << np.arange(brot)[:, None]).sum(axis=0)
            selr = (sim.read_across_shots(km.array(sel)).astype(np.int64) << np.arange(len(sel))[:, None]).sum(axis=0)
            wk = sim.read_across_shots(km.array(work)) if work else np.zeros((0, len(ad)), bool)
            ph = sim.read_phase_flipped_across_shots()
            bad['value'] += int((got != exp).any(axis=1).sum())
            bad['selection'] += int((selr != ad).sum())
            bad['workspace'] += int(wk.any(axis=0).sum())
            bad['phase'] += int(np.asarray(ph).sum())
        report['per_loader'][k] = dict(shots=int(nb * a.batch), qubits=c.num_qubits, **bad)
        total_bad += sum(bad.values())
        print(k, report['per_loader'][k], flush=True)
    report['total_shots'] = sum(v['shots'] for v in report['per_loader'].values())
    report['total_failures'] = total_bad
    report['full_xor_pass'] = total_bad == 0
    report['seconds'] = round(time.time() - t0, 1)
    json.dump(report, open(a.out, 'w'), indent=2)
    print(json.dumps({k: report[k] for k in ('total_shots', 'total_failures', 'full_xor_pass', 'seconds')}))


if __name__ == '__main__':
    main()
