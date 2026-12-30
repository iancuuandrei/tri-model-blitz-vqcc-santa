"""Independent NORM-only exhaustive test. Run with a local source extraction name."""
from env_local import *
root = use_src(sys.argv[1])
from core import K, Tape, norm_root
import numpy as np
from collections import Counter

def check():
    start = time.perf_counter()
    xw = list(range(22))
    c = Tape(36)
    c.tag('NORM')
    fw = norm_root.st_norm(c, xw)
    f, r = list(c.ops), c.rev(c.ops)
    assert c.live == 26 and not set(fw) & set(c.free)
    assert len(set(fw)) == 4 and len(c.free) == 10
    assert tuple(norm_root.SMALL_N) == (4194301, 1527887, 1600561)
    assert [op for op in r if op[0] == 'Z' and op[2] == c.fold_e_phase]
    counts = [0] * 10
    n = 0
    phase_hash = hashlib.sha256()
    dispatch_hash = hashlib.sha256()
    for lo in range(1, N+1, 32768):
        x = np.arange(lo, min(lo+32768,N+1), dtype=np.int64)
        # One point per pair of leading zeroes, except x=1..3.
        k = sum((x < 4**j).astype(np.int64) for j in range(2,11))
        k[x <= 3] = 8
        w = x << (k * 2)
        for i,v in enumerate((4194301,1527887,1600561), 1): w[x==i] = v
        count = np.bincount(k, minlength=10)
        counts = [a + int(b) for a,b in zip(counts,count)]
        n += len(x)
        eighth = ((x >= 16) & (x <= 63)) ^ ((x >= 4) & (x <= 7)) ^ (x == 2)
        half = (x == 2) | (x == 3)
        for bit in (0,1):
            s = K.Sim(len(x),36,seed=2*lo+bit)
            s.set_word(xw,x)
            initial = s.q.copy()
            s.run(f)
            out_k, out_w = s.get_word(fw), s.get_word(xw)
            assert np.array_equal(out_k,k) and np.array_equal(out_w,w)
            assert not np.any(s.q[c.free])
            expected = (eighth.astype(np.uint64) << 61) ^ (half.astype(np.uint64) << 63)
            phase = s.ang + (s.sign.astype(np.uint64) << 63)
            assert np.array_equal(phase, expected)
            if not bit:
                dispatch_hash.update(((out_k << 22)|out_w).astype('<u4').tobytes())
                phase_hash.update(phase.astype('<u8').tobytes())
            s.bits[c.fold_e_phase] = np.full(len(x),bool(bit),dtype=bool)
            s.run(r)
            assert np.array_equal(s.q,initial) and not s.stack
            phase = s.ang + (s.sign.astype(np.uint64) << 63)
            if bit: expected ^= ((k >= 7).astype(np.uint64) << 63)
            assert np.array_equal(phase,expected)
    assert n == sum(counts) == N
    stats = dict(status='PASS', inputs=n, reverse_cases=2*n, fold_e_phase=[0,1],
        restored_x=True, clean_scratch=True, forward_eighth_and_half_turn=True, 
        leading_classes=counts, F_wires=fw, fold_id=c.fold_e_phase,
        phase_le_u64=phase_hash.hexdigest(), k22_or_w_le_u32=dispatch_hash.hexdigest(),
        norm_sha256=digest(root/'vendor/norm_root.py'),peak_qubits=c.peak,
        forward=c.toffolis_exp(f), reverse=c.toffolis_exp(r),
        forward_operations=Counter(o[0] for o in f), reverse_operations=Counter(o[0] for o in r),
        measurement_sampling='One simulated HMR record per input and fold bit. See measurement_proof for all outcomes.',
        elapsed_seconds=time.perf_counter()-start)
    print(json.dumps(stats))
    save(sys.argv[1]+'.interface.json',stats)
if __name__ == '__main__': check()
