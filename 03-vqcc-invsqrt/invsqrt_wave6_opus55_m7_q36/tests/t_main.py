"""MAIN standalone test: inject N_reg (21-bit) and d bits into wires for every x, run MAIN forward, compare the
digits with the integer model, run the undo, check restoration and cleanliness."""
import sys, time, os, pickle
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'gen')); sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, os.path.join(HERE, '..', 'tools'))
import numpy as np
from kit import Circ, Sim, set_reg
import stage_main as SM
import chain7 as M
AN = os.path.join(HERE, '..', 'analysis')


def load_frames():
    fr = {}
    for i in (3, 4, 5):
        pre = pickle.load(open(os.path.join(AN, f'frame_pre{i}_xag.pkl'), 'rb'))
        post = pickle.load(open(os.path.join(AN, f'frame_post{i}_xag.pkl'), 'rb'))
        fr[i] = {'pre': pre, 'post': post}
    return fr


def main():
    NQ = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rules = [(0, 0, 0, 1), (1, 0, 0, 1)]          # tail: c1 = s, c2 = NOT s, then round
    t0 = time.time()
    x = M.xs_all(); n, k = M.norm(x); Q, d, delta = M.root(n)
    S1 = M.div1(delta, d, F1=20); V = M.div2_dividend(S1); S2 = M.div2(V, d, F2=20)
    P2 = M.P_from(S2); Cf = M.ho_ideal_C(P2)
    Nreg = np.round(P2 + Cf).astype(np.int64)
    A = (d >> 1) & 127
    # model MAIN with the same tail rules (units 2^0, p_min = 0)
    import tailrules as TR
    S3 = M.nr_div((1 << 27) + Nreg, d, [t for t in range(18, -8, -1)], TR.make_lin(rules))
    c = Circ(NQ, nx=22)
    reg21 = list(range(21))
    D = list(range(21, 28))
    c.free = [w for w in range(NQ) if w >= 28]
    ms = SM.MainStage(c, reg21, D, load_frames(), tail_rules=rules)
    cut0 = len(c.ops)
    ms.forward(); cut1 = len(c.ops)
    print('MAIN fwd ops', cut1 - cut0, 'free after fwd', c.nfree(), flush=True)
    ms.undo(); cut2 = len(c.ops)
    s = Sim(c, outcome=17)
    set_reg(s, reg21, Nreg & ((1 << 21) - 1))
    set_reg(s, D, A)
    for w in range(28, NQ):
        s.bs.q[w] = s.bs.q[w] & 0
    s.run(cut1)
    tf = s.mean_toffoli()
    dw = ms.digit_wires()
    ok = True
    for yi, w in sorted(dw.items()):
        good = np.array_equal(s.wire(w), S3[yi - 1].astype(np.int64))
        if not good:
            print(' digit y%d mismatch on %d x' % (yi, int((s.wire(w) != S3[yi - 1]).sum())), flush=True)
            ok = False
    okf = np.array_equal(s.wire(ms.F[2]), S3[-1].astype(np.int64))
    print('MAIN digits ok', ok, 'final sign ok', okf, 'fwd tof', tf, flush=True)
    s.run()
    tu = s.mean_toffoli() - tf
    back = np.array_equal(s.reg(reg21), Nreg & ((1 << 21) - 1)) and np.array_equal(s.reg(D), A)
    clean = s.zero_except(reg21 + D)
    print('MAIN undo tof', tu, 'restored', back, 'dirty', clean, 'sign garbage', s.sign_any(), f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
