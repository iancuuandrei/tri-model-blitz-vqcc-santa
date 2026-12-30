# SPDX-License-Identifier: Apache-2.0
# Adapted from #77 compiler38 and compiler47 for variable heights and projected kernels.
from synth import *
import ctypes
lib=ct.CDLL(str(HERE/'planes81.dll'))
_bits=bits
def _gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]): v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv: v ^= piv[b]
            else: piv[b] = v; break
    pbits = sorted(piv.keys())
    for b in reversed(pbits):
        vb = piv[b]
        for b2 in pbits:
            if b2 < b and ((piv[b2] >> b) & 1): piv[b2] ^= vb
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for pb, pv in piv.items():
            if (pv >> fb) & 1: ns[idx, pb] = 1
    return ns


def _gf2_solve_mat(A_mat: np.ndarray, B_mat: np.ndarray) -> np.ndarray:
    R, N = A_mat.shape
    _, K = B_mat.shape
    piv = {}
    for ci in range(N):
        v = 0
        for r in np.flatnonzero(A_mat[:, ci]): v |= 1 << int(r)
        c = 1 << ci
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv:
                pv, pc = piv[b]; v ^= pv; c ^= pc
            else:
                piv[b] = (v, c); break
    X = np.zeros((N, K), dtype=np.uint8)
    for k in range(K):
        v = 0
        for r in np.flatnonzero(B_mat[:, k]): v |= 1 << int(r)
        c = 0
        while v:
            b = (v & -v).bit_length() - 1
            assert b in piv, f"GF(2) system unsolvable at col {k}, bit {b}!"
            pv, pc = piv[b]; v ^= pv; c ^= pc
        for ci in _bits(c): X[ci, k] = 1
    return X


def _solve_global_L_47(M_sub: np.ndarray, m: int, L: int, dt_list: list[int], seed: int, beam_w: int = 192, n_restarts: int = 8, n_threads: int = 2):
    """Run global FWHT paired-plane beam solver for L in {7, 8} on (91, L, m) tensor."""
    M_flat = M_sub.reshape(-1, L * m)
    phi0 = _gf2_nullspace(M_flat)
    d_phi = min(phi0.shape[0],96)
    if d_phi and len(phi0)>d_phi:phi0=(np.random.default_rng(seed).integers(0,2,(d_phi,len(phi0)),dtype='u1')@phi0)&1
    phi_L = np.zeros((d_phi, L), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(L):
        phi_L[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)
    phi_c = np.ascontiguousarray(phi_L, dtype=np.uint64)

    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    out_qlo = np.zeros(32, dtype=np.uint64)
    out_qhi = np.zeros(32, dtype=np.uint64)
    npairs = ctypes.c_int(0)

    fn = lib.solve_pairs_beam_l7_gen if L == 7 else lib.solve_pairs_beam_l8_gen
    chosen = None
    for dt in dt_list:
        if dt > d_phi or (L * m - dt) % 2 != 0:
            continue
        ok = fn(
            m, d_phi, dt, beam_w,
            phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            seed + 1000 * dt, n_restarts, n_threads,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_qlo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_qhi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.byref(npairs),
        )
        if ok:
            npv = int(npairs.value)
            chosen = (dt, npv, out_s[:npv].copy(), out_y[:npv].copy(), out_z[:npv].copy())
            break
    if chosen is None:return None,0
    dt, npv, s_arr, y_arr, z_arr = chosen

    B_mat = np.zeros((L * m, 2 * npv), dtype=np.uint8)
    for i in range(npv):
        sv = int(s_arr[i]); yv = int(y_arr[i]); zv = int(z_arr[i])
        sb = np.array([(sv >> o) & 1 for o in range(m)], dtype=np.uint8)
        for l in range(L):
            if (yv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i] = sb
            if (zv >> l) & 1: B_mat[l * m : (l + 1) * m, 2 * i + 1] = sb
    H_act = _gf2_solve_mat(B_mat, M_flat.T)
    assert np.array_equal((B_mat @ H_act) & 1, M_flat.T)

    pairs = []
    for i in range(npv):
        f_int = sum((1 << (int(r) + 1)) for r in np.flatnonzero(H_act[2 * i]))
        g_int = sum((1 << (int(r) + 1)) for r in np.flatnonzero(H_act[2 * i + 1]))
        pairs.append((int(s_arr[i]), int(y_arr[i]), int(z_arr[i]), f_int, g_int))
    return pairs, dt



for func in [lib.solve_pairs_beam_l7_gen,lib.solve_pairs_beam_l8_gen]:
    func.argtypes=[ct.c_int]*4+[ct.c_void_p,ct.c_uint64,ct.c_int,ct.c_int]+[ct.c_void_p]*6
    func.restype=ct.c_int
def simple(hL,m):
    """Pair two adjacent output directions across an odd low span."""
    L=hL.shape[1];r=[]
    def f(j,a):return packed((hL[:,a]>>j)&1)
    for j in range(m):
        for a in range(L%2,L,2):
            r.append((1<<j,1<<a,2<<a,f(j,a),f(j,a+1)))
    if L%2:
        # rewrite first fixed pair for each even/odd output pair
        r=[]
        for j in range(0,m,2):
            if j+1==m:
                r.append((1<<j,1,0,f(j,0),0))
            else:
                r.extend([(3<<j,1,2,f(j,0),f(j+1,1)),
                    (1<<j,2,4,f(j,1)^f(j+1,1),f(j,2)),
                    (2<<j,1,4,f(j+1,0)^f(j,0),f(j+1,2))])
            for o in range(j,min(j+2,m)):
                for a in range(1 if j+1==m else 3,L,2):
                    r.append((1<<o,1<<a,2<<a,f(o,a),f(o,a+1)))
    return r
def half(tensor,m,seed):
    H,L=tensor.shape
    r=list(range(m//2+2, max(0,m//2-3),-1))
    # For nearly-square maps the high mode can have only a few annihilators.
    if L*m>H and m>=8:
        x=((tensor[1:,:,None]>>np.arange(m,dtype='u8'))&1).astype('u1')
        dt=L*m-H+1
        if dt<min(r):r.extend([dt,dt-1])
        sol,d=_solve_global_L_47(x,m,L,[v for v in r if v>0],seed,8,1,1)
        if sol is not None:return sol
    return simple(tensor,m)
def terms(mix,fan,mode,seed=81):
    H,M=mix.shape;m=len(fan)
    def lift(s):return xor(fan,s)
    if mode=='47':
        p1=half(mix[:,1:9],m,seed)
        p2=half(mix[:,9:]^mix[:,1:8]^mix[:,8,None],m,seed+7)
        def lo(x):
            t=(x&127)<<1
            return t|((t^(255 if x&128 else 0))<<8)
        return [[(lift(s),lo(y),lo(z),f,g) for s,y,z,f,g in p1],
               [(lift(s),y<<9,z<<9,f,g) for s,y,z,f,g in p2]]
    if mode=='38':
        return [[(lift(s),y<<1,z<<1,f,g) for s,y,z,f,g in half(mix[:,1:],m,seed)]]
    assert mode in ('56','flat')
    p=[]
    for off in range(0,m,30):
        width=min(30,m-off)
        z,_=call_planes((mix>>off)&((1<<width)-1),np.zeros_like(mix),width,seed,5)
        p.extend((lift(s<<off),y,x,f,g) for s,y,x,f,g in z)
    return [p]
