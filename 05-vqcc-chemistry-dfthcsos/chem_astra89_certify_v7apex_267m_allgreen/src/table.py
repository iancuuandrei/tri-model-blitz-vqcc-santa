# SPDX-License-Identifier: Apache-2.0
"""Astra 89. Pinned V7-APEX inputs and exact 16-row sign gauge. Adapted from Astra 86."""
import hashlib
from pathlib import Path
import numpy as np
import leader as lead
PINS = {
    "A": ("cda47332e2645fd52aa3535556e71c6dc4cf5860c6a12d0f02ff1014d31e51d2",
          "dacf6aecf41cdf13676e157733e657d9ab17218a6395541269e4e2eabb8bbea3"),
    "B": ("5d23a150f0227276f2cee526d8b7ced96af1dba0bdf8ebcc1a242b6c7ae45945",
          "e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99")
}
G16 = (2809586085442344206509274088, 6756858460527638977015111160, 236750565354621500910968446, 9097761219445735885918890774, 5762834138520662253994097540)
GAUGE = tuple(sum(((v>>(h//2))&1)<<h for h in range(185)) for v in G16)
def sha256(data):return hashlib.sha256(data).hexdigest()
def load_table(path):
    pin = sha256(Path(path).read_bytes())
    label, = [name for name,(h,_) in PINS.items() if h==pin]
    with np.load(path,allow_pickle=False) as z:
        a = dict(z)
    q,e = a["angle_words"],a["tree_edges"]
    assert q.shape == (1473,75) and e.shape == (75,2) and q.max() < 128
    assert a["W"].shape == (11,127,37) and a["U"].shape == (11,127,76)
    g = np.array([unpack(v,93) for v in G16]).T[np.arange(len(q))//16]
    y,err = plant(q,e,g)
    assert sha256(y.tobytes()) == PINS[label][1]
    u = reconstruct_u_vectors(y.astype("float64")/64,e)[76:].reshape(11,127,76)
    err=max(err,float(np.max(abs(abs(u)-abs(a['U'])))))
    assert err<1.e-13
    if label=="A":
        assert np.array_equal(q,y)
    else:
        a.update(angle_words=y,U=u)
    assert int(a['brot'])==7
    return a,err

def reconstruct_u_vectors(theta_over_pi: np.ndarray, tree_edges: np.ndarray) -> np.ndarray:
    """Pure-NumPy Givens-tree orbital vector reconstruction."""
    angles = np.asarray(theta_over_pi, dtype=np.float64)
    edges = np.asarray(tree_edges, dtype=np.int64)
    num_vectors, num_angles = angles.shape
    vectors = np.zeros((num_vectors, num_angles + 1), dtype=np.float64)
    vectors[:, 0] = 1.0
    for angle_index, (parent, child) in enumerate(edges):
        pv = vectors[:, parent].copy()
        cv = vectors[:, child].copy()
        theta = np.pi * angles[:, angle_index]
        c = np.cos(theta)
        s = np.sin(theta)
        vectors[:, parent] = c * pv - s * cv
        vectors[:, child] = s * pv + c * cv
    return vectors


def pack(x):return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def unpack(x,n):return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
bits=lead._bits
xor=lambda a,m:lead._mul_basis(m,a)
def gd(y):return (y>>6)^((y>>5)&1)
def plant(q,e,g):
    # #80 synth.plant, extended to arbitrary blocks per address.
    w=q.astype('i8').copy(); s=np.zeros((len(w),76),'i8')
    for k in range(74,-1,-1):
        p,c=e[k]
        t=w[:,k]*(1-2*(s[:,p]^s[:,c]))%128
        flip=(t>>6)^((t>>5)&1)^g[:,k%5]
        w[:,k]=t^(flip<<6)
        s[:,p]^=flip
    assert np.array_equal(gd(w),g[:,np.arange(75)%5])
    err=float(np.max(abs(reconstruct_u_vectors(w/64,e)-(1-2*s[:,:1])*reconstruct_u_vectors(q/64,e))))
    assert err<1.e-13
    return w.astype('u1'),err
def ends(y,k):
    nxt=y[:,5*k:5*k+5]
    return (np.zeros_like(nxt) if not k else y[:,5*k-5:5*k]),nxt
def dbits(q):return ((q[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(q),30)
def mixes(v,M):
    a=np.arange(len(v));return v^v[a%M]^v[a//M*M]^v[0]
def colbasis(V):
    b={};ix=[];out=[]
    for j,c in enumerate(V.T):
        v=pack(c);a=lead._solve(b,v)
        if a is None:
            a=1<<len(ix);lead._add(b,v,a);ix.append(j);out.append(0)
        for k in bits(a):out[k]|=1<<j
    return ix,out
