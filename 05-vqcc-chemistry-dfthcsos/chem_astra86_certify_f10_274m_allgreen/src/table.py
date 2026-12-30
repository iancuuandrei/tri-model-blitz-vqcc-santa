# SPDX-License-Identifier: Apache-2.0
"""Astra 86. Eight-row sign gauge from the published f10 parameters.
Reconstruction adapted from Neon 77. Sign and GF(2) transforms adapted from Astra 84.
"""
import hashlib
from pathlib import Path
import numpy as np
import leader as lead
POST_SIGN = "a0fc1726047db5366204dde1733497146a7bc68922b3d85c1727bbc4964513ac"
# Five 185-bit sign choices, one per output lane. The low bit indexes the first bank.
GAUGE = (
    0x1730884f8cf7955db7d7881a5863a98eaf69800f9e3de98,
    0x9e1460d13d1d84bf8dc6966a732c984d938bb799dcf1a6,
    0xac9fc1f5dc3bfa18a3422f71e445e6179efe665f1df23e,
    0x95f332f2a7a143f441337954c383317c8ed74ea5c00d72,
    0x191ad5ece3f0d2cfe189dead2fa1e6d0c541f81e6430ef6,
)
def sha256(data):return hashlib.sha256(data).hexdigest()
def load_table(path):
    pin = Path(__file__).with_name("INPUT.sha256").read_text("ascii").split()[0]
    assert sha256(Path(path).read_bytes()) == pin, "Wrong f10 input"
    with np.load(path,allow_pickle=False) as z:
        a = dict(z)
    q,e = a["angle_words"],a["tree_edges"]
    assert q.shape == (1473,75) and e.shape == (75,2) and q.max() < 128
    assert a["W"].shape == (11,127,37) and a["U"].shape == (11,127,76)
    g = np.array([unpack(v,185) for v in GAUGE]).T[np.arange(len(q))//8]
    y,err = plant(q,e,g)
    assert sha256(y.tobytes()) == POST_SIGN
    a["angle_words"] = y
    a["U"] = reconstruct_u_vectors(y.astype("float64")/64,e)[76:].reshape(11,127,76)
    a["brot"] = np.int64(7)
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
