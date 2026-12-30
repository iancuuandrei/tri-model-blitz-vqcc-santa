# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97). Fixed lower physical words, no sign rewrite. Givens reconstruction from Astra 89."""
from pathlib import Path
import numpy as np
import hashlib
from columns93 import ends,gd,pack
INPUT='f53a4cf43085263557253bc787938ef3639f0c61352bcd819c3dccaaadbb03cc'
WORDS='b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd'
def sha256(data):return hashlib.sha256(data).hexdigest()

def load_table(path):
    if sha256(Path(path).read_bytes())!=INPUT:raise ValueError("wrong lower input")
    with np.load(path,allow_pickle=False) as z:
        a=dict(z)
    q,e=a["angle_words"],a["tree_edges"]
    assert q.shape==(1473,75) and q.dtype==np.uint8 and q.max()<128
    assert sha256(q.tobytes())==WORDS and e.shape==(75,2) and int(a["brot"])==7
    assert a["W"].shape==(11,127,37) and a["U"].shape==(11,127,76)
    assert np.array_equal(gd(q),gd(q[::16,:5])[np.arange(len(q))[:,None]//16,np.arange(75)%5])
    # Match the row normalization used in Astra 96's physical decoder.
    v=reconstruct_u_vectors(q[76:].astype(np.float64)/64,e)
    v/=np.maximum(1e-30,np.linalg.norm(v,axis=-1,keepdims=True))
    err=float(np.max(np.abs(v.reshape(a["U"].shape)-a["U"])))
    assert err==0.,err
    q.flags.writeable=False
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


