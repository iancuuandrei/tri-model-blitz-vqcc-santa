# SPDX-License-Identifier: Apache-2.0
"""Astra 97. Fixed B2close physical words, no sign rewrite. Givens reconstruction from Astra 89."""
from pathlib import Path
import numpy as np
import hashlib
from columns93 import ends,gd,pack
INPUT='2de22fd7c36f589ce0089cb281d524e3748f84c6a102ab9ef8026119c13a98e6'
WORDS='c1a6db1538ac29f8d702949f8a65482da3418a24686ea47f106f17680b836bd7'
def sha256(data):return hashlib.sha256(data).hexdigest()

def load_table(path):
    if sha256(Path(path).read_bytes())!=INPUT:raise ValueError("wrong B2close input")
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


