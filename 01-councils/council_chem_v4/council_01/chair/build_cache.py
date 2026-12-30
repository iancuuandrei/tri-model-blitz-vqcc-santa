# SPDX-License-Identifier: Apache-2.0
import hashlib, sys, numpy as np
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.reference import check_fcidump, load_reference, load_fixed_shifts, UPPER_ENERGY
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

fc_path = check_fcidump()
fc_sha = hashlib.sha256(fc_path.read_bytes()).hexdigest()
ref = load_reference(fc_path)
shifts = load_fixed_shifts()
N = int(ref["orbitals"])
S = np.asarray(symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))

# Isometric lower-triangle packing of (76,76) symmetric matrices -> 2926 vector (off-diag * sqrt(2))
tril_i, tril_j = np.tril_indices(N)
w_pair = np.where(tril_i == tril_j, 1.0, np.sqrt(2.0))
tei = ref["tei"]
M_packed = tei[np.ix_(tril_i, tril_j)] if False else None
# Build exact 2926x2926 chemist-order ERI matrix M_packed[(p,q),(r,s)] = w_pq * w_rs * tei[p,q,r,s]
# Reshape tei (N,N,N,N) -> (N*N, N*N) then index lower triangle flat indices
flat_idx = tril_i * N + tril_j
M_packed = tei.reshape(N*N, N*N)[np.ix_(flat_idx, flat_idx)] * np.outer(w_pair, w_pair)
# Shift term: (S x I + I x S)/2 in packed coords: s_vec @ i_vec^T + i_vec @ s_vec^T / 2
s_vec = S[tril_i, tril_j] * w_pair
i_vec = np.eye(N)[tril_i, tril_j] * w_pair
M_shifted = M_packed + 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))

np.savez(
    "femoco_ref_cache.npz",
    orbitals=np.int64(N),
    electrons=np.int64(ref["electrons"]),
    ecore=np.float64(ref["ecore"]),
    energy_upper=np.float64(UPPER_ENERGY),
    oei=np.asarray(ref["oei"], dtype=np.float64),
    h1_thc=np.asarray(ref["h1_thc"], dtype=np.float64),
    S=S,
    beta_1=np.float64(beta_1),
    H1_I=np.asarray(shifts["H1_I"], dtype=np.float64),
    Hsym_lower=np.asarray(shifts["Hsym_lower"], dtype=np.float64),
    tril_i=tril_i.astype(np.int64),
    tril_j=tril_j.astype(np.int64),
    w_pair=w_pair.astype(np.float64),
    M_packed=M_packed.astype(np.float64),
    M_shifted=M_shifted.astype(np.float64),
    fcidump_sha256=np.array(fc_sha),
)
print("CACHE_OK norm_M=", float(np.linalg.norm(M_packed)), "norm_Ms=", float(np.linalg.norm(M_shifted)), "fc_sha=", fc_sha[:16])
