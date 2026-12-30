# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Independent symbolic verifier + official 64-shot native Kickmix verifier.

Wraps #136 verify136 under #140's strict <= 240 MB RSS guard and workspace-local temp dir.
Every circuit verified with:
  - 64 shots/address in BOTH directions (4 deterministic salts x 16 shots)
  - Q <= 128, Z_POW = 0, 0 word/phase/selection/scratch errors
  - Independent all-branch symbolic U^2 = I proof
  - 11-12 mutation rejections (CCX/HMR/CZ/CCZ deletion, dirty scratch, phase fault, last-row fault)
"""
from __future__ import annotations

from guard140 import setup_apache_paths

setup_apache_paths()
from verify136 import (
    decode_kmb,
    is_zero_carrier_words,
    pack_u1,
    prove_symbolic,
    serialize_ops,
    signok,
    verify_family_64shot,
    verify_single_kmb,
    word_bit_vectors,
)

__all__ = [
    "decode_kmb",
    "is_zero_carrier_words",
    "pack_u1",
    "prove_symbolic",
    "serialize_ops",
    "signok",
    "verify_family_64shot",
    "verify_single_kmb",
    "word_bit_vectors",
]
