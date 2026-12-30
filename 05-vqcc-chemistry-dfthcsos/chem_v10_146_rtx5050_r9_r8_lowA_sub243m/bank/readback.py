# Adapted by #146 for non-singleton partial banks and stricter limits. SPDX-License-Identifier: Apache-2.0
# Astra 96: request 1038 MiB, allow four MiB accounting margin.
# Modified by Astra #91 for the scout envelope.
# Modified 2026 by V7-APEX contributors.
#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
# V5 restricts shape and enforces a single strict cap.
"""CPU-only archive readback. The official modules are imported unchanged."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
assert os.environ["CUDA_VISIBLE_DEVICES"] in ("","0")
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from working_set import limit_rss,peak_rss
if __name__=="__main__": limit_rss(1038)
import numpy as np

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE.parents[2] / "data/official/verifiers/dfthcsos"
sys.path.insert(0,str(OFFICIAL.parent))
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

PINS = {
    "FCIDUMP": "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd",
    "shifts": "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87",
    "checker": "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8",
    "reference": "a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39"
}
N = 76


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load():
    hashes = dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),
                  shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),
                  reference=digest(ref.__file__))
    if hashes!=PINS:
        raise ValueError(hashes)
    return __import__("fcicache90").reference(ref),ref.load_fixed_shifts()




