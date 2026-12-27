# SPDX-License-Identifier: Apache-2.0
"""Bind verifier receipts, serialized circuits, proofs and deterministic archive."""
from pathlib import Path
import json,sys,hashlib,zipfile,shutil,re
import numpy as np
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dump(path,z):
    Path(path).write_bytes((json.dumps(z,indent=2)+'\n').encode())
