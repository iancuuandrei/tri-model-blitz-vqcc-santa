# SPDX-License-Identifier: Apache-2.0
"""Choose a measured passing table under the requested accuracy and normalization cap."""
from readback import HERE, digest, np
from release import copy_receipt
from resources import costs
import json

def select():
    values=[]
    for path in sorted((HERE/"runs").glob("*/*/candidates/*/candidate.npz")):
        rec=json.loads((path.parent/"dfthc_math.json").read_text())
        if rec["provisional_one_body"] or not rec["shape_target"]:
            continue
        m=rec["official"]
        if m["lambda_eff"]>46.945:
            continue
        assert digest(path)==rec["archive_sha256"]
        with np.load(path,allow_pickle=False) as z:
            q=z["angle_words"]
            assert np.array_equal(q>>6,(q>>5)&1)
        proj=costs(rec["shape"],m["lambda_eff"])["by_J"]
        c=min(proj,key=lambda v:v["model_48_score"])
        values.append((c["model_48_score"],max(m["error_1"],m["error_2"]),str(path),path,rec))
    winner=min(values)
    path,rec=winner[-2:]
    copy_receipt(path,HERE/"submission.npz",rec)
    print("Selected",path.relative_to(HERE),"from",len(values),"tight candidates")
    print("Projected #48 score",winner[0])
if __name__=="__main__":
    select()
