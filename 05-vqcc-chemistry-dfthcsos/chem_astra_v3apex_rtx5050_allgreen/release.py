# SPDX-License-Identifier: Apache-2.0
"""Publish a previously checked V3 result or a byte-identical preferred alias."""
import sys,json,shutil
from readback import HERE,digest

def copy_receipt(path,out,rec):
    assert digest(path)==rec["archive_sha256"] and rec["passes_chemistry"]
    assert out.parent==HERE and out.name.startswith("submission") and out.suffix==".npz"
    assert out.name.endswith("_official.npz") or rec["gate"]
    assert not out.exists() and not out.with_suffix(".json").exists()
    shutil.copyfile(path,out)
    assert digest(out)==rec["archive_sha256"]
    out.with_suffix(".json").write_text(json.dumps(dict(rec,archive=out.name,source=str(path.relative_to(HERE))),indent=2)+"\n")
    print(out.name,digest(out),rec["official"])

def release(path,name):
    if path.is_dir():
        rec=json.loads((path/"best.json").read_text())
        path=path/"candidates"/rec["stage"]/rec["archive"]
    else:
        rec=json.loads(path.with_suffix(".json").read_text())
    copy_receipt(path,HERE/name,rec)

if __name__=="__main__":
    release(HERE/sys.argv[1],sys.argv[2])
