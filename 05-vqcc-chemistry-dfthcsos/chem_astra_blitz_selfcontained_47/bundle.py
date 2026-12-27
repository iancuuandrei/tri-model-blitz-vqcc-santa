# SPDX-License-Identifier: Apache-2.0
"""Deterministic source allowlist. No generated plan, basis or KMB inputs."""
from pathlib import Path
import sys,zipfile,hashlib,json
fixed="""LICENSE NOTICE.upstream provenance.json.upstream
inherited/public.npz inherited/guarded.npz inherited/guard.log inherited/guarded.npz.json
inherited/cuts.cc inherited/tower.cc inherited/exacttail.cc
linear.py support38.py pad.cc pad.py finish.cc finish.py narrow.cc narrow.py relation.cc relation.py
subalgebra.cc solve143.py all38.py build38.py k0_probe.cc k0_probe.py
solve_47_walsh.cc discover_47_spaces.cc discover.py planes.py material.py search.py
point_search.py encode_points.py closure.py terminal_sat.py erase.cc
emit.py verify_all.py dump_kmb.py qualify.py avx_proof.cc
raw_angles.py audit_inputs.py reguard.py chem.py
env.sh fast_verify.sh verify_serial.sh serialize.sh admit.sh replay.py bundle.py selection.json""".split()
def pack(filename):
    with zipfile.ZipFile(filename,'w') as z:
        for f in fixed+['README.md','NOTICE','experiments.py','alternate47.py','stratified.py','rank_completion.cc','validate_artifacts.py']:
            info=zipfile.ZipInfo(f,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,Path(f).read_bytes())
    with zipfile.ZipFile(filename) as z:
        assert not z.testzip() and not any(p.endswith(('.kmb','.plan','.dll','.exe','.so','.npy')) or p.endswith('spaces.json') for p in z.namelist())
        if len(sys.argv)>2:
            dest=Path(sys.argv[2]);dest.mkdir(exist_ok=False);z.extractall(dest)
    print(filename,hashlib.sha256(Path(filename).read_bytes()).hexdigest())
if __name__=='__main__':pack(sys.argv[1])
