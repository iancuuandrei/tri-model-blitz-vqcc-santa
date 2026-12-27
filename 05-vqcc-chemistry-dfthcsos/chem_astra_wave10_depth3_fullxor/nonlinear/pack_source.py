# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from archive import write_zip,sha,dump
import zipfile
def package():
    files='''LICENSE NOTICE NOTICE.upstream README.md provenance.json.upstream guarded.npz fixture.npz
compiler.py bounded.py native.py synth.py sieve.py generic.py ablation.py all38.py solve143.py
alternate47.py archive.py chem.py discover.py emit.py finish.py kmb.py linear.py material.py narrow.py
pad.py planes.py relation.py stratified.py support38.py symmetry.py triangular.py verify_all.py
cuts.cc discover_47_spaces.cc finish.cc narrow.cc pad.cc rank_completion.cc relation.cc sieve.cc
solve_47_walsh.cc subalgebra.cc exacttail.inc residue.inc tower.inc verify.sh official.sha256
defect.py lift38.py probe38.py split56.py dual38.cc wide38.cc pack_source.py bond.py auditdual.py freeze.py keeper.cc keeper.py realize.py morecache.py rightsearch.py checkmutations.py'''.split()
    assert len(set(files))==len(files)
    assert all(Path(n).is_file()for n in files)
    assert sha('guarded.npz')=='aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8'
    assert sha('fixture.npz')=='bebbd70bd48d32c432d76cc795b8a16ee7b0f63b90290a0e3668f988edb333bf'
    write_zip('source.zip',[(n,n) for n in sorted(files)])
    dump('source-inventory.json',dict(zip_sha256=sha('source.zip'),members={n:sha(n)for n in sorted(files)}))
    print(len(files),'files',sha('source.zip'),flush=True)
if __name__=='__main__':package()