# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
import limit
import guard159 as g
import json
comp=root.parent/'chem_v10_159_neon_hybrid_compiler_and_a1219_a1360_repair'
sys.path.insert(1,str(comp))
g.setup_apache_paths()
g.DIR_121=g.SOTA_DIR/"chem_v9_121_global_minrank_steered_cczif_compiler"
sys.modules["guard131"]=g
sys.modules["guard125"]=g
assert g.sha256_file(comp/'v10_hybrid_compile_v159.py')=='0a6b1e19b4f635eeb1c339126e0a281cc9207d813db394666867e48e48df4fc6'
source=root/'inputs/source_candidate.npz'
assert g.sha256_file(source)=='7ed4a21bdcaa1976937024ef8ad79ec2fc2be3ec19b7ad1809634592cdee0d97'
for name,h in json.loads((root/'inputs/official.json').read_text()).items():
    assert g.sha256_file(g.VERIFIER_DIR/'dfthcsos'/name)==h
import numpy as np
from dfthcsos import verify as v
limit.check()
def raw(path):
    with np.load(path,allow_pickle=False) as data:
        print({k:(a.shape,str(a.dtype)) for k,a in data.items()})
        words=data['angle_words'];tree=data['tree_edges']
    x=v.load_inputs(path)
    m=v.evaluate_words(x,words,tree,7)
    m.update(PASS=v.passes_accuracy(m),sha256=g.sha256_file(path),angle_sha256=g.sha256_bytes(words.tobytes()),tree_sha256=g.sha256_bytes(tree.tobytes()))
    print(m)
    return m
def pair(words,k):
    nxt=words[:,k*5:k*5+5].astype(np.uint8)
    return (words[:,k*5-5:k*5].astype(np.uint8) if k else np.zeros_like(nxt),nxt)
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='raw':
        m=raw(source)
        assert m['PASS'] and m['gap_in_domain'] and m['E_gap']>3.914898 and m['Lambda']>49
        g.safe_dump_json('verify_logs/raw_input.json',m)
    elif cmd=='structure':
        import v10_hybrid_compile_v159 as h
        words,fac,shape=h.load_candidate_input(source)
        assert shape==(11,127,35)
        limit.check()
        info=[dict(k=k,**h.inspect_batch_v159(*pair(words,k))) for k in range(15)]
        for t in info:print(*(t[key] for key in ['k','carrier_family','m','L','m8','batch_class']))
        g.safe_dump_json('verify_logs/structure.json',info)
    else:
        import runpy
        runpy.run_path(str(root/(cmd+'.py')),run_name='__main__')
    print(limit.check())

