# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss,peak_rss
limit_rss(200)
import os,sys,hashlib,json
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
ver=Path.cwd().parents[1]/'data/official/verifiers'
sys.path.insert(0,str(ver))
sys.path.insert(0,str(ver.parents[3]/'00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km'))
from dfthcsos import verify as v
out={}
for r,b,c in [(9,127,48),(9,127,45),(9,111,47),(8,118,53)]:
 costs=v.heuristic_costs(76,r,b,c,7)
 a=76+r*b
 n=(a-1).bit_length()
 q=costs['persistent_qubits']+35+max(128-n-35,costs['temporary_qubits'])
 out[f'{r}_{b}_{c}']=dict(heuristic=costs,A=a,selection_bits=n,Q=q,T_nl=costs['toffoli'],width_assumed=128,J=5)
pin=hashlib.sha256(Path(v.__file__).read_bytes()).hexdigest()
assert pin=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
assert peak_rss()<240000000
Path('receipts/cost146.json').write_text(json.dumps(dict(verifier=pin,shapes=out,rss_peak=peak_rss()),indent=2))
for k,v in out.items():print(k,v['Q'],v['T_nl'])

