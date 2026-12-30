# SPDX-License-Identifier: Apache-2.0
from start import *
from dfthcsos.verify import heuristic_costs,resource_costs
from verify136 import _circuit_from_kmb_bytes
import types,gc
shapes=[(14,95,29),(15,95,27),(18,95,22),(20,95,20),(12,111,33),(12,111,35),(16,79,25),(20,63,22)]
def read(p):return json.loads(Path(p).read_text())
def compute():
    receipts={};passes={};rows=[];num=0
    for p in sorted(Path('proofs').glob('*.json')):
        z=read(p);f=z['official'];ds=z['details']
        assert f['verified'] and f['shots_per_addr_per_dir']==64 and f['max_qubits']<=128
        assert sum(b['repeats'] for b in f['batches'])==64
        assert not any(f[s] for s in ['total_ccz_if','word_errors','scratch_errors','phase_errors','selection_errors','z_pow'])
        assert f['observed_mean_one_way_pass']==sum(d['ccx'] for d in ds)
        words=[]
        for d,r in zip(ds,f['records'],strict=True):
            assert d['sha256']==r['sha256']==g.sha256_file('kmb/'+d['key']+'.kmb')
            assert len(d['mutations'])>=11
            words.append(np.load('fixtures/'+d['key']+'.npz')['nxt'])
        assert g.sha256_bytes(np.hstack(words).tobytes())==f['words_sha256']
        receipts[p.stem]=dict(A=f['A'],n=len(ds),ccx=[d['ccx'] for d in ds],q=f['max_qubits'],min_rejections=min(len(d['mutations']) for d in ds),sha256=g.sha256_file(p))
        num+=len(ds)
    for k in (7,8,9,10):
        prefix=f'k{k}_A1406'
        fam=k in (8,9)
        tag=prefix+('_family' if fam else '')
        rr=receipts[tag];qs=rr['q']
        ccx=sum(rr['ccx']) if fam else rr['ccx'][0]+14*rr['ccx'][1]
        passes[k]=dict(ccx=ccx,q=qs,source=tag,full_verified=fam)
        circs=[_circuit_from_kmb_bytes(Path('kmb/'+rec['key']+'.kmb').read_bytes()) for rec in read('proofs/'+tag+'.json')['details']]
        for R,B,C in shapes:
            A=76+R*B
            h=heuristic_costs(76,R,B,C,7)
            Q=35+h['persistent_qubits']+max(h['temporary_qubits'],qs-46)
            T=h['toffoli']+2*ccx
            resources=resource_costs(types.SimpleNamespace(w=np.empty((R,B,C)),num_orbitals=76),circs,7,2*ccx)
            assert resources['qubits']==Q and resources['toffoli']==T
            rows.append(dict(shape=f'{R}/{B}/{C}',A=A,k=k,ccx_pass=ccx,q_angles=qs,T=T,Q=Q,heuristic=h,lambda_ref=46.94,score=46.94*Q*T,max_lambda_190M=190e6/(Q*T),status='PROJECTED'))
        del circs;gc.collect()
    g.safe_dump_json('price_table_gl11_v160.json',dict(verified_fixtures=num,receipts=receipts,passes=passes,rows=rows,assumption='46.94 from #153 pricing convention. k=7 and k=10 use B0+14*B1. No chemistry implied.'))
    for r in rows:
        if r['shape']=='14/95/29':print(r)
    print(num,passes,cap())
if __name__=='__main__':compute()

