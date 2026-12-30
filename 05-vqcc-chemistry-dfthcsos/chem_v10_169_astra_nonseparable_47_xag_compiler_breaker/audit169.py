# SPDX-License-Identifier: Apache-2.0
"""Exact finite counts for a restricted class and consistency checks over saved receipts."""
from common import *
from deadcell_opt_166 import _gf2_rank
from verify153 import decode_kmb,analyze_toffoli_expectation
from collections import Counter
import math
def count(A,b,m,L,c):
    B=1<<b;H=A//B;h=H-1
    k1=((1<<h)-1)*((1<<L)-1)
    k2=k1*((1<<h)-2)*((1<<L)-2)//6
    D=(k1+k2)*((1<<m)-1)
    bits=h*L*m
    ways=term=1
    n=0
    while ways.bit_length()<=bits:
        n+=1
        term=term*(D-n+1)//n
        ways+=term
    cost_hi=H-(1+11-b+c)
    cost_lo=L-b
    return dict(A=A,b=b,L=L,m=m,carriers=c,full_banks=H,tail=A%B,high=cost_hi,low=cost_lo,
        scratch=128-35-(A-1).bit_length(),excess=max(0,cost_hi+cost_lo-82),entropy_bits=bits,
        dictionaries=str(D),universal_writes=n,universal_total=n+cost_hi+cost_lo,
        bits_before=(ways-term).bit_length()-1,bits_at=ways.bit_length()-1)
def matrix(x,y):
    info=inspect_batch_v166(x,y)
    rs=[]
    for b in [3,4,5]:
        H=len(x)//(1<<b)
        arr=(x^y)[:H*(1<<b)]
        X,F,_,_,lst=contract_general(arr,b)
        X=X[1:,lst,:]
        r=_gf2_rank(X.reshape(H-1,-1))
        l=_gf2_rank(X.transpose(1,0,2).reshape(len(lst),-1))
        nbase=5 if b<=4 and np.any(x) else 0
        row=count(len(x),b,len(F),len(lst),nbase)
        row.update(rank_h=r,rank_l=l,write_lb=max((r+1)//2,len(F),(l+1)//2))
        row['instance_full_decoder_lb']=row['high']+row['low']+row['write_lb']
        if b==4 and len(lst) in (12,15):
            full=contract_general(arr,b)[0]
            grps=[P66,Q66] if len(lst)==12 else G555
            row['groups']=[int(_gf2_rank(full[1:,G].reshape(H-1,-1))) for G in grps]
            row['disjoint_lb']=row['high']+row['low']+sum((v+1)//2 for v in row['groups'])
        rs.append(row)
    return rs
def load(path):return json.loads(Path(path).read_text())
def main():
    ver=load('official.json');cand=load('candidate.json');cli=load('cli_full/compile_manifest.json')
    assert ver['status']=='PASS' and cand['sha256']==g.sha256_file('best.zip')==g.sha256_file('cli_full.zip')
    assert ver['resources']['angles_toffoli_per_pass']==cli['total_expected_one_way']==cand['cost']
    assert ver['verified_shots']==1473*64 and cli['family_verify']['verified']
    assert cand['original']==g.sha256_file(Z)
    orig,fac,_=load_candidate_input(Z)
    final,fac2,_=load_candidate_input('best.zip')
    assert np.array_equal(fac['tree_edges'],fac2['tree_edges'])
    for k in fac:
        if k not in ('U','angle_words'):assert np.array_equal(fac[k],fac2[k])
    receipts={};audit={}
    for path in sorted(Path('bench').glob('*.json')):
        r=load(path)
        v=r['verify']
        assert v['verified'] and v['sha256']==g.sha256_file(path.with_suffix('.kmb'))
        assert v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>=11 and v['qubits']<=128 and not any(v[t] for t in ('z_pow','selection_errors','word_errors','scratch_errors','phase_errors'))
        ep=np.load(path.with_suffix('.npz'))
        x=ep['prev'];y=ep['nxt']
        assert v['delta_sha256']==g.sha256_bytes((x^y).tobytes())
        nm=path.stem
        if nm.startswith(('original_B','joint_','matched_','m18_','order1297_')) or (nm.startswith('base') and nm.endswith('_B1')):
            audit[nm]=matrix(x,y)
        receipts[nm]=dict(receipt=path.as_posix(),kmb=path.with_suffix('.kmb').as_posix(),endpoints_sha256=g.sha256_file(path.with_suffix('.npz')),engine=r['meta']['engine'],**v)
    with zipfile.ZipFile('best.zip') as archive:
        for i,row in enumerate(cand['loaders']):
            h=g.sha256_bytes(archive.read(f'angle_k_{i}.kmb'))
            assert h==receipts[row['source']]['sha256']==cli['records'][i]['verify']['sha256']
    fresh=load('fresh18/compile_manifest.json')['records'][0]['verify']
    assert fresh['verified'] and fresh['sha256']==g.sha256_file('fresh18/angle_k_1.kmb')
    assert fresh['shots_per_addr_per_dir']==64 and fresh['mutations_rejected']>=11 and fresh['qubits']<=128 and not any(fresh[t] for t in ('z_pow','selection_errors','word_errors','scratch_errors','phase_errors'))
    peaks=[json.loads(line) for line in Path('logs/peak.jsonl').read_text().splitlines()]
    old=load(Z.parents[1]/'verify_logs'/'salt0.json')
    change={k:1000*(ver['metrics'][k]-old['metrics'][k]) for k in ('error_1','error_2')}
    assert max(map(abs,change.values()))<1e-9 and old['score']==255221641.2722467
    result=dict(fresh_m18=fresh,chemistry_delta_mHa=change,restricted_floor66=load('floor66.json'),B5_P_witness=load('floor5.json'),decision='GO',official=ver,baseline_score=255221641.2722467,saving=255221641.2722467-ver['score'],
        sha256=cand['sha256'],input_sha256={s.name:g.sha256_file(s) for s in sources},
        changed=cand['changed'],dead=cand['dead'],max_U_diff=cand['max_U_diff'],per_loader=cli['per_loader_ccx'],
        release_sources=[row['source'] for row in cand['loaders']],peak_rss_bytes=max([g.peak_rss_bytes()]+[r['peak_rss_bytes'] for r in peaks]),
        cli_reproduced_zip=True,verified_receipts=len(receipts),receipts=receipts,bounds=audit,
        scope='Complete banks, full separate decoders, rank-at-most-two mixed writes. Universal counts are worst-case, not instance minima. 1297 is a prefix and m18 pairs are synthetic.',
        exact66_summary={k:dict(Counter(str(row.get('possible')) for row in rows)) for k,rows in load('exact66.json').items()})
    g.safe_dump_json('results.json',result)
    for k in ['base1219_B1','order1297_B1','base1408_B1','original_B1','base1501_B1','original_B0','joint_B4','joint_B5','joint_B7','joint_B8','original_B10','original_B12','matched_B14']+[f'm18_{A}' for A in [1219,1297,1408,1473,1501]]:
        if k in audit:
            print(k,[(a['universal_total'],a['excess'],a['instance_full_decoder_lb']) for a in audit[k]],audit[k][1].get('groups'),audit[k][1].get('disjoint_lb'))
    print(result['verified_receipts'],result['peak_rss_bytes'],result['exact66_summary'])
if __name__=='__main__':main()


