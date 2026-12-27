# SPDX-License-Identifier: Apache-2.0
"""Reconcile serialized stages, individual guarded gates and traced call paths.
Use from a built source directory, with guard11.rs compiled into tmp/guard_replay.exe.
"""
import csv,json,sys,subprocess,os,statistics
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from post import K,digest
from stage_charges import replay
from validate import SALTS
from account import compile_counts
def read(p):return json.loads(Path(p).read_text())
def group(stage,path):
    names=[k.split('/')[-1] for k in path.split(' > ')]
    def child(t):
        j=len(names)-1-names[::-1].index(t)
        return names[j+1] if j+1<len(names) else 'swap'
    if 'fwalk_unified' in names:
        key=child('fwalk_unified')
        return {'xform_gf16':'Scalar polynomial transforms','xform3_polarized':'Three-row polarized transforms',
        'cross':'Cross interpolation','multi_div':'Lower three divisions and restore','restore':'Lower three divisions and restore',
        'source_return':'Return of source ratios','source_reentry':'Reentry of second ratio','divide_deferred':'First ratio',
        'source_to_payloads':'Upper payload division and ratio return','single':'Final single return',
        'centre_outer154':'Central recurrence','product':'Cell zero in walk','xor_product':'Cell zero in walk',
        'restore_divide':'Upper payload restoration with first ratio','restore_divide_fused0':'Upper payload restoration with first ratio'}[key]
    if 'final_cells_fused0' in names:return 'Hermite cells and top traces'
    if 'finish_map' in names:
        key=child('finish_map')
        return 'Outer scalar operations' if key in ['scalar','mul_keep'] else 'Outer polynomial border'
    if not ('prefix' in names or 'closing' in names):return 'Gauge'
    k=child('prefix' if 'prefix' in names else 'closing')
    if k in ['forward','reverse']:
        if 'stream' in names:return 'Carry quotient phases'
        if 'inverse_deferred' in names:return 'Carry pivot inverses'
        return 'Carry products including next inputs'
    return {'old_double':'Double recurrence','single':'Single recurrence','hoist_block':'Cubic interpolation',
    'update':'Chart exit','carry2':'Second carry','carry_rebuild':'First carry','emit_prefix':'Carry products including next inputs',
    'gf24_inverse_deferred_169':'Wide reciprocals','gf24_inverse_closed_231':'Wide reciprocals',
    'inverse_deferred':'Narrow second reciprocals','inverse_closed':'Narrow second reciprocals',
    'prev_flag':'Previous flag recovery','swap':'Swap','erase_zero_flag':'Zero test or erasure','zero':'Zero test or erasure',
    'restore':'Final pivot with chart','divide_two_fused_chart16':'Final pivot with chart'}[k]
def write(name,labels,rows):
    with (base/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(labels);w.writerows(rows)
def main():
    report=read('dqi.resources.json')
    tag=report['sha256'][:16]
    loc=Path('receipts')/tag
    assert digest(Path('dqi.kmb'))==report['sha256']
    projected=Path('receipts/counts')
    if not (projected/'model.json').exists():compile_counts('dqi.kmb',projected)
    table=[];hits=defaultdict(list)
    for i in range(5):
        d=read(loc/f'engine-{i}.json');assert d['salt']==SALTS[i]
        outfile=base/f'guard-{i}.csv'
        os.environ['GATE_CSV']=str(outfile)
        counts=replay(projected,Path('dqi.resources.json'),loc/f'engine-{i}.json')
        table.append(counts)
        fresh=defaultdict(list)
        for row in csv.reader(outfile.open()):
            index,op,total=map(int,row)
            st=report['stages'][index]['stage']
            fresh[st].append((op+40 if op==9 else 49 if op==8 else 50,total))
        for st,v in fresh.items():hits[st].append(np.array([z for op,z in v],dtype=np.int64))
    write('charged-stages.csv',['stage','static','default','A','B','C','D','five_salt_mean','first_three_mean'],
        [[r['stage'],r['static_T'],*v,statistics.mean(v),statistics.mean(v[:3])]for r in [*report['stages'],dict(stage='total',static_T=report['static_T'])] for v in [[c[r['stage']]for c in table]]])
    trace=Path(sys.argv[1]) if len(sys.argv)>1 else Path('stack')
    paths=read(trace/'calls.json')
    order=np.array(read(trace/'path_order.json'))
    assert np.bincount(order).tolist()==[r['static_T']for r in paths]
    assert read(trace/'full.resources.json')['sha256']==read('stack/full.resources.json')['sha256']
    orig=read('stack/local/merged.resources.json')
    patches=read('receipts/cache11/certified.json')
    k=K.read('dqi.kmb')
    q=k.op_types
    by_group={}
    rows=[]
    for si,s in enumerate(report['stages']):
        st=s['stage']
        if st not in ('extract','extract_return','converter','converter_return'):continue
        pos=np.flatnonzero([r['stage']==st for r in paths])
        assert pos[-1]-pos[0]+1==len(pos)
        seq=order[(order>=pos[0])&(order<=pos[-1])]
        names=[group(st,paths[i]['path']) for i in pos]
        old=orig['stages'][si]
        cand=[t for t in patches if t['stage']==st]
        ops=q[s['start']:s['stop']]
        idx=np.flatnonzero((ops&48)==48)
        assert len(idx)==s['static_T']
        drops=[]
        for j,t in enumerate(cand):
            # Two inserted CX before this replay, four extra instructions per prior pair.
            ref=t['last']-old['start']+4*j+2
            assert list(ops[ref:ref+3])==[33,80,160]
            drops.append(int(np.searchsorted(idx,ref))+j)
        seq=np.delete(seq,drops)
        static=Counter(seq.tolist())
        charged=np.tile(np.bincount(seq,minlength=len(paths)),(5,1))*102400
        if st.endswith('_return'):
            assert len(seq)==s['static_T']
            depth=np.cumsum((ops==129).astype('i4')-(ops==1).astype('i4'))
            selected=(depth[idx]>0)|(ops[idx]&128!=0)
            assert selected.sum()==s['conditional_T']
            for i,a in enumerate(hits[st]):
                assert selected.sum()==len(a)
                np.add.at(charged[i],seq[selected],a-102400)
        agg=defaultdict(lambda:np.zeros(6,dtype=np.int64))
        for i,label in zip(pos,names):
            piece=[int(static[i]),*map(int,charged[:,i])]
            agg[label]+=piece
            rows.append([st,label,*piece,paths[i]['path']])
        if st=='converter':
            agg['Hermite cells and top traces']-=np.array([273]+[273*102400]*5)
            rows.append([st,'Hermite cells and top traces',-273,*([-273*102400]*5),'joint jet lowering'])
        total=sum(agg.values())
        assert total[0]==s['static_T']
        assert all(v/102400==c[st] for v,c in zip(total[1:],table)),(st,total,[c[st]for c in table])
        by_group[st]=agg
    write('charged-paths.csv',['stage','group','static','default_gate_shots','A_gate_shots','B_gate_shots','C_gate_shots','D_gate_shots','path'],rows)
    for st in ('extract','converter'):
        a,b=[by_group[k]for k in (st,st+'_return')]
        entries=[]
        for name in sorted(a.keys()|b.keys()):
            x,y=a[name],b[name]
            av=sum(x[1:])/512000;bv=sum(y[1:])/512000
            entries.append([name,x[0],y[0],av,bv,bv-av])
        write(st+'-asymmetry.csv',['family','forward_static','return_static','forward_mean','return_mean','extra_return'],entries)
        print(st,sum(t[-1] for t in entries),flush=True)
if __name__=='__main__':
    base=Path('receipts/detail')
    base.mkdir(exist_ok=True,parents=True)
    main()
