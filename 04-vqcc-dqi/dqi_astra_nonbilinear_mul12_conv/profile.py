# SPDX-License-Identifier: Apache-2.0
"""Derive the chronological nonlinear gate ledger and reconcile actual opcodes.
The final two macro passes retain their original masks and all wire identities.
"""
import json,csv,sys
from collections import Counter
from pathlib import Path
import numpy as np
from post import K,digest
P=Path(__file__).resolve().parent
def operations(reverse=False,mode=67):
    out=[]
    def bill(name,T,guard=0):
        out.append((frame,name,T,guard))
    def norm(tag):
        bill(tag+'.norm12',42)
        bill(tag+'.inverse12.norm6',15)
        bill(tag+'.inverse12.child.norm3',6)
        bill(tag+'.inverse12.child.inv3',3)
        bill(tag+'.inverse12.child.scale_L',6)
        bill(tag+'.inverse12.child.scale_R',6)
        bill(tag+'.inverse12.scale_L',15)
        bill(tag+'.inverse12.scale_R',15)
    def adj(tag):bill(tag+'.adjoint24',99)
    def scale(tag):
        for j in ('lo','hi'):bill(tag+'.half12_'+j,42)
    def restore(tag,nt):
        for j in range(nt):bill(tag+'.multiply24.'+str(j),99)
        norm(tag)
        bill(tag+'.quotient_phase',70)
        bill(tag+'.repay.norm12',42)
        bill(tag+'.repay.norm6',15,15)
        bill(tag+'.repay.inv6',4,4)
    def scalar(tag,n,back=False):
        if not back:
            bill(tag+'.norm6',15);bill(tag+'.inv6',19);bill(tag+'.pair6',25)
        for h in range(n):bill(tag+'.mul12.'+str(h),42)
        if back:
            for h in range(n):
                bill(tag+'.selected_dual.'+str(h),42,42)
                bill(tag+'.trace_quotient6.'+str(h),20,20)
            bill(tag+'.no_mask.invphase12',27,27)
    def border():
        bill('border.scalar_corrections',34 if mode==67 else 28)
        for h in range(17):
            if mode==67:
                bill('border.shared_Qg.'+str(h),17)
                for k in range(2):bill(f'border.mixed.{h}.{k}',25)
            else:bill('border.pair70.'+str(h),70)
    def scanhead():
        for h in range(17):bill('finish.restore_B.'+str(h),42)
    def top():
        bill('finish.top0',42);bill('finish.top1',42)
    def xform(tag,m):
        for i in range(m):bill(tag+'.point.'+str(i),42)
    def triple(m):
        if m>=9:
            for k in range(3):bill('joint.pencil_Q.'+str(k),80)
            for i in range(m):
                bill('joint.common_Q.'+str(i),20)
                for k in range(3):bill(f'joint.mixed.{i}.{k}',25)
        else:
            for k in ([2,0,1] if reverse else [0,1,2]):xform('separate.'+str(k),m)
    def cross(d):
        if not d:return
        for y in range(2):
            for i in range(2*d+1 if d>=3 else d):
                bill(f'cross.pencil.{y}.{i}' if d>=3 else f'cross.residue.{y}.{i}',42 if d>=3 else 99)
            bill(f'cross.outer24.{y}',99)
    frame='edge'
    if not reverse:
        scalar('border.scalar',2);border()
    else:
        for i in reversed(range(8)):
            frame='cell'+str(i)
            bill('jet.sV',99);bill('jet.aU',99)
            adj('jet.U');adj('jet.V')
            norm('jet');scale('jet.U');scale('jet.V')
            bill('jet.repay.norm12',42);bill('jet.invphase12',27,27)
            bill('jet.top_trace.lo',42);bill('jet.top_trace.hi',42)
        frame='edge';scalar('finish.q',1);top();scanhead()
    for d in reversed(range(8)):
        m=2*d+1;frame=f'level{m+2}.down'
        if reverse:
            bill('R.restore.h0',99);bill('R.restore.h1',99)
        adj('R');norm('R');scale('R')
        if reverse:bill('R.shared_quotient_phase',70)
        xform('reduce.C',m+1)
        adj('Q')
        if not reverse:adj('h0');adj('h1')
        norm('Q');scale('Q')
        if not reverse:scale('h0');scale('h1')
        if reverse:cross(d);xform('reduce.E',m)
        else:triple(m)
    frame='centre'
    if not reverse:scalar('centre.scalar',2)
    for i in (range(8) if reverse else reversed(range(8))):
        frame='centre'+str(i)
        if not reverse:bill('centre.outer2x2',154)
        for k in range(2):bill(f'centre.sigma.{k}',42)
        if reverse:bill('centre.outer2x2',154)
    frame='centre'
    if reverse:scalar('centre.scalar',2,True)
    for d in range(8):
        m=2*d+1;frame=f'level{m+2}.up'
        if reverse:triple(m);restore('Q',3)
        else:xform('restore.E',m);cross(d);bill('Q.source_return',99)
        xform('restore.C',m+1)
        if reverse:restore('R',1)
        else:
            bill('R.source_return',99)
            adj('up.h0');adj('up.h1');norm('up');scale('up.h0');scale('up.h1')
    frame='edge'
    if reverse:
        border();scalar('border.scalar',2,True)
    else:
        scanhead();top();bill('finish.q_restore',42)
        for i in range(8):
            frame='cell'+str(i)
            bill('jet.aW',99);bill('jet.sum',99);bill('jet.sU',99)
    return out
def process(path,mode):
    k=K.read(str(path))
    report=json.loads(path.with_suffix('.resources.json').read_text())
    assert digest(path)==report['sha256']
    summary={};lines=[]
    for ret in [False,True]:
        stage='converter_return' if ret else 'converter'
        s=next(r for r in report['stages'] if r['stage']==stage)
        ops=k.op_types[s['start']:s['stop']]
        pos=np.flatnonzero((ops&48)==48)
        depth=K.condition_depth(ops)
        allguard=(ops[pos]&128!=0)|(depth[pos]>0)
        j=0;totals=Counter();guards=Counter()
        for frame,tag,count,ng in operations(ret,mode):
            ii=pos[j:j+count]
            assert len(ii)==count
            ccx=int(np.count_nonzero((ops[ii]&127)==49));ccz=int(np.count_nonzero((ops[ii]&127)==48))
            assert ccx+ccz==count
            actual=int(np.count_nonzero(allguard[j:j+count]))
            assert actual==ng,(stage,j,frame,tag,ng,actual)
            assert ng or ccz==0,(stage,j,tag,ccz)
            lines.append([stage,frame,tag,j,j+count,int(ii[0]+s['start']),int(ii[-1]+s['start']),ccx,ccz,actual,count])
            j+=count;totals[frame]+=count;guards[frame]+=actual
        assert j==len(pos)==s['static_T'],(j,len(pos))
        assert sum(guards.values())==s['conditional_T']
        summary[stage]=dict(static=j,conditional=sum(guards.values()),frames=totals,guarded=guards)
    stem='ops'+str(mode)
    with (P/(stem+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['stage','frame','operation','first_T','end_T_exclusive','first_T_opcode','last_T_opcode','CCX','CCZ','conditional_T','static_T'])
        writer.writerows(lines)
    print(summary,flush=True)
    (P/(stem+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    process(Path(sys.argv[1]),70)
    process(Path(sys.argv[2]),67)
