# SPDX-License-Identifier: Apache-2.0
"""Run the S1 emitter and record exact per-gate liveness, call ranges and nested peaks."""
import csv,gzip,sys,json,inspect,functools,os
from collections import Counter
import runner as r
from runner import A,ce,ext,W,Builder,tail,pk
import r2_early,return_pass,phase6,aligned_native,field_tensor,parent55,hoist5
def install(b,tag):
    b.node=0;b.direction='f';b.skip=False;b.outT=0
    b.fnfile=open(W/('windows_'+tag+'.csv'),'w',encoding='utf8',newline='')
    b.win=csv.DictWriter(b.fnfile,fieldnames='dir node call parent depth routine site entry peak exit firstT T'.split())
    b.win.writeheader()
    b.gfile=gzip.open(W/('gates_'+tag+'.csv.gz'),'wt',encoding='utf8',newline='',compresslevel=5)
    b.gates=csv.writer(b.gfile)
    b.gates.writerow('T dir node call gate x y z live free condition_depth free_q840_hex'.split())
    b.buckets=Counter();b.nodes=Counter();b.outer=Counter();b.callid=0
    def ont(b,kind,x,y,z):
        if b.skip:return
        b.outT+=1
        assert max(x.id,y.id,z.id)<889 and len({x,y,z})==3
        spare=sum(1<<(w.id-840) for w in b.freeq)|(((1<<(889-b.nextq))-1)<<(b.nextq-840))
        assert spare.bit_count()==889-b.num_allocated_qubits
        b.gates.writerow((b.outT,b.direction,b.node,b.windows[-1]['call'] if b.windows else 0,kind,x.id,y.id,z.id,b.num_allocated_qubits,889-b.num_allocated_qubits,len(b.stack),format(spare,'013x')))
        names=[w['routine'] for w in b.windows]
        if 'hoist' in names:c='hoist'
        elif 'wide_inv' in names:c='wide_inv'
        elif 'wide_closed' in names:c='wide_closed'
        elif 'closed' in names:c='closed'
        elif 'chart_norm' in names:c='dual_norm'
        elif 'dual_finish' in names:c='dual_retire'
        elif 'dual_forward' in names:c='dual_forward'
        elif 'stream' in names:c='stream'
        elif 'inverse' in names:c='pivot_or_second_inv'
        elif 'consume' in names:c='consume'
        elif 'endpoint' in names:c='endpoint'
        elif 'plain' in names:c='plain'
        elif 'aligned' in names:c='aligned'
        elif 'joint' in names:c='jb186' if names[names.index('joint')]=='joint' and next(w for w in b.windows if w['routine']=='joint')['site'].startswith('B') else 'joint_A'
        elif 'gauge' in names:c='gauge'
        elif 'zero' in names or 'flags' in names or 'erase_flag' in names:c='flag'
        elif 'last_div' in names:c='last_div'
        elif 'early' in names:c='early_other'
        elif kind=='cswap':c='cswap'
        else:c='/'.join(names) or kind
        b.nodes[b.direction,b.node,c]+=1
        b.buckets[b.direction,c]+=1
        b.outer[b.direction,b.node]+=1
    b.on_t=ont
    def wrap(obj,name,label):
        orig=getattr(obj,name)
        @functools.wraps(orig)
        def wrapper(*args,**kwargs):
            if b.skip:return orig(*args,**kwargs)
            site=''
            if label in ('joint','half','plain'):site=(args[0] if label!='plain' else '')+str(args[5] if label!='plain' else args[3])
            if label=='endpoint':site='entry' if any(w['routine']=='entry' for w in b.windows) else 'exit'
            frame=sys._getframe(1)
            site+=('@'+os.path.basename(frame.f_code.co_filename)+':'+str(frame.f_lineno))
            b.callid+=1
            w=dict(dir=b.direction,node=b.node,call=b.callid,parent=b.windows[-1]['call'] if b.windows else 0,depth=len(b.windows),routine=label,site=site,entry=b.num_allocated_qubits,peak=b.num_allocated_qubits,firstT=b.outT+1)
            b.windows.append(w)
            ans=orig(*args,**kwargs)
            b.windows.pop()
            w.update(exit=b.num_allocated_qubits,T=b.outT-w['firstT']+1)
            b.win.writerow(w)
            return ans
        setattr(obj,name,wrapper)
    for obj,entries in [
        (ext,dict(hoist_block='hoist',half='half',joint_half='joint',plain_query='plain',single='single',old_double='old_double',prev_flag='flags',chart_enter='entry')),
        (getattr(r,'s1_dual',None),dict(chart_norm='chart_norm',finish='dual_finish',forward='dual_forward') if hasattr(r,'s1_dual') else {}),
        (b,dict(cswap='cswap')),
        (ce.flip_payment,dict(forward='flip_fwd',reverse='flip_ret')),
        (ce,dict(_divide_two_fused16='last_div',restore_multi='last_restore')),
        (pk,dict(gf24_inverse_deferred_169='wide_inv',gf24_inverse_closed_231='wide_closed')),
        (r2_early,dict(short_pivot='early')),(A,dict(inverse_deferred='inverse',inverse_closed='closed',emit_prefix='consume',product='product',phase_affine_quotient='affine')),
        (tail,dict(zero_xor='zero',erase_zero_flag='erase_flag',gauge_prefix='gauge')),
        (aligned_native,dict(update='endpoint',altered='aligned')),
        (r.nn,dict(inverse_twelve_deferred='inv12',inverse_six_deferred='inv6')),
        (return_pass,dict(stream='stream')),(phase6,dict(phase='phase6'))]:
        for name,label in entries.items():wrap(obj,name,label)
    def stage(name):
        # The common hoist is attributed to its emitting call (3 forward, 2 return).
        b.node+=1 if b.direction=='f' else -1
    return stage
def run(tag):
    b=Builder()
    stage=install(b,tag)
    heads=[b.alloc_qubits(24) for i in range(35)]
    ext._pa_raw=(heads[33][:12],heads[33][12:])
    rec=ext.prefix(b,heads[:33],None,stage=stage);carry=rec['_wide_carry']
    b.node=16;g=tail.gauge_prefix(b,carry)
    f=b.outT
    b.skip=True
    tail.gauge_return(b,carry,g)
    E=b.alloc_qubits(1)[0];b.free(rec.pop('mE31'))
    rec['E']=E;rec['mz']=b.alloc_bits(1)
    rec['rz']={s:b.alloc_bits(1) for s in range(16,31,2)}
    b.direction='r';b.skip=False
    ext.closing(b,heads[:33],carry,rec,stage=stage)
    assert b.num_allocated_qubits==840 and not b.cb and not b.stack
    b.fnfile.close();b.gfile.close()
    d=dict(raw=[f,b.outT-f],peak=b.peak,
        nodes={str(x):{str(j):dict(sum=b.outer[x,j],**{c:t for (z,k,c),t in b.nodes.items() if z==x and k==j}) for j in range(17)} for x in ('f','r')},
        totals={x:{c:t for (z,c),t in b.buckets.items() if z==x} for x in ('f','r')})
    print(d['raw'],d['totals'],flush=True)
    assert d['raw']==([55498,60111] if tag=='parent' else [55213,59987])
    d['inverse6_entries']=dict(r.inverse20.calls)
    d['service_counts']=dict(r.stack_core.counts)
    d['phase_counts']=dict(r.stack_core.lift.counts)
    d['peak_rss_decimal_MB']=r.logic.peak_mb()
    print(d['service_counts'],d['inverse6_entries'],flush=True)
    (W/('s1_'+tag+'.json')).write_text(json.dumps(d,indent=2))
if __name__=='__main__':run(sys.argv[1])
