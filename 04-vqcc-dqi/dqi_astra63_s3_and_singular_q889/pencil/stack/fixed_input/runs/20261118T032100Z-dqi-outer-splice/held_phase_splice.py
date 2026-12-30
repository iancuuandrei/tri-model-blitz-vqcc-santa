# SPDX-License-Identifier: Apache-2.0
"""Operate the final reduced source in its physically available y/c quotient gauge."""
from pathlib import Path
from functools import cache

NATIVE=Path(__file__).resolve().parent.parent/'20261118T033800Z-dqi-block-source'


def direct_cell(scope,variant):
    code=(NATIVE/'emit_fusion.py').read_text()
    raw=code[code.index('def fwalk'):code.index('\ndef fused_truth')]
    def one(old,new):
        nonlocal raw
        assert raw.count(old)==1,(old,raw.count(old))
        raw=raw.replace(old,new)
    depth={'direct-last':1,'direct-four':4,'direct-all':8,'direct-pencil':8,'timed-mask':8,'timed-mask-neg':8}[variant]
    one('i=(n0-n)//2;size=(n0-1)//2;',f'i=(n0-n)//2;size=(n0-1)//2;direct=n<={2*depth+1};')
    one('if reverse:\n        native_place(b,[q,r],d);R=O.divide_deferred', '''if direct:
        native_place(b,[q,r,*h],d)
        if reverse:R,=restore_divide(b,qw,list(zip(hw,prior['up'])),[rw])
        else:R=O.divide_deferred(b,qw,rw)
        native_place(b,[q,r,*h],d)
    elif reverse:
        native_place(b,[q,r],d);R=O.divide_deferred''')
    one('if reverse:\n        native_place(b,[c[:2],q,*h],d);Q,=restore_divide', '''if direct:
        native_place(b,[c[:2],q,*h],d)
        if reverse:Q=O.divide_deferred(b,cw,qw)
        else:Q,*lower=multi_div(b,cw,[qw,*hw])
        native_place(b,[c[:2],q,*h],d)
        if reverse:direct_cross(b,c,q,Y,i,size,True)
        if not reverse:
            for tail,head in zip(low,h):xform(b,tail,head,c,d,False);transform(b,tail,ev(n-2),True)
    elif reverse:
        native_place(b,[c[:2],q,*h],d);Q,=restore_divide''')
    one('if reverse:\n        for tail,p in zip(low,h):transform(b,tail,ev(n-2));with_normalized_head', '''if direct:
        if reverse:
            for tail,head in zip(low,h):transform(b,tail,ev(n-2));xform(b,tail,head,c,d,True)
        else:direct_cross(b,c,q,Y,i,size,False)
        native_place(b,[c[:2],q,*h],d)
        if reverse:CE.restore_multi(O,b,cw,[(qw,Q),*zip(hw,prior['lower'])],[],[])
        else:O.restore_with_shared_norm(b,cw,qw,Q)
        native_place(b,[c[:2],q,*h],d)
    elif reverse:
        for tail,p in zip(low,h):transform(b,tail,ev(n-2));with_normalized_head''')
    one('if reverse:\n        native_place(b,[q,r,*h],d);CE.restore_multi', '''if direct:
        native_place(b,[q,r,*h],d)
        if reverse:O.restore_with_shared_norm(b,qw,rw,R)
        else:up=restore_divide(b,qw,[(rw,R)],hw)
        native_place(b,[q,r,*h],d)
        if reverse:
            for row in Y:transform(b,row,cb,True)
    elif reverse:
        native_place(b,[q,r,*h],d);CE.restore_multi''')
    one("return {} if reverse else dict(child=child,pdebt=pdebt,up=up)",
        "return {} if reverse else dict(child=child,up=up,**({'lower':lower} if direct else {'pdebt':pdebt}))")
    if variant.startswith('timed-mask'):
        from held_mask_timing import install
        install(scope)
        one("if reverse:R,=restore_divide(b,qw,list(zip(hw,prior['up'])),[rw])", "if reverse:\n            R,=restore_divide(b,qw,list(zip(hw,prior['up'])),[rw])\n            O.A.repay_product_input(b,rw,prior['post_r'])")
        one('if reverse:Q=O.divide_deferred(b,cw,qw)', "if reverse:Q=source_reentry(b,cw,qw,prior['post_q'])")
        one('else:O.restore_with_shared_norm(b,cw,qw,Q)','else:post_q=source_return(b,cw,qw,Q)')
        one('else:up=restore_divide(b,qw,[(rw,R)],hw)','else:post_r,up=source_to_payloads(b,qw,rw,R,hw)')
        one("dict(child=child,up=up,**", "dict(child=child,up=up,post_q=post_q,post_r=post_r,**")
        if variant=='timed-mask-neg':
            one("O.A.repay_product_input(b,rw,prior['post_r'])", "if i==0:O.A.free_product_mask(b,prior['post_r'])\n            else:O.A.repay_product_input(b,rw,prior['post_r'])")
    exec(compile(raw,'<held occupied last y/c cell>','exec'),scope)

    def center(b,B,Y,frames,reverse,prior):
        f=scope;ds=[row[0]for row in Y]
        def sigma(j,q,p,s,phase=False):
            if len(frames)-j<=depth:
                (b.cz if phase else b.cx)(p[1],s)
            else:f['qi_component'](b,q,p,s,phase)
        def tau(j,q,p,t):
            if len(frames)-j<=depth:
                for k in range(2):f['xor_product'](b,q[k],t,p[k])
            else:b.cx(t,p[0])
        if reverse:
            sig=[b.alloc_qubits(12)for _ in ds]
            for j,(r,q,hs,d)in enumerate(frames):
                for p,s in zip(hs,sig):sigma(j,q,p,s)
            for j,(r,q,hs,d)in enumerate(frames):
                for p,s,t in zip(hs,sig,ds):
                    f['xor_product'](b,r[1],s,t);sigma(j,q,p,s);tau(j,q,p,t)
            for s in sig:b.free(s)
            f['scalar_div'](b,B[0],ds,True,prior)
            return None
        debt=f['scalar_div'](b,B[0],ds)
        sig=[b.alloc_qubits(12)for _ in ds]
        for j in reversed(range(len(frames))):
            r,q,hs,d=frames[j]
            for p,s,t in zip(hs,sig,ds):
                tau(j,q,p,t);sigma(j,q,p,s);f['xor_product'](b,r[1],s,t)
        masks=[b.alloc_bits(12)for _ in ds]
        for s,m in zip(sig,masks):b.hmr(s,m);b.free(s)
        for j,(r,q,hs,d)in enumerate(frames):
            for p,m in zip(hs,masks):sigma(j,q,p,m,True)
        for m in masks:b.free(m)
        return debt
    scope['centre_fused']=center
    @cache
    def incidence(matrix):
        out=[]
        for j in range(24):
            side=j//12;bit=1<<(j%12)
            for k in range(2):
                v=scope['M'].mul(matrix[k][side],bit)
                for z in range(12):
                    if v>>z&1:out.append((12*k+z,j))
        return tuple(out)

    def cross(b,c,q,Y,i,size,reverse):
        if i+1==size:return
        f=scope;m=f['places'][i];cc=f['chart'](len(c),m.d)
        if not reverse:
            for row in Y:f['transform'](b,row[:2],f['tail_scalar'](i,size))
        # 63P. Keep C inside the complete two-row contraction. Its
        # chart is restored once, after both measured products are paid.
        paired=(variant=='direct-pencil' or variant.startswith('timed-mask')) and size-i-1>=3
        if paired:
            from held_pencil import apply_row,left_transition
            cmat=left_transition(f,c,i,size)
            f['transform'](b,c,cmat)
        for y in Y:
            temp=b.alloc_qubits(24);parts=[temp[:12],temp[12:]]
            def other(j,thing,is_phase):
                delta=f['places'][j].d;jmap=f['change63'](cc,f['chart'](len(c),delta))
                f['transform'](b,c,jmap);view=y[2*(j-i):2*(j-i)+2]
                f['native_place'](b,[c[:2],view],delta)
                matrix=f['interpolator'](i,size,j)
                if is_phase:
                    adj=b.alloc_bits(24);b.bit_store(adj,False)
                    for u,v in incidence(matrix):b.cx(thing[u],adj[v])
                    f['phase_product'](b,f['flat'](c[:2]),f['flat'](view),adj,f['O'].A.tensor24(2048))
                    for u,v in incidence(matrix):b.cx(thing[u],adj[v])
                    b.free(adj)
                else:
                    f['transform'](b,parts,matrix,True)
                    f['O'].A.product(b,f['flat'](c[:2]),f['flat'](view),temp,2048)
                    f['transform'](b,parts,matrix)
                f['native_place'](b,[c[:2],view],delta);f['transform'](b,c,jmap,True)
            if paired:
                apply_row(f,b,c,y,i,size,parts)
            else:
                for j in range(i+1,size):other(j,None,False)
            dest=y[:2];f['native_place'](b,[q,parts,dest],m.d)
            f['O'].A.product(b,f['flat'](q),temp,f['flat'](dest),2048)
            f['native_place'](b,[q,parts,dest],m.d)
            mask=b.alloc_bits(24);b.hmr(temp,mask);b.free(temp)
            if paired:
                apply_row(f,b,c,y,i,size,measurement=mask)
            else:
                for j in range(i+1,size):other(j,mask,True)
            b.free(mask)
        if paired:f['transform'](b,c,cmat,True)
        if reverse:
            for row in Y:f['transform'](b,row[:2],f['tail_scalar'](i,size),True)
    scope['direct_cross']=cross


def change(scope,variant):
    if variant in ('direct-last','direct-four','direct-all','direct-pencil','timed-mask','timed-mask-neg'):
        direct_cell(scope,variant)
        return
    raise ValueError(variant)
