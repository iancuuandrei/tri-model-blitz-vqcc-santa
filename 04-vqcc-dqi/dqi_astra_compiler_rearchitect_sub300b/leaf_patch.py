# SPDX-License-Identifier: Apache-2.0
"""Create a source-only patch, leaving the frozen extraction unchanged."""
from pathlib import Path
import difflib,ast
from collections import Counter
def changed():
    name='polarized_gf16_kernels.py';s=(Path('source')/name).read_text()
    def sub(a,b,n=1):
        nonlocal s
        assert s.count(a)==n,(a,s.count(a))
        s=s.replace(a,b)
    sub("f['centre_fused'](b, B, Y, frames, reverse, prior['leaf'] if reverse else None)","centre_outer154(b, B, Y, frames, reverse, prior['leaf'] if reverse else None, A)")
    for r in ['True','False']:
        t="f['xform'](b, e, q, c, d, "+r+")";sub(t,'if n != 3: '+t,2)
    sub('def centre_outer154(b, B, Y, frames, reverse, prior):',"""def centre_outer154(b, B, Y, frames, reverse, prior, leaf_c):
        from leaf_schedule import leaf_div
        assert len(frames)==8 and len(B)==1 and pts[0]==1
        leaf_q, leaf_d = frames[-1][1], frames[-1][3]
        assert tuple(map(tuple,f['chart'](2,leaf_d)))==((1,0),(0,1))
        assert tuple(map(tuple,f['ev'](1)))==((1,),)""")
    i=s.index('        depth = 8',s.index('    def centre_outer154('))
    j=s.index("    f['centre_fused'] = centre_outer154",i)
    s=s[:i]+"""        assert len(ds)==2 and all(len(hs)==2 for _,_,hs,_ in frames)
        # Borrow the second halves as an invertible, triangular suffix basis.
        # Each frame gets its original chart back before any exterior use.
        def step(j):
            if j<7:
                for u in range(2):
                    b.cx(frames[j+1][2][u][1],frames[j][2][u][1])
        def tau(j):
            r,q,hs,_ = frames[j]
            outer2x2_gf12_154(b,q[0],q[1],ds[0],ds[1],hs[0][0],hs[1][0],hs[0][1],hs[1][1])
            counts['outer2x2_centre'] += 1
        def add_products(j):
            r,q,hs,_ = frames[j]
            for u in range(2):
                f['xor_product'](b,r[1],hs[u][1],ds[u])
        if reverse:
            for j in reversed(range(8)):step(j)
            for j in range(8):
                add_products(j)
                step(j)
                tau(j)
            return leaf_div(b,f,leaf_c,B[0],leaf_q,leaf_d,ds,True,prior)
        debt=leaf_div(b,f,leaf_c,B[0],leaf_q,leaf_d,ds,False,None)
        for j in reversed(range(8)):
            tau(j)
            step(j)
            add_products(j)
        for j in range(8):step(j)
        return debt

"""+s[j:]
    yield name,s
    name='phase6.py';s=(Path('source')/name).read_text()
    sub('def pay(b,p,targets,w):','def pay(b,p,targets,w,inverse_mask=None):')
    sub('    if not w:return','''    if not w:return
    if inverse_mask is not None:
        for j in columns(w,1)[0]:b.cz(inverse_mask[j],p)''')
    sub('def phase(b,source,targets,base,negative=False):','def phase(b,source,targets,base,negative=False,inverse_mask=None):')
    sub("pay(b,temp[0],targets,d['raw_to_target'][i//3])","pay(b,temp[0],targets,d['raw_to_target'][i//3],inverse_mask)")
    sub('pay(b,q,targets,w)','pay(b,q,targets,w,inverse_mask)')
    sub('pay(b,temp[0],targets,w)','pay(b,temp[0],targets,w,inverse_mask)')
    yield name,s
    yield 'leaf_schedule.py',Path('leaf_schedule.py').read_text()
    name='stack/code/component.py';s=(Path('source')/name).read_text()
    sub('assert phase6.compact_calls==14','assert phase6.compact_calls==15')
    sub('assert phase6.calls==14','assert phase6.calls==15')
    yield name,s
def run():
    out=''
    for n,z in changed():
        compile(z,n,'exec')
        a=Path('source')/n;old=a.read_text() if a.exists()else ''
        out+='diff --git a/'+n+' b/'+n+'\n'
        if not old:out+='new file mode 100644\n'
        out+=''.join(difflib.unified_diff(old.splitlines(True),z.splitlines(True),'a/'+n if old else '/dev/null','b/'+n))
    Path('leaf.diff').write_text(out,newline='\n')
    Path('combined.diff').write_bytes(out.encode()+Path('early_flag.diff').read_bytes())
    print(len(out),'patch bytes')
if __name__=='__main__':run()
