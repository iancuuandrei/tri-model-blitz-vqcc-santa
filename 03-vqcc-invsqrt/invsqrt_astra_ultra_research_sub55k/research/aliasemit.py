# SPDX-License-Identifier: Apache-2.0
"""Interleaved shift record and two times for the same conditional parity."""
from muxemit import *
ENTER='''    # The first permutation and its inverse expose different linear
    # combinations of the same low quotient digits. On the high branch
    # they agree on the correction to phase 11.
    late_charge=None
    alias=c.alloc()[0]
    c.cx(a,alias)
    def first():
        c.x(b)
        for i in range(0,24,4):
            u,v,x,y=word[i:i+4]
            c.cx(u,x);c.cx(v,y)
            c.ccx(b,x,u)
            if i in (4,20):c.cx(v,alias)
            c.cx(a,b);c.ccx(b,y,v);c.cx(a,b)
            if i in (4,20):c.xor(alias,v,y)
            if i in (4,16,20):c.cx(u,alias)
            c.cswap(a,u,v)
            if i in (4,16,20):c.cx(u,alias)
        c.x(b)
    def unfirst():
        # For k=8 both functions vanish. For k=9 the two marked
        # operations recover the incoming parity on all 12 words.
        assert late_charge is not None
        for i in range(20,-1,-4):
            u,v,x,y=word[i:i+4]
            if i==4:c.cz(h,u,late_charge)
            c.cswap(a,u,v)
            if i==4:c.cz(h,u,late_charge)
            if i==0:c.cz(h,v,late_charge)
            c.cx(a,b);c.ccx(b,y,v);c.cx(a,b)
            if i==0:c.cz(h,v,late_charge)
            c.ccx(b,x,u)
            c.cx(u,x);c.cx(v,y)
'''
SPLIT='''                if r==3 and g==2:
                    # Form the high product first, drop its auxiliary
                    # parity and use that slot for the shared product.
                    # The CZ for h * alias is delayed until unfirst.
                    t=c.alloc()[0]
                    apply(t,[(h,[a0,c0,alias])])
                    mark0=c.hmr(alias);c.free_([alias])
                    c.z(a,mark0)
                    for i in (4,16,20):
                        c.cz(a,word[i],mark0);c.cz(a,word[i+1],mark0)
                    for i in (4,20):
                        c.cz(a,word[i+3],mark0);c.cz(b,word[i+3],mark0)
                    c.cx(b0,c0);share=c.and_compute(l,c0);c.cx(b0,c0)
                    c.xor(t,c0,share)
                    phase(t,11)
                    late_charge=c.hmr(t);c.free_([t])
                    c.z(c0,late_charge);c.z(share,late_charge)
                    c.cz(h,c0,late_charge);c.cz(h,a0,late_charge)
                else:
                    c.cx(b0,c0)
                    share=c.and_compute(l,c0)
                    c.cx(b0,c0)
                    mux(4*g+r,[(None,[c0,share]),(h,[a0,c0])])
'''
def make(tag='key13',parent='key12'):
    spec=read('aliasjoin')['options'][0]
    assert spec['enter']==[True,[1,4,5],[1,5]] and spec['leave']==[False,[1],[0]]
    assert spec['labels']==[4,7,10]
    st=read('stump65_alias21');pre=read('wpre21_hit')
    a=read(parent+'_basis')
    z=project(tag,parent)
    p,q=post(z,st)
    f=z/'scale.py';s=f.read_text()
    s=gap(s,'# Coordinate masks','# Astra #69',f"""# Coordinate masks calibrated with the natural x=4 dividend.
PRE_FI = {tuple(pre['fi'])!r}
PRE_NINE = {tuple(pre['h0'])!r}
PRE_EIGHT = {tuple(pre['h1'])!r}

""")
    s=gap(s,'def special_x4(', 'def saturate(', '')
    s=s.replace('    special_x4(c, D, v, g, i)\n','').replace('        special_x4(c, D, v, g, i_r)\n','')
    assert 'special_x4' not in s
    f.write_text(s,newline='\n')
    f=z/'exception.py'
    s=f.read_text()
    s=gap(s,'# x=1,2,3 recoded','def offset(', '# x=1,2,3 use the normalized constants. The other rows have no external eighth.\n')
    s=s.replace('np.where(x == 4, 1, 0)','0')
    s=gap(s,'@lru_cache(None)\ndef target_x4()','@lru_cache(None)\ndef targets_D()', '')
    s=gap(s,'    m4 = x == 4','    z, _ = M.div2(q_in, D_in)','')
    s=s.replace(' & x=4 patch','')
    f.write_text(s,newline='\n')
    change(z/'edges.py',[('offset,targets_D,patch_x4','offset,targets_D'),('((x<=7)&(x!=4))','(x<=7)'),('patch_x4=patch_x4(),','phase11_rows=x[(k==9)&(((w^(y<<k))>>11)&1!=0)].tolist(),')])
    f=z/'router.py'
    s=f.read_text()
    s=s.replace('    return (w&~1)|a','''    # In the final scale class, the inverse permutation exposes
    # (Y4 XOR Y7) XOR (Y1 XOR Y3). This is a label, not an angle.
    extra=((y>>4)^(y>>7)^(y>>1)^(y>>3))&(k==9)
    return ((w&~1)|a)^(extra<<11)''')
    s=gap(s,'    def first(hi):','    def switch():',ENTER)
    s=gap(s,'    start=len(c.ops);first(False)','    mark(\'initial\')', '    first()\n')
    s=s.replace('        def run_lane():\n','        def run_lane():\n            nonlocal late_charge\n')
    s=gap(s,'                c.cx(b0,c0)\n                share=c.and_compute(l,c0)','                c.cx(h,l)\n                mux(4*(g+1)+r',SPLIT)
    s=s.replace('    c.ops.extend(undo)\n','    unfirst()\n')
    assert s.count('unfirst()')==2
    f.write_text(s,newline='\n')
    a.update(parent=parent,alias11=spec,pre=pre,POST_Q1=p,POST_Q2_STUMP=q)
    write(tag+'_basis',a)
if __name__=='__main__':make(*sys.argv[1:])
