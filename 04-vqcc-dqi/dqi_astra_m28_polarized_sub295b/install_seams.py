from pathlib import Path
from prepare import replace,write
import shutil
root=Path(__file__).parent
d=root/'focus'
shutil.copyfile(root/'seams.py',d/'seams.py')
def change(name,*pairs):
 p=d/(name+'.py');s=p.read_text()
 for x,y in pairs:s=replace(s,x,y)
 write(p,s)
change('polarized_gf16_kernels',
 ('    viewB(0, True); make_T(0); shareB(0); inplace0(True)','    viewB(0, True); make_T(0); shareB(0); inplace0(True)\n    import seams\n    seams.prefix_operand(self,b,T,p1w,counts)'),
 ("    def fwalk_fused(b, A, B, Y, n0, reverse, prior, frames=()):","    import seams\n    seams.take_border(f)\n    def fwalk_fused(b, A, B, Y, n0, reverse, prior, frames=()):"),
 ("        if reverse:\n            R, = f['restore_divide']","        if reverse and i==0:\n            R=seams.outer_reentry(f,b,qw,hw,rw,prior['post_r'],counts)\n        elif reverse:\n            R, = f['restore_divide']"),
 ("""        f['native_place'](b, [q, r, *h], d)
        if reverse:
            f['O'].restore_with_shared_norm(b, qw, rw, R)
        else:
            post_r, up = f['source_to_payloads'](b, qw, rw, R, hw)
        f['native_place'](b, [q, r, *h], d)""","""        if not reverse and i==0:
            post_r,up=seams.outer_update(f,b,h,q,r,hw,qw,rw,R,d,size,counts)
        else:
            f['native_place'](b, [q, r, *h], d)
            if reverse:
                f['O'].restore_with_shared_norm(b, qw, rw, R)
            else:
                post_r, up = f['source_to_payloads'](b, qw, rw, R, hw)
            f['native_place'](b, [q, r, *h], d)"""),
 ('    install_extractor_hooks(ce)','    install_extractor_hooks(ce)\n    import seams\n    seams.install_pa(v,inst)'))
change('changes',("    # Keep the first flag",'''    line="            lin(b, head, fwd); xor_product(b, mh, n, e); lin(b, head, inv)"
    assert s.count(line)==2
    s=s.replace(line,"            if k>=3 or not self.at_zero:\\\\n    "+line)
    # Keep the first flag'''))
change('converter',
 ('def reverse_pair(b,O,s,a,U,V,rec,counts):','def reverse_pair(b,O,s,a,U,V,rec,counts,outer=False):'),
 ('''    A.repay_product_input(b,U,rec[1])
    A.repay_product_input(b,V,rec[0])''','''    if outer:
        for y,mask in zip((V,U),rec,strict=True):
            phase_product(b,a,y,mask,tensor)
            b.free(mask)
    else:
        A.repay_product_input(b,U,rec[1])
        A.repay_product_input(b,V,rec[0])'''))
p=d/'converter.py';s=p.read_text();i=s.index('    """The forward circuit uses')
write(p,s[:i]+'''    def final(b,A,Be,U,W,H,reverse,recs=None):
        size=(len(U)-1)//2
        if not reverse:recs={0:f.pop('_cell0_debt')}
        for i in (reversed(range(size)) if reverse else range(1,size)):
            m=f['places'][i]
            J=f['chart'](len(A),m.d)
            f['transform'](b,A,J)
            f['transform'](b,Be,J)
            a,be=A[:2],Be[:2]
            u=U[2*i:2*i+2]
            w=W[2*i:2*i+2]
            theta=f['hroot'](i)
            if not reverse:f['top_trace'](b,a,w,H,i,size)
            f['add_pair'](b,a,be,theta)
            f['add_pair'](b,w,u,theta)
            f['native_place'](b,[a,be,u,w],m.d)
            flat=f['flat']
            if reverse:
                reverse_pair(b,f['O'],flat(be),flat(a),flat(u),flat(w),recs[i],counts,outer=i==0)
            else:
                recs[i]=f['jet_prefix'](b,flat(be),flat(a),flat(u),flat(w))
            f['native_place'](b,[a,be,u,w],m.d)
            f['add_pair'](b,w,u,theta)
            f['add_pair'](b,a,be,theta)
            if reverse:f['top_trace'](b,a,w,H,i,size)
            f['transform'](b,Be,J,True)
            f['transform'](b,A,J,True)
        return {} if reverse else recs
    f['final_cells']=final
''')
p=d/'stack_core.py';s=p.read_text();i=s.index('    # Defer converter-specific');j=s.index('    print("fusion installed',i)
write(p,s[:i]+'''    import converter
    converter.install(f,v,ce,counts)
'''+s[j:])
change('stack_core',("    assert counts['pair70_border']==2","    assert counts['pair70_border']==2\n    assert counts['zero_terminal_hoist']==2 and counts['first_cell_down']==counts['first_cell_up']==1"))
change('apply_jet',("==list(range(-1,8))","==[-1,*range(1,8)]"),("'converter':312","'converter':273"))
change('pack',('site_audit source_cache','seams site_audit source_cache'))
print('Fused compiler source written')

