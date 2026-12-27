# SPDX-License-Identifier: Apache-2.0
"""Generate a unified source-only diff in this folder, never modify the pinned tree.
Assumes the #47 source distribution and its original Apache-2.0 attributions.
"""
from field import BASE,OUT
import ast,zipfile,hashlib,difflib,textwrap
def replace_once(t,old,new):
    assert t.count(old)==1,old
    return t.replace(old,new,1)
def splice(t,l,r,v):
    a=t.index(l);b=t.index(r,a+len(l))
    return t[:a]+v+t[b:]
def build():
    sha=hashlib.sha256((BASE/'source.zip').read_bytes()).hexdigest()
    assert sha=='7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a'
    with zipfile.ZipFile(BASE/'source.zip') as z:
        old={i:z.read(i).decode().replace('\r\n','\n')for i in (
            'stack/code/confluent_ext.py','stack/code/npclose.py','stack/code/multi_qphase.py',
            'hoist5.py','converter.py','fused_cell.py','polarized_gf16_kernels.py','sites.py','cache11.py','SOURCES.sha256')}
        win={x for x in old if b'\r\n' in z.read(x)}
        launcher=z.read('rebuild.ps1').decode().splitlines()
        native=z.read(next(x for x in z.namelist()if x.endswith('source_fusion_native.py'))).decode()
    new=dict(old)
    new['r2_early.py']=(OUT/'r2_early.py').read_text(encoding='utf-8')
    fn='stack/code/confluent_ext.py'
    x=old[fn]
    x=replace_once(x,'            if a == 3 and HOIST_NODES:',"""            if a<=2 and CARRY_ERASE:
                from r2_early import short_pivot
                carry=short_pivot(self,words,carry,a,rec)
                stage(f'confluent_prefix_node_{a:02d}')
                continue
            if a == 3 and HOIST_NODES:""")
    x=replace_once(x,'                else:E=f\n',"                else:rec['mE31']=self.hmr_flag(f)\n")
    x=replace_once(x,"        mE31 = ext.hmr_flag(extraction.pop('E'))","        mE31 = extraction.pop('mE31')\n        assert extraction.pop('E') is None")
    x=replace_once(x,'            nv(b, W2, a); self.lin(b, W2, self.R_ksqrt)',"""            if a<=2 and CARRY_ERASE:
                from r2_early import short_pivot
                assert debts==(None,None)
                carry=short_pivot(self,words,carry,a,rec,True)
                stage(f'confluent_return_node_{a:02d}')
                continue
            nv(b, W2, a); self.lin(b, W2, self.R_ksqrt)""")
    # Keep the driver's exact code anchors intact for the native prefix string rewrites.
    new[fn]=x
    fn='hoist5.py'
    x=old[fn]
    x=replace_once(x,'    M=wk[12:];V=[p1,carry[:12],carry[12:],wk[:12]]',"""    inf=wk[12:];V=[p1,carry[:12],carry[12:],wk[:12]]
    make_m(None,inf)
    M=b1
    self.sqrt12(M);scale(M,sk1);rootadd(b0,M,1);self.xp(b,s2,b0,M)
    def toggle(t):add(inf,M,t)""")
    x=x.replace('make_m(t,M);make_t(t,M,T)','toggle(t);make_t(t,M,T)')
    x=replace_once(x,'make_t(t,M,T,True);make_m(t,M,True)','make_t(t,M,T,True);toggle(t)')
    x=replace_once(x,'make_m(3,M);inplace_t','toggle(3);inplace_t')
    x=replace_once(x,'inplace_t(3,M,True);make_m(3,M,True)','inplace_t(3,M,True);toggle(3)')
    x=replace_once(x,'make_m(0,M);inplace_t','inplace_t')
    x=replace_once(x,'    inf,T=V[1],V[2];make_m(None,inf)','    T=V[2]')
    x=replace_once(x,'    make_m(None,inf,True);make_m(0,M,True)',"""    self.xp(b,s2,b0,M);rootadd(b0,M,1);scale(M,F.invert(sk1));self.sq12(M)
    make_m(None,inf,True)""")
    new[fn]=x
    fn='stack/code/npclose.py'
    x=replace_once(old[fn],'def _body(A, builder, source, value, record):','def _body(A, builder, source, value, record, earlier=None):')
    x=replace_once(x,'    # 5. quarters',"""    if earlier is not None:
        # External mask im is in polynomial coordinates. Map the two GF64
        # product outputs to those coordinates without changing their controls.
        from field_tensor import apply_linear
        u,old,im=earlier
        builder.cx(norm[6:],norm[:6])
        for shift,h in ((0,norm[:6]),(6,norm[6:])):
            products=[(l,r,apply_linear(i12['from_tower'],w<<shift)) for l,r,w in kernel(6)]
            phase_product(builder,h,child,im,products)
        builder.cx(norm[6:],norm[:6]);builder.free(im)
    # 5. quarters""")
    x=replace_once(x,'    erase_norm(builder, source[:12], source[12:], norm, delta)',"""    if earlier is not None:
        for h,m in zip((u[:12],u[12:]),old):
            phase_product(builder,h,norm,m,kernel(12));builder.free(m)
    erase_norm(builder, source[:12], source[12:], norm, delta)""")
    new[fn]=x
    fn='converter.py'
    new[fn]=splice(old[fn],'    """For U=s*u','    A.repay_product_input(b,U',"""    from r2_early import sequential
    A=O.A
    sequential(b,O,s,a,U,V)
""")
    fn='fused_cell.py'
    new[fn]=splice(old[fn],'    """Identical to converter.reverse_pair','    # Pay forward fused0 masks',"""    from r2_early import sequential
    tensor=O.A.tensor24(2048)
    sequential(b,O,s,a,U,V)
""")
    fn='stack/code/multi_qphase.py'
    new[fn]=old[fn].split('def emit(')[0]+'def emit('+(OUT/'r2_route.py').read_text(encoding='utf-8').split('def emit(')[1]
    new['sites.py']=replace_once(replace_once(replace_once(old['sites.py'],
        '==185*19','==193*19'),"['transformed_place']==42","['transformed_place']==44"),"'6':121","'6':127")
    new['cache11.py']=replace_once(old['cache11.py'],"    if not selected:raise ValueError('no eligible repeated products')",
        """    if not selected:
        p.dump(report/'certified.json',[])
        log['cached']={}
        p.dump(low,log)
        print('No verified repeated products. Keeping the unchanged lowered candidate.')
        return""")
    # Keep the original rebuild script tied to its own release. A separate launcher
    # stops after local accounting. Neither this generator nor the tests run it.
    assert "lowering.json" in launcher[46]
    head=launcher[:47]
    head[0]+='\n# Derived from #47 rebuild.ps1. Candidate emission only, no verification or submission.'
    head=[line.replace("='0,1',","='0,1'") for line in head if '[switch]$Verify' not in line]
    new['emit49.ps1']='\n'.join(head)+"""
$resources=[IO.Path]::ChangeExtension($member,'.resources.json')
$info=Get-Content -LiteralPath $resources -Raw | ConvertFrom-Json
$raw=Get-Content -LiteralPath 'stack/full.resources.json' -Raw | ConvertFrom-Json
$actual=(Get-FileHash -LiteralPath $member -Algorithm SHA256).Hash.ToLowerInvariant()
if ($info.sha256 -ne $actual -or $info.Q -ne 889 -or $raw.static_T -ne 326647) {
  throw "Candidate accounting mismatch Q=$($info.Q) raw=$($raw.static_T) digest=$actual"
}
Write-Host "Candidate only. Output $member static T $($info.static_T) SHA-256 $actual"
"""
    for name,x in new.items():
        if name.endswith('.py'):compile(x,name,'exec')
    # Preserve CRLF on files distributed with CRLF. Keep input integrity checks
    # active and recalculate only the changed rows plus the new files.
    for name in win:
        old[name]=old[name].replace('\n','\r\n')
        new[name]=new[name].replace('\n','\r\n')
    records={n:d for d,n in (ln.split('  ',1)for ln in old['SOURCES.sha256'].splitlines())}
    for name,x in new.items():
        if name=='SOURCES.sha256':continue
        if name in old:
            assert hashlib.sha256(old[name].encode()).hexdigest()==records[name]
        else:
            assert name not in records
        records[name]=hashlib.sha256(x.encode()).hexdigest()
    new['SOURCES.sha256']=''.join(d+'  '+name+'\n' for name,d in sorted(records.items()))
    # Re-run the exact active #47 fusion-source and chart16 string substitutions.
    def only(text,name,env):
        tree=ast.parse(text)
        tree.body=[a for a in tree.body if isinstance(a,ast.FunctionDef)and a.name==name]
        exec(compile(tree,name,'exec'),env)
        return env[name]
    import types,sys
    hook=only(new['polarized_gf16_kernels.py'],'patch_prefix_source',{})
    original=sys.modules.get('polarized_gf16_kernels')
    try:
        sys.modules['polarized_gf16_kernels']=types.SimpleNamespace(patch_prefix_source=hook)
        ce=new['stack/code/confluent_ext.py'].replace('\r\n','\n')
        prefix=ce[ce.index('    def prefix(self, builder, words'):ce.index('    def closing(self, builder, words')]
        live=textwrap.dedent(only(native,'patch',{})(prefix,False))
        assert 'short_pivot' in live and '_divide_two_fused16' in live and "rec['mE31']" in live
        compile(live,'<complete original fused raw syndrome>','exec')
    finally:
        if original is None:del sys.modules['polarized_gf16_kernels']
        else:sys.modules['polarized_gf16_kernels']=original
    lines=[]
    for name in sorted(new):
        if new[name]==old.get(name):continue
        pre='a/'+name if name in old else '/dev/null'
        lines.extend(difflib.unified_diff(old.get(name,'').splitlines(True),new[name].splitlines(True),pre,'b/'+name))
    return new,''.join(lines)
if __name__=='__main__':
    new,diff=build()
    (OUT/'candidate49.diff').write_text(diff,encoding='utf-8',newline='\n')
    print(len(diff),hashlib.sha256(diff.encode()).hexdigest())

