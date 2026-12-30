"""Derive the generator for a shifted angular basis from key13's source release.
The resulting source archive is standalone. It needs no reference circuits or optimizer.
"""
import sys,json,hashlib,zipfile,os,subprocess,re
from pathlib import Path
here=Path(__file__).resolve().parent
src=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\scratch\release_key13.zip')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='757db99a3b6bff98b5d43bf28662ae0b4673a68a2f0bca2746123e297fb98480'
def patch(buf,old,new):
    assert buf.count(old)==1,old
    return buf.replace(old,new)
def build(mask=8589934562,folder='offset36',route=False,rare=False):
    work=here/folder
    assert work.parent==here
    work.mkdir(exist_ok=True)
    opt=next(v for v in json.loads((here/'offsets.json').read_bytes())if v['mask']==mask)
    with zipfile.ZipFile(src) as z:
        members={p:z.read(p) for p in z.namelist()}
    for line in members['MANIFEST.sha256'].decode().splitlines():
        h,f=line.split('  ',1)
        assert hashlib.sha256(members[f]).hexdigest()==h
    if rare:
        paths={'vendor/norm_root.py':'4ff317f0a12c7e22cb168c9d425e5e2492476a0b9d202b11779d49723bbcb1f9',
               'vendor/invsqrt_fc_arith.py':'62b7f178eac51aaff9b31a373aea36fdd3ad029ebc6693092497d9a7f69d788a',
               'core.py':'856827e2ee209e2a1768b1dd36d27657d0d25ba817c3aad81844805623c2f4ad',
               'scale.py':'0df7d09ef664d17095194221fa7117f39eaa7a5caacfb7e3c8860e445597fc6b'}
        for path,h in paths.items():
            buf=(here.parent/'max_norm/candidate'/path).read_bytes()
            assert hashlib.sha256(buf).hexdigest()==h
            spdx=b'# SPDX-License-Identifier: Apache-2.0'
            previous=b'# Modified for the December 2026 VQCC inverse square root research release.'
            note=spdx+b'\n# Modified for scale flag transport on 29 December 2026.'
            if previous in members[path] and previous not in buf:note+=b'\n'+previous
            members[path]=patch(buf.replace(b'\r\n',b'\n'),spdx,note)
    assert not mask&1
    s=members['angles.py'].decode()
    w=opt['witness'];assert len(w)==34 and w[-1][2]
    s=re.sub(r'^WITNESS=.*$', 'WITNESS='+repr(tuple(x[0]for x in w)),s,flags=re.M)
    s=re.sub(r'^BOUNDARY=.*$', 'BOUNDARY='+repr([(i,t) for i,(_,t,weight)in enumerate(w) if not weight]),s,flags=re.M)
    s=patch(s,'    weights=solve(','''    # Complementing control j and negating its angle subtracts that
    # angle unconditionally. The inverted T and a Clifford S supply 1/8.
    # Solve on the actual signed feature matrix, including this offset.
    mask='''+str(mask)+'''
    inverted=np.array([(mask >> j)&1 for j in range(33)],np.int64)
    A=A-inverted
    constant=((1<<33)-mask)<<28
    e=e+constant
    weights=solve(''')
    s=patch(s,'bias=0,mode=4,mask=[False]*33','bias=constant-sum(v for j,v in enumerate(d) if inverted[j]),mode=4,mask=inverted.astype(bool).tolist()')
    members['angles.py']=s.encode()
    s=members['vendor/norm_root.py'].decode()
    s=patch(s,'            c.zp(q, 1 << 61)','''            # -T on the complementary predicate plus S on a clean one
            # realizes the same variable phase and a constant eighth turn.
            c.x(q)
            c.zp(q, -(1 << 61))
            c.x(q)''')
    members['vendor/norm_root.py']=s.encode()
    s=members['bm.py'].decode()
    s=patch(s,'    a=reg[2]','''    # Complementary basis offset paired with the direct T in NORM.
    # This position is zero, returned to zero, and used only on the way in.
    s_offset=c.alloc()[0]
    c.x(s_offset)
    c.zp(s_offset,1<<62)
    c.x(s_offset)
    c.free_([s_offset])
    assert not coeff['mask'][0]
    a=reg[2]''')
    members['bm.py']=s.encode()
    s=members['edges.py'].decode()
    s=patch(s,"    for i,d in enumerate(cfg['delta']):","    theta+=np.uint64(cfg['bias']%(1<<64))\n    for i,d in enumerate(cfg['delta']):")
    members['edges.py']=s.encode()
    for path in ('angles.py','bm.py','vendor/norm_root.py','edges.py'):
        members[path]=patch(members[path],b'# SPDX-License-Identifier: Apache-2.0',b'# SPDX-License-Identifier: Apache-2.0\n# Modified for signed phase selectors on 29 December 2026.')
    members['NOTICE']=b'InvSqrt signed selector experiment, 29 December 2026.\nModified key13 angular basis, direct T orientation, constant S and boundary checks.\nThe full upstream notices follow.\n\n'+members['NOTICE']
    if route:
        router=(here.parent/'neon_phase/cand_r0j8/router.py').read_bytes()
        assert hashlib.sha256(router).hexdigest()=='024fb91662007a0140081789480114aa180901b3a389be54244f664cbcdaFe6d'.lower()
        members['router.py']=patch(router.replace(b'\r\n',b'\n'),b'# SPDX-License-Identifier: Apache-2.0',
             b'# SPDX-License-Identifier: Apache-2.0\n# Modified for the December 2026 VQCC inverse square root research release.\n# Modified on 29 December 2026 for phase 8 and phase 11 routing.')
        members['NOTICE']=b'Additional change to key13 on 29 December 2026. The phase routing experiment uses a shared parity on the smallest inputs.\n'+members['NOTICE']
    if rare:
        members['NOTICE']=b'Additional changes to normalization, carry injection, workspace allocation and scale folding on 29 December 2026.\n'+members['NOTICE']
    for path,b in members.items():
        dest=work/path
        if path in ('expected.sha256','MANIFEST.sha256'):continue
        assert work in dest.resolve().parents or work.resolve() in dest.resolve().parents
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(b)
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
    (work/'tmp').mkdir(exist_ok=True)
    for task in ('angles.py','build.py','ledger.py output','edges.py','verify_logic.py'):
        log=work/(task.split('.')[0]+'.log')
        with log.open('wb')as f:
            p=subprocess.run([sys.executable,'-B',*task.split()],cwd=work,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:
            print(log.read_text(encoding='utf-8',errors='replace')[-1250:])
            raise RuntimeError(task)
        print('ok',task,flush=True)
    names=['output/'+item for item in ('invsqrt.kmb','invsqrt.kmx','parent.kmx','stages.json')]
    digest=lambda file:hashlib.sha256((work/file).read_bytes()).hexdigest()
    members['expected.sha256']=''.join(digest(x)+'  '+x+'\n'for x in names).encode()
    members['README.md']=patch(members['README.md'],b'27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737',digest(names[0]).encode())
    readme=members['README.md'].decode().split('- The final static circuit')[0].rstrip()
    readme+='\n\n## Signed phase basis experiment, 29 December 2026\n\nThis build derives a new 33-angle basis by exact elimination on 34 inputs. Selected rotations run with complementary controls and negated angles. A complemented direct T and one constant S supply an offset of 1/8 turn. The division arithmetic comes from key13. The kmb digest identifies this experimental build. See the separate test receipts for coverage.\n'
    if route:
        readme+='\nThe router uses a simpler selector at bit 8 together with a different switch parity at bit 11. Measurement corrections on the return path use equivalent expressions on the reachable words.\n'
    if rare:
        readme+='\nThe normalizer retains the recoded scale flag for inputs 4 to 15. CENTRE writes its top carry directly. DIV1 reserves one wire only on entry. FOLD_K consumes the flag without a fresh product.\n'
    data=json.loads((work/'output/stages.json').read_bytes())
    cfg=json.loads((work/'angles.log').read_bytes())
    readme+=f"\nThe complete generator uses 36 qubits, {data['expected_toffolis']} expected products, 33 arbitrary rotations and one direct T. The expected score is {data['expected_score']:.9f}. Check the predicted {cfg['margin']:,} tick margin with the domain proof.\n"
    members['README.md']=readme.encode()
    members['MANIFEST.sha256']=''.join(hashlib.sha256(members[p]).hexdigest()+'  '+p+'\n'for p in sorted(members) if p!='MANIFEST.sha256').encode()
    for name in ('expected.sha256','README.md','MANIFEST.sha256'):(work/name).write_bytes(members[name])
    subprocess.run([sys.executable,'-B','rebuild.py'],cwd=work,check=True)
    with zipfile.ZipFile(here/(folder+'_source.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as z:
        for path,v in sorted(members.items()):
            info=zipfile.ZipInfo(path,(2026,12,29,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,v)
    print('KMB',digest(names[0]),json.loads((work/names[-1]).read_bytes())['expected_score'])
if __name__=='__main__':
    if '--fusion' in sys.argv:build(folder='fusion36',route=True,rare=True)
    elif '--joint' in sys.argv:build(folder='joint36',route=True)
    else:build()

