#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Source build + deferred carry phase synthesis and commuting-gate reduction.

The input archive contains upstream Apache-2.0 source and the organizers' runtime.
No public KMB/KMX is a build input. See NOTICE and the full upstream notices.
"""
import argparse, collections, hashlib, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
ARCHIVE=ROOT/'research/original.tgz'
ARCHIVE_SHA='5d34399e677402091cd18505637c88711dcce9a64ad66e594f1dd1e8651ef405'
PORTABLE=ROOT/'research/source_only.tar.gz'
PORTABLE_SHA='f3df4526563b99a56929027aeaa1907d2cb020765da1819e3596d4427771e9da'
BASE_SHA='b4ba2126a1ac435af2ab4e8e8394eb79bdf9dfae1ccb2aad06e5fad177e47608'
ENGINE_SHA='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
VERIFIER_SHA='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(condition,msg):
    if not condition:raise RuntimeError(msg)
def check_sources():
    if PORTABLE.exists():
        check(sha(PORTABLE)==PORTABLE_SHA,'unexpected source-only archive')
    else:
        check(sha(ARCHIVE)==ARCHIVE_SHA,'unexpected source archive')
    official=Path(os.environ.get('VQCC_OFFICIAL',PROJECT/'data/official')).resolve()
    check(sha(official/'kickmix/kickmix.so')==ENGINE_SHA,'unexpected competition runtime')
    check(sha(official/'verifiers/invsqrt/verify_submission_invsqrt.py')==VERIFIER_SHA,'verifier drift')
    check(sha(official/'verifiers/invsqrt/__init__.py')=='e9a6ecf253c343528578be5fa92eb820ccade63333aebb784552fb4ae75dbc0b','verifier package drift')
    return official
def prepare():
    official=check_sources()
    sys.path.insert(0,str(official/'kickmix'))
    import kickmix as km
    check(sha(km.__file__)==ENGINE_SHA,'runtime mismatch')
    return km

def upstream(bucket):
    """Run the pinned build in a fresh directory within ROOT. Only relocate temporary storage."""
    base=bucket/'v155'
    check(not base.exists(),'provide an empty build path')
    src=bucket/'unpack'
    src.mkdir(parents=True,exist_ok=False)
    with tarfile.open(PORTABLE if PORTABLE.exists() else ARCHIVE) as ar:
        check(not any(m.name.endswith(('.kmb','.kmx')) for m in ar.getmembers()),'compiled input in archive')
        ar.extractall(src,filter='data')
    src=src/'isr_source'
    if PORTABLE.exists():
        official=check_sources()
        for name in ('kickmix/kickmix.so','verifiers/invsqrt/verify_submission_invsqrt.py','verifiers/invsqrt/__init__.py'):
            dest=src/'repo/host_provided'/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(official/name,dest)
            check(sha(dest)==sha(official/name),'host input copy mismatch')
    scratch=(bucket/'tmp').resolve()
    scratch.mkdir(exist_ok=True)
    check(' ' not in str(scratch),'the upstream shell scripts require paths without spaces')
    stack=next(src.rglob('f9_i1_stack.sh'))
    stack.write_text(stack.read_text().replace('/tmp',str(scratch)))
    e=dict(os.environ,S5LEND='1',VERIFY='0',CORE=str(min(os.sched_getaffinity(0))),TMPDIR=str(scratch),
           TEMP=str(scratch),TMP=str(scratch),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
           NUMBA_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    for k in ('SSH_AGENT_PID','SSH_AUTH_SOCK','I39_CAPS','FCGEN','R63_CAP','AFFLEND','FC18_C1'):e.pop(k,None)
    subprocess.run([sys.executable,'-B',str(src/'build.py'),str(base)],cwd=ROOT,env=e,check=True)
    return base

def lower_debt(ops):
    """At H, y=q12,z=q13,t=q14,c=q36.  At L, q30=(y xor z)t.
    (y xor z)c xor z*t xor y*q30 is the measured carry.
    The two terms containing the intermediate q29 in the six-term solution
    cancel against the x*q30 contribution, x=q11.
    """
    hits=[i for i,o in enumerate(ops) if o=='HMR q38 b270']
    check(len(hits)==1,'ambiguous phase debt')
    h=hits[0]
    anchor=ops.index('HMR q29 b1001',h)+1
    check(ops[anchor:anchor+3]==['CX q14 q12','CX q36 q12','CX q36 q13'],'changed measurement frame')
    l=ops.index('CCX q12 q14 q30',anchor)
    check(ops[l+1]=='CX q13 q12' and ops[l-1]=='CX q13 q12','changed carry frame')
    old=[i for i,o in enumerate(ops) if o.endswith(' if b270')]
    check(len(old)==10 and all(ops[i].startswith(('Z ','CZ ')) for i in old),'unexpected old repair')
    emit={anchor:['CZ q12 q36 if b270','CZ q13 q14 if b270','CZ q13 q36 if b270'],
          l+2:['CZ q12 q30 if b270']}
    out=[]
    for i,o in enumerate(ops):
        out.extend(emit.get(i,()))
        if i not in old:out.append(o)
    return out,dict(measurement=h,first_cut=anchor,second_cut=l+2,old_terms=len(old),new_terms=4)

def simplify(ops):
    """Cancel unconditional XOR gates only across operations that commute.
    A control must keep its value. No intervening operation may read the
    target. Classical boundaries and measurements are treated as fences.
    """
    data=[]
    for o in ops:
        k,*args=o.split()
        if 'if' in args or k not in ('X','CX','CCX','CSWAP','Z','CZ','CCZ','Z_POW'):
            data.append((o,None,None))
        elif k in ('X','CX','CCX'):
            data.append((o,set(args[:-1]),{args[-1]}))
        elif k=='CSWAP':
            data.append((o,set(args),set(args[1:])))
        else:
            data.append((o,{a for a in args if a.startswith('q')},set()))
    counts=collections.Counter()
    while True:
        stack=[]
        prior=len(data)
        for o,reads,writes in data:
            if writes is not None and o.startswith(('CX ','X ')):
                for j in range(len(stack)-1,-1,-1):
                    prev,r,w=stack[j]
                    if prev==o:
                        del stack[j]
                        counts[o.split()[0]]+=2
                        break
                    if r is None or writes&r or reads&w:break
                else:
                    stack.append((o,reads,writes));continue
                if prev==o:continue
            stack.append((o,reads,writes))
        data=stack
        if len(data)==prior:break
    return [o for o,_,_ in data],dict(counts)

def emit(base,out,km):
    log=json.loads((base/'isr_build_log.json').read_text())
    check(log['all_match'] and log['members']['invsqrt.kmb']['sha256']==BASE_SHA,'unverified upstream build')
    check(sha(base/'invsqrt.kmb')==BASE_SHA,'base hash mismatch')
    out.mkdir(exist_ok=True,parents=True)
    c=km.Circuit.from_file(str(base/'invsqrt.kmb'),format='kmb')
    c.to_file(str(base/'invsqrt.kmx'),format='kmx')
    lines=(base/'invsqrt.kmx').read_text().splitlines()
    hdr=[o for o in lines if o.startswith(('APPEND_TO_REGISTER ','REGISTER '))]
    ops=[o for o in lines if o and o not in hdr]
    check(len(ops)==24608 and len(hdr)==23,'wrong source release')
    ops1,rec=lower_debt(ops)
    new,counts=simplify(ops1)
    kmx=out/'invsqrt.kmx'
    kmx.write_text('\n'.join(hdr+new)+'\n',encoding='ascii',newline='\n')
    circ=km.Circuit.from_file(str(kmx),format='kmx')
    dest=out/'invsqrt.kmb'
    circ.to_file(str(dest),format='kmb')
    check(km.Circuit.from_file(str(dest),format='kmb')==circ,'round-trip mismatch')
    check([o for o in ops if o.startswith(('CCX ','CCZ ','CSWAP ','HMR ','Z_POW '))]==
          [o for o in new if o.startswith(('CCX ','CCZ ','CSWAP ','HMR ','Z_POW '))],'unexpected charged gate edit')
    report=dict(source_archive=ARCHIVE_SHA,source_built_parent=BASE_SHA,engine=ENGINE_SHA,operations_before=len(ops),
                operations=len(new),phase_repair=rec,removed=counts,qubits=circ.num_qubits,
                kmb_sha256=sha(dest),kmx_sha256=sha(kmx),license='Apache-2.0',uploaded=False)
    (out/'build.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
    ap=argparse.ArgumentParser()
    ap.add_argument('--reuse-source-build',action='store_true',help='use this workspace’s hash-checked source build')
    ap.add_argument('--workspace',default='reproduction')
    args=ap.parse_args()
    km=prepare()
    bucket=(ROOT/args.workspace).resolve()
    check(bucket.is_relative_to(ROOT) and bucket!=ROOT,'build outside this workspace')
    if args.reuse_source_build:emit(ROOT/'build/v155',ROOT/'output',km)
    else:emit(upstream(bucket),bucket/'output',km)
