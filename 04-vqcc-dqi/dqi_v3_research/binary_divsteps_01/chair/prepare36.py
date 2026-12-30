# SPDX-License-Identifier: Apache-2.0
"""Create one independent copy for the nonserializing controller test.
Original path and SHA-256 are both checked; existing directories are never replaced."""
from archive36 import *
import shutil,re
def put(f,s):f.write_bytes(s.encode('utf-8'))
def patch(path,changes):
    s=path.read_text(encoding='utf-8-sig')
    for a,b in changes:
        assert s.count(a)==1,(path,a,s.count(a))
        s=s.replace(a,b)
    put(path,"# R36 DQI research. Modified #76 source, see NOTICE.\n"+s)
def prepare(name):
    assert re.fullmatch('check[0-9]{2}',name)
    dst=ROOT/'tmp'/name
    assert not dst.exists()
    zip0=OLD/'source.zip'
    assert sha(zip0)=='bd68529feedb8bac9805ccf1291addd5bb4111ac7cad10e72ec4189ec2ebb969'
    with zipfile.ZipFile(zip0) as z:
        names=z.namelist()
        print('VERIFIED source',len(names),names[:3])
        if 'stack/code/component.py' not in names:raise ValueError(names[:8])
        assert all(not Path(k).is_absolute() and '..' not in Path(k).parts and Path(k).suffix.lower() not in ('.kmx','.kmb') for k in names)
        dst.mkdir()
        z.extractall(dst)
    for k in ['leaf36.py','router36.py']:shutil.copyfile(ROOT/'chair'/k,dst/k)
    patch(dst/'stack/code/npclose.py',[('    phase_inverse_six(builder, c, child_mask)','    import router36\n    router36.pay_local(builder,c)\n    phase_inverse_six(builder, c, child_mask)')])
    for fn,var in [('return_pass.py','old'),('s1_dual.py','c')]:
        patch(dst/fn,[("    b.push_condition(active[0])\n    "+var+"=init_norm", "    "+var+"=init_norm"),
             ("    phase_inverse_six(b,"+var+",cm)","    import router36\n    router36.pay_local(b,"+var+")\n    phase_inverse_six(b,"+var+",cm)"),
             ("    b.pop_condition();b.free(active);b.free(cm)" if var=='old' else "    b.pop_condition()\n    b.free(active)\n    b.free(cm)","    b.free(active);b.free(cm)")])
    comp=dst/'stack/code/component.py'
    s=comp.read_text()
    assert s.count('c = b.finish_circuit()')==1
    s=s[:s.index('c = b.finish_circuit()')]
    assert 'to_file(' not in s
    s+="""router.finish(a.out/'ordered36.json')
print('VERIFIED ledger end, no serialization',b.num_allocated_qubits,flush=True)
"""
    put(comp,s)
    patch(comp,[('inverse20.install()\nfrom charge_trace import Audit','inverse20.install()\nimport router36\nrouter=router36.install()\nfrom charge_trace import Audit')])
    patch(dst/'run76.sh',[('high=380M; max=400M','high=332M; max=370M'),('RAYON_NUM_THREADS=2','RAYON_NUM_THREADS=1')])
    with (dst/'NOTICE').open('ab') as handle:handle.write(b'\nR36. DQI GF64 delayed quadratic leaf. See binary_divsteps_01/NOTICE. Changed files marked R36. No circuit serialization.\n')
    assert all(not (dst/k).exists() for k in ('stack/full.kmb','stack/conf_build','stack/ordered36.json'))
    print('VERIFIED staged',name,sha(comp))
if __name__=='__main__':prepare(sys.argv[1])
