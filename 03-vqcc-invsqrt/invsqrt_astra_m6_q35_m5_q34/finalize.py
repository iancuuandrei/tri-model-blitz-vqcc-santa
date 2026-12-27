# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('build.py')
s=p.read_text()
s=s.replace("DESIGNS={'m6':'6162_81','m5':'5162_71','delta6':'6052_71'}","DESIGNS={'q35':'6162_81p','q34':'5162_71p','direct6':'6052_71'}")
s=s.replace('    assert c.peak==c.cap','''    from binary import encode
    kmb=out/'invsqrt.kmb'
    kmb.write_bytes(encode(lines))
    meta.update(kmb_sha256=sha(kmb),Q=c.cap)
    assert c.peak==c.cap''')
p.write_text(s,newline='\n')
for file in ['branches.py','certificate.py']:
    p=Path(file);s=p.read_text()
    i=s.index('# Adapted for this emitter') if file=='branches.py' else s.index('S = Path(os.environ')
    j=s.index('import qhdl_bitsim as B',i)
    s=s[:i]+"""# Local unmodified copy of the Apache-2.0 independent simulator.
sys.path.insert(0,str(ROOT/'vendor'))
os.environ['QHDL_INVSQRT_REF_CACHE']=str(ROOT/'tmp/reference.npz')
"""+s[j:]
    p.write_text(s,newline='\n')
p=Path('verify.sh');s=p.read_text().replace('c.to_file(str(b),format=\'kmb\')',"""independent=p/'kickmix-reference.kmb'
c.to_file(str(independent),format='kmb')
assert independent.read_bytes()==b.read_bytes()
independent.unlink()""")
p.write_text(s,newline='\n')
for f in ['m6','m5','delta6']:
    from binary import encode
    p=Path(f)
    assert encode((p/'invsqrt.kmx').read_text().splitlines())==(p/'invsqrt.kmb').read_bytes(),f
    print('matched',f,flush=True)
