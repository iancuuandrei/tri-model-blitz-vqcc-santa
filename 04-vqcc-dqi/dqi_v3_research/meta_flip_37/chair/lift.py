# SPDX-License-Identifier: Apache-2.0
"""A universal search bank accepted only after physical transport and basis verification."""
from transport import *
def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
def get(t,r):
    a=sorted((root/'seeds').glob(f'{t}_seed*.txt'))
    return [[tuple(map(int,l.split())) for l in f.read_text().splitlines()[1:] if l.strip()]for f in a if ref.check(f,t)[0]==r]
def main():
    report=json.loads((root/'results/transport_check.json').read_text())
    assert report['maps_sha256']==sha(root/'results/transport.json')
    assert report['validated_physical_archived_68']==report['recovered_from_placement_76']==180
    pairs,plain=get('wr12',62),get('mul12',42)
    assert len(pairs)==49 and len(plain)==12
    a=[json.loads((root/'results/universal_terms.json').read_text())]
    for i,l in enumerate(pairs):
        q=base_terms(l,plain[i%len(plain)])
        q[62:124]=base_terms(pairs[(11*i+5)%len(pairs)],plain[0])[62:124]
        a.append(q)
    dest=root/'results'/'universal_bank.dat'
    truth=[canonical(1<<i,1<<j)for i in range(24)for j in range(24)]
    for q in a:assert len(q)==166 and table(q)==truth
    keys={tuple(sorted(map(tuple,s))):s for s in a}
    with dest.open('x')as f:
        f.write(str(len(keys))+'\n')
        for s in keys.values():
            for t in s:f.write('%d %d %d\n'%tuple(t))
    print('VERIFIED',len(keys),'lifted seeds x 576, SHA-256',sha(dest))
    (root/'results/lift_manifest.json').write_text(json.dumps({'sha256':sha(dest),'seeds':len(keys),'truth':digest(truth)},indent=2)+'\n')
def candidates():
    a,r=chart_lists()
    for path in (root/'results').glob('lift_R*.txt'):
        t=[tuple(map(int,l.split())) for l in path.read_text().splitlines()]
        assert 0<len(t)<166 and path.stem=='lift_R'+str(len(t))
        assert table(t)==[canonical(1<<i,1<<j)for i in range(24)for j in range(24)]
        m=compare(a,'68',t)
        n=compare(r,'76',t)
        assert len(m)==len(n)==180
        print('VERIFIED',path.name,'all 360 maps','PROJECTED primitive difference',sum(2*(166-q['physical_terms'])for q in n))
if __name__=='__main__':
    if '--candidates' in sys.argv:candidates()
    else:main()
