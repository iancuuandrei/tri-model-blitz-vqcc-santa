# SPDX-License-Identifier: Apache-2.0
"""Independent certificate verifier using integer polynomial convolution."""
from pathlib import Path
import json
proof=json.loads(Path(__file__).with_name('service_certificates.json').read_text())
assert len(proof)==4
for name,z in proof.items():
    n,k,d=map(int,name.split(','))
    assert len(z)==n and all(type(u)==int and u>=0 for u in z)
    def val(i):
        f=[1]
        for j in range(n):
            v=-1 if j<i else 1
            g=[0]*(len(f)+1)
            for a,x in enumerate(f):
                g[a]+=x
                g[a+1]+=v*x
            f=g
        return sum(a*b for a,b in zip(f[1:],z,strict=True))
    hi=max(val(i) for i in range(d,n+1))
    g=val(0)
    assert hi<0 and g+(2**k-1)*hi<0
    print(name,'maximum_size',1+g//(-hi),'required_size',2**k)
