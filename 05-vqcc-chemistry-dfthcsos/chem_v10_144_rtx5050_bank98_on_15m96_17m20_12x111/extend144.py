# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('fast144.py')
s=p.read_text()
a=s.index(' aa,cc,ad,dd,dr=cpu(')
b=s.index('def step(',a)
s=s[:a]+''' gram=cpu(t.stack([aa,cc,ad,dd,dr]).contiguous())
 lin=cpu(lin.contiguous())
 if info is None:rho=None;alpha=0.
 take=np.zeros(n,'u1')
 assert n<=260 and gram.flags.c_contiguous and extra.flags.c_contiguous and (rho is None or rho.flags.c_contiguous)
 total=native()(n,gram.ctypes.data,lin.ctypes.data,extra.ctypes.data,None if rho is None else rho.ctypes.data,alpha,take.ctypes.data)
 mask=take.astype(bool)
 ans[loc[mask]]=turns[mask]
 return ans,int(take.sum()),total
@functools.lru_cache(None)
def native():
 f=ct.CDLL(str(pj.HERE/'greedy144.dll')).greedy144
 f.restype=ct.c_double;f.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_double,ct.c_void_p]
 return f
'''+s[b:]
p.write_text(s)
p=Path('engine144.py')
s=p.read_text().replace('limit_rss(1010)','limit_rss(1010)')
p.write_text(s)
p=Path('fit144.py')
s=p.read_text().replace("    if not dest.exists():m.run(HERE/src['path'],ident+tag,n)","    if not dest.exists():m.run(HERE/src['path'],ident+tag,n)\n    eng.stats(ident+tag)")
p.write_text(s)

