# SPDX-License-Identifier: Apache-2.0
from campaign import *
from test_follow_sub200m_cpu import check
from dfthcsos.scoreinfra import dfthc_math as dm
rows=[]
for name in ('100','106','111','111b'):
    x,e,w,o,c=input_arrays(sources[name],None,{})
    q=words(x,c)
    assert np.array_equal(q,x)
    profile=parse_profile('{"14":[12,12],"9":[16,10],"8":[14,8],"1":[20,[9,11,13,14,15]]}',None,None,None)
    z=project(x,q,np.ones_like(x),profile)
    tests=check(z,profile)
    err=abs(dm.reconstruct_u_vectors(z.astype(float)/64,e)-decode(z.astype(float),e)).max()
    assert err<1e-12
    z[9,70]^=1
    try:audit(z,profile)
    except AssertionError:pass
    else:raise AssertionError('mutant passed')
    rows.append(dict(name=name,tests=tests,decode_max=float(err),word_mutation_rejected=True))
emit('real_smoke',dict(results=rows))
