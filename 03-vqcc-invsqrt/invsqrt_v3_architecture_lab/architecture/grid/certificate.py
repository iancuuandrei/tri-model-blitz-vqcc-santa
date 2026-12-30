"""Certify a degree-20 obstruction using ONLY legal inputs.
A 20-dimensional affine cube occurs before digit 15. All earlier bits,
including the two copies of the input sign, are affine on this cube.
"""
from peel import *
def prove():
    hsh=hashlib.sha256();one=0;covered=0
    for start in range(128,192,4):
        q=np.repeat(np.arange(start,start+4,dtype=np.int64),1<<14)
        g=np.tile(np.arange(-8192,8192,dtype=np.int64),4)
        d=2*q+1
        x=16*d*d+g
        k,actual,_,disp=normalized(x)
        assert np.all((x>=1)&(x<=N)) and not k.any()
        assert np.array_equal(q,actual) and np.array_equal(disp,g)
        w=(g&32767)|((1^((g>>14)&1))<<16)
        assert np.array_equal((g>>13)&1,(g>>14)&1)
        bit=toggle(w,d,15)
        assert np.array_equal(bit,(midpoint(g,d)>>15)&1)
        hsh.update(np.packbits(bit,bitorder='little'))
        one+=int(bit.sum());covered+=len(x)
    assert covered==1<<20 and one%2==1
    ext=read(ROOT/'extension3.json')
    assert all(v['top_witness_excluded_mask'] is not None for v in ext['tables'])
    degrees=[v['degree_at_most'] for v in ext['tables']]
    assert degrees==[20]+[19]*15
    lower=read(ROOT/'degree.json')['direct_legal']['two_way']+2*(20-1)
    return dict(cube_size=covered,ones=one,parity=one&1,degree_minimum_digit15=20,
         degree_extension=degrees,degree_based_products_of_extension=2*sum(v-1 for v in degrees),
         separate_predicates_legal_lower_bound=lower,bit_sha256=hsh.hexdigest())
if __name__=='__main__':
    data=prove()
    save('certificate.json',data)
    print(data)
