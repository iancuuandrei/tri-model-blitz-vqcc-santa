"""Compress the cubic compensation into a Boolean decision tree.
One common interval of admissible values is sought for each leaf.
"""
from model import *
def tree(M,floor=20000000,stride=2):
    # Bits 0-2 are the upper variable bits of d. Bits 3-8 address |z|.
    A=M.reshape(512,89)[:,::stride]
    @lru_cache(None)
    def visit(mask,code):
        if not mask:
            z=A[code]
        else:
            bit=mask&-mask
            z=np.minimum(visit(mask^bit,code)[2],visit(mask^bit,code|bit)[2])
        if z.max()>=floor:
            return 1,{'value':int(z.argmax())*stride},z
        choices=[]
        for j in range(9):
            b=1<<j
            if mask&b:
                n,l,_=visit(mask^b,code)
                m,h,_=visit(mask^b,code|b)
                choices.append((n+m,{'bit':j,'low':l,'high':h}))
        if not choices:raise ValueError((mask,code))
        size,t=min(choices,key=lambda a:a[0])
        return size,t,z
    n,t,_=visit(511,0)
    visit.cache_clear()
    return dict(leaves=n,tree=t,margin_threshold=floor,stride=stride)
def expand(t):
    x=np.arange(512)
    def walk(v):
        if 'value' in v:return v['value']
        return np.where((x>>v['bit'])&1,walk(v['high']),walk(v['low']))
    return walk(t['tree']).reshape(64,8)

def shift(z,d,table):
    amp=np.minimum(np.abs(z)>>5,63)
    v=table[amp,(d>>5)&7]
    return (3*z*z+2048-np.sign(z)*v*1024)>>12
if __name__=='__main__':
    A=np.load(ROOT/'margins.npy')
    for threshold in (1,10000000,20000000,20681802):
        for stride in [1,2]:
            t=tree(A,threshold,stride)
            tbl=expand(t)
            assert np.take_along_axis(A,tbl[:,:,None],axis=2).min()>=threshold
            print(threshold,stride,t['leaves'],int(tbl.max()),len(np.unique(tbl)))
            if threshold==20000000 and stride==2:
                (ROOT/'tree.json').write_text(json.dumps(t,indent=2)+'\n')
