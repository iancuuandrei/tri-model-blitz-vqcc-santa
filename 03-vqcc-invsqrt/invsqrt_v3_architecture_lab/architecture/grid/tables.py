"""Distribute and execute the chosen 23-input truth tables.
Each predicate occupies 2^20 bytes, ordered j=15..0, low bit first.
Read-only data is a classical description, not a physical ROM primitive.
"""
from anchor import Direct,run_anchor,ROOT,read,save,np,hashlib
from extend import complete,legal,address
def generate(path):
    proof=read(ROOT/'extension3.json')
    q,g,h=legal()
    payload=bytearray()
    for row in proof['tables']:
        j=row['j']
        a,data=complete(j,q,g,h,22-row['degree_at_most'])
        assert data['table_sha256']==row['table_sha256']
        payload.extend(np.packbits(a,bitorder='little').tobytes())
    assert len(payload)==1<<24
    if path.exists():assert path.read_bytes()==payload
    else:
        with path.open('xb') as f:f.write(payload)

class Predicates(Direct):
    def __init__(self,path=ROOT/'controllers.bin'):
        super().__init__()
        buf=path.read_bytes()
        self.sha=hashlib.sha256(buf).hexdigest()
        self.data=np.frombuffer(buf,np.uint8).reshape((16,1<<20))[::-1]
        for row in read(ROOT/'extension3.json')['tables']:
            assert hashlib.sha256(self.data[row['j']]).hexdigest()==row['table_sha256']
    def apply(self,sim,d,order):
        q=(d-257)>>1
        for j in order:
            w=sim.get_word(self.work)
            idx=address(q,w,j)
            f=(self.data[j,idx>>3]>>(idx&7))&1
            sim.q[self.work[j]]^=f.astype(bool)

if __name__=='__main__':
    path=ROOT/'controllers.bin'
    if not path.exists():generate(path)
    preds=Predicates(path)
    print('tables',preds.sha,flush=True)
    data=run_anchor(direct=True,controller=preds)
    data.update(controllers_sha256=preds.sha,bytes=path.stat().st_size)
    save('tables.json',data)
    print(data['inputs'],data['worst_x'],data['min_slack'],flush=True)
