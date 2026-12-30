# SPDX-License-Identifier: Apache-2.0
"""Binary control data for coupled division screens. No phase is priced here."""
from common import *
def writecfg(tag='key11',label=''):
    src=BASE/f'work/{tag}'
    sys.path.insert(0,str(src))
    import idle,folded
    assert Path(idle.__file__).resolve().parent==src and Path(folded.__file__).resolve().parent==src
    TAPS=idle.TAPS;correction=folded.correction
    labels=['const','v','k','seed','init']+['orient'+str(i) for i in [16,15,14]]+['post'+str(i) for i in range(16,0,-1)]
    assert not set(TAPS)-set(labels)
    masks=np.array([sum(1<<j for j in TAPS.get(k,[]))for k in labels],np.int32)
    info=json.loads((BASE/f'receipts/{tag}_basis.json').read_text())['model']
    inp=np.array(info['fit']['mods'],I).tobytes()+correction().astype('i4').tobytes()+masks.tobytes()
    f=BASE/f'scratch/wild_{label or tag}.bin'
    if f.exists():assert f.read_bytes()==inp
    else:f.write_bytes(inp)
    print(tag,digest(inp),len(inp),flush=True)
if __name__=='__main__':writecfg(*sys.argv[1:])
