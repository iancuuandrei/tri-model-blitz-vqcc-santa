# SPDX-License-Identifier: Apache-2.0
"""Regenerate the measured tapes; default check leaves no circuit. --emit writes into a new directory."""
from circuit70 import *
from affine70 import rewrite
import argparse,gc
def regenerate(entry,folder):
    s=Spec(**entry['spec']);f=entry['lp']
    c,data=make(s,f,entry['Q'],entry.get('tuned',False))
    text=K.kmx_text(c,list(range(22)))
    if 'affine_proof' in entry:
        proof=entry['affine_proof']
        assert hashlib.sha256(text.encode()).hexdigest()==proof['pre_sha256']
        hits={int(i):p for i,p in proof['hits'].items()}
        text='\n'.join(rewrite(text.splitlines(),hits,c.cap))+'\n'
        data['products']-=len(hits)
    assert data['products']==entry['products']
    buf=encode(text);txt=text.encode('ascii')
    assert hashlib.sha256(buf).hexdigest()==entry['kmb_sha256']
    assert hashlib.sha256(txt).hexdigest()==entry['kmx_sha256']
    if folder:
        folder.mkdir(exist_ok=False)
        (folder/'invsqrt.kmx').write_bytes(txt)
        (folder/'invsqrt.kmb').write_bytes(buf)
        (folder/'build.json').write_text(json.dumps(entry,indent=2)+'\n')
    return len(buf)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--emit',action='store_true')
    arg.add_argument('names',nargs='*')
    args=arg.parse_args()
    entries=json.loads((BASE/'recipes.json').read_text())
    for name in args.names or entries:
        entry=entries[name]
        dest=BASE/('rebuild_'+name) if args.emit else None
        size=regenerate(entry,dest)
        print(name,size,entry['kmb_sha256'],'MATCH',check(),flush=True)
        gc.collect()
