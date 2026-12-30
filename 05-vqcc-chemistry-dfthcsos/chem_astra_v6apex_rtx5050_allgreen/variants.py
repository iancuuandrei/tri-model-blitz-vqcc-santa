# SPDX-License-Identifier: Apache-2.0
"""Retain every distinct admissible refit and bind it to a checked grid."""
from readback import HERE, np, digest, PINS
from physics import savejson
from certify import verify_release
from orientation import SEED,controls
import sys,os,shutil,json,hashlib,subprocess
from resources import csv_file
V=HERE/'variants'
def read(p):return json.loads(p.read_text())
def key(p):
    with np.load(p,allow_pickle=False) as z:
        return hashlib.sha256(z['tree_edges'].tobytes()+z['angle_words'].tobytes()).hexdigest()
def valid(rec):
    a=rec['official']
    return rec['passes_chemistry'] and a['lambda_eff']<=46.935 and max(a['error_1'],a['error_2'])<=.019985

def promote():
    V.mkdir(exist_ok=True)
    links={}
    named=sorted(HERE.glob('submission_*.npz'))
    for p in named:
        links[key(p)]=p
        assert valid(read(p.with_suffix('.official.json')))
    bysha={digest(p):p for p in named+list(V.glob('submission_*.npz'))}
    log=[]
    for receipt in sorted((HERE/'runs').glob('*/*/candidates/*/dfthc_math.json')):
        rec=read(receipt);p=receipt.with_name('candidate.npz');sha=digest(p)
        assert rec['archive_sha256']==sha and rec['input_sha256']==PINS and not rec['process']['torch_imported']
        a=rec['official'];dest=bysha.get(sha)
        if valid(rec) and dest is None:
            assert rec['canonical']
            src=links.get(key(p))
            stage=receipt.parents[2]
            if src:
                meta=read(src.with_suffix('.constraints.json'))
            elif stage.name.startswith('endgame'):
                n=rec['words'][0]
                meta=dict(order=list(range(n)),edge_order=list(range(75)),
                          plans=[],gauge_seed=SEED,gauge=controls(n),bank_size=16,frame='post_sign')
            else:
                mp=receipt.with_name('used.json')
                if not mp.exists():mp=stage/'plans.json'
                if not mp.exists():
                    info=read(stage/'report.json')
                    mp=stage.parent/info['source']/'plans.json'
                from parallel_fit import rederive
                meta=rederive(p,read(mp))
            dest=V/('submission_'+'_'.join(map(str,rec['shape']))+'_f%02d_'%len(meta['plans'])+sha[:12]+'.npz')
            assert not dest.exists()
            shutil.copyfile(p,dest)
            assert digest(dest)==sha
            savejson(dest.with_suffix('.constraints.json'),dict(meta,sha256=sha))
            savejson(dest.with_suffix('.json'),dict(rec,source=str(p.relative_to(HERE)),archive=dest.name))
            bysha[sha]=dest
        log.append(dict(source=p.relative_to(HERE).as_posix(),sha256=sha,
                        e1_mHa=1000*a['error_1'],e2_mHa=1000*a['error_2'],lambda_eff=a['lambda_eff'],
                        passes_chemistry=rec['passes_chemistry'],strict=rec['gate'],eligible=valid(rec),
                        published=dest.relative_to(HERE).as_posix() if dest else '',pid=rec['process']['pid']))
    csv_file(HERE/'candidate_ledger.csv',log)
    print('candidates',len(log),'eligible',sum(z['eligible'] for z in log),'distinct',len(bysha),flush=True)

def audit(only_new=False):
    files=sorted(HERE.glob('submission_*.npz'))+sorted(V.glob('submission_*.npz'))
    assert files and 'torch' not in sys.modules
    proc=subprocess.Popen([sys.executable,'-B','-u','readback.py','--stream'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    report=[]
    try:
        for p in files:
            prev=p.with_suffix('.official.json').exists()
            if only_new and prev:continue
            print(json.dumps(str(p)),file=proc.stdin,flush=True)
            rec=json.loads(proc.stdout.readline())
            assert rec['input_sha256']==PINS and rec['process']['peak_host_bytes']<=500000000
            assert rec['max_U_difference']==0.0
            rec,z=verify_release(p,repeat=prev,rec=rec)
            report.append(dict(rec,archive=p.relative_to(HERE).as_posix()))
    finally:
        proc.stdin.close()
        assert proc.wait()==0 and 'torch' not in sys.modules
    if not only_new:
        assert len(set(r['archive_sha256'] for r in report))==len(files)
        savejson(HERE/'final_readbacks.json',report)
        print('EXACT READBACK PASS',len(report),'all distinct',flush=True)

if __name__=='__main__':
    if 'check' not in sys.argv:promote()
    audit('new' in sys.argv)
