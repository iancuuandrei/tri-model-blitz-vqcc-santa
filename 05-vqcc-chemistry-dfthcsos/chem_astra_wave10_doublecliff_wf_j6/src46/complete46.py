# SPDX-License-Identifier: Apache-2.0
"""Single-command reproduction from raw chemistry. Checks are post-build only."""
from rebuild import run,base,sha,Path,sys,json
def refit():
    run('deflate.py','h3a')
    run('cpu_long.py','h3a','46')
def build():
    run('compress46.py')
def check():
    files=['h3a-c46.npz','h3a-v46-measured.npz','strict46.zip']+[p.as_posix() for p in sorted(Path('strict46').iterdir())]
    expect=json.loads(Path('expected46.json').read_text())
    actual={p:sha(p) for p in files}
    initial=json.loads(Path('rebuild.json').read_text())
    assert initial['matched']==27 and not initial['differences']
    bad=[k for k in sorted(set(actual)|set(expect)) if actual.get(k)!=expect.get(k)]
    report=dict(hashes=actual,matched=len(actual)-len(bad),differences=bad,initial_members=initial['matched'])
    Path('rebuild46.json').write_text(json.dumps(report,indent=2))
    print('Compared',len(actual),'additional outputs. Differences',bad,flush=True)
    if bad:raise ValueError(bad)
if __name__=='__main__':
    for op in sys.argv[1:] or ['initial','refit','compile','check']:
        if op=='initial':run('rebuild.py')
        elif op=='refit':refit()
        elif op=='compile':build()
        elif op=='check':check()
        else:raise ValueError(op)
