from pathlib import Path
import time,ast,json
import release_dual
base=Path('.')
s=Path('release_dual.py').read_text()
files=s.split("files='''")[1].split("'''")[0].split()
print('remaining evidence', [n for n in files if not Path(n).is_file()],flush=True)
last=None
for _ in range(260):
    a=Path('hybrid_rebuild/memory-compiler.json');b=Path('hybrid.receipt.json')
    c=Path('hybrid_rebuild/rebuild.log');d=Path('hybrid-official.log')
    done=a.is_file() and a.stat().st_size>10
    score=json.loads(b.read_text()).get('score') if b.is_file()and b.stat().st_size>30 else None
    if done and score:release_dual.bind();break
    if done and json.loads(a.read_text())['exit']:raise RuntimeError('Inspect clean build failure')
    p=c.read_text(errors='replace').splitlines();q=d.read_text(errors='replace').splitlines()
    state=(len(p),len(q))
    if state!=last:
        print(time.strftime('%H-%M-%S'),state,p[-1][:125] if p else '',q[-1][:110] if q else '',flush=True)
        last=state
    time.sleep(20)
else:raise RuntimeError('Timed out waiting for clean build and verifier')
