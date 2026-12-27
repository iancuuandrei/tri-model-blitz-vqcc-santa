from pathlib import Path
import time,os
logs=['hybrid_rebuild/rebuild.log','replay.log','hybrid-official.log','hybridprobe.log']
old={}
for tick in range(500):
    for name in logs:
        f=Path(name)
        if f.is_file():
            r=f.read_bytes().decode('utf-8','replace').replace('\0','').splitlines()
            if r and old.get(name)!=len(r):
                print(time.strftime('%H-%M-%S'),name,len(r),' '.join(r[-2:])[-280:],flush=True);old[name]=len(r)
    if Path('hybrid_rebuild/memory-compiler.json').is_file() and Path('receipts/hybrid/after.sha256').is_file() and Path('hybrid.replayed.json').is_file():break
    time.sleep(15)