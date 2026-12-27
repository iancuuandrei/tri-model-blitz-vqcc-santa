from pathlib import Path
import time,os
logs=['rebuild/rebuild.log','admission.log','official.log','keeper.log','fixture.log','demo11.log']
old={}
for tick in range(600):
    for name in logs:
        f=Path(name)
        if f.is_file():
            r=f.read_bytes().decode('utf-8','replace').replace('\0','').splitlines()
            if r and old.get(name)!=len(r):
                print(time.strftime('%H-%M-%S'),name,len(r),' '.join(r[-2:])[:350],flush=True);old[name]=len(r)
    if Path('rebuild/best.negative.json').is_file() and Path('receipts/best/after.sha256').is_file():break
    time.sleep(10)