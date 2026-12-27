# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess,sys,time,json
from archive import package
def ready():
    for k in (0,1,5,7,11):
        p=Path('current38')/f'report{k}.json'
        if not p.is_file():return False
        if not (p.parent/f'angle_k_{k}.plan').is_file():return False
        if json.loads(p.read_text())['high']!=143:return False
    return True
if __name__=='__main__':
    end=time.monotonic()+2400
    while not ready():
        if time.monotonic()>end or 'Traceback' in Path('current38.log').read_text(errors='replace'):raise RuntimeError('3+8 search unavailable')
        time.sleep(8)
    subprocess.run([sys.executable,'-u','-B','emit.py','current47/factor.npz','best','current47','current38'],check=True)
    package('best')
    subprocess.run([sys.executable,'-u','-B','verify_all.py','best'],check=True)
