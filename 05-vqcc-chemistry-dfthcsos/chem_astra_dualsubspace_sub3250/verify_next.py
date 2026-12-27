from pathlib import Path
import json,time,subprocess
from archive import package
t=time.monotonic()
while not(Path('receipts/best/after.sha256').is_file() and Path('hybrid.negative.json').is_file()):
    if time.monotonic()-t>3600:raise RuntimeError('Previous run incomplete')
    time.sleep(10)
assert json.loads(Path('hybrid.negative.json').read_text())['mutations_rejected']==240
with open('hybrid-official.log','wb')as log:
    subprocess.run(['wsl.exe','-d','Ubuntu','--','bash','verify.sh','hybrid'],stdout=log,stderr=subprocess.STDOUT,check=True)
package('hybrid',True)
