# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from archive import dump
from verify_all import run
import sys,json,time
name=sys.argv[1]
for i in range(600):
    if Path(name+'.negative.json').is_file():break
    time.sleep(5)
result=run(name)
assert result==json.loads(Path(name+'.negative.json').read_text())
dump(name+'.replayed.json',result)
print('Independent replay from the first instruction matched',result['mutations_rejected'])