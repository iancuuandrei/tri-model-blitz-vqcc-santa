# SPDX-License-Identifier: Apache-2.0
"""Capture system-wide device counters only. No process enumeration or external PID access."""
import subprocess,time
from pathlib import Path
from working_set import limit_rss
limit_rss(100)
assert Path.cwd()==Path(__file__).parent.resolve()
last=0
for i in range(600):
 line=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=timestamp,name,memory.used,memory.free','--format=csv,noheader,nounits']).decode().strip()
 with open('exit_samples144.csv','a') as f:f.write(line+'\n')
 used=int(line.split(',')[-2])
 last=last+1 if used==0 else 0
 if last>=2:
    with open('release144.csv','a') as f:f.write('final device receipt,'+line+'\n')
    print(line,flush=True)
    break
 time.sleep(3)
else:raise TimeoutError(line)
