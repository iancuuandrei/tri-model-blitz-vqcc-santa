# SPDX-License-Identifier: Apache-2.0
"""Wait for a zero device reading and record it immediately before the CPU-only compiler."""
import os,sys,subprocess,time
from working_set import limit_rss
limit_rss(120)
assert not os.environ['CUDA_VISIBLE_DEVICES']
t0=time.monotonic()
while True:
 data=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=timestamp,name,memory.used,memory.free','--format=csv,noheader,nounits']).decode().strip()
 with open('idle144.csv','a') as f:f.write(data+'\n')
 if data.split(',')[-2].strip()=='0':break
 if time.monotonic()-t0>7200:raise TimeoutError(data)
 time.sleep(4)
print('idle',data,flush=True)
import cpu144
cpu144.main()
