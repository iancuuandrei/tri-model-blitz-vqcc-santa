# SPDX-License-Identifier: Apache-2.0
"""Last GPU observation after the isolated replay and all CUDA workers exit."""
import subprocess,os,sys,csv,io
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and 'torch' not in sys.modules
data=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu','--format=csv'],text=True)
print(data)
p=Path(__file__).with_name('gpu_final.csv')
p.write_text(data,encoding='utf-8',newline='\n')
head,row=list(csv.reader(io.StringIO(data),skipinitialspace=True))
assert '5050' in row[2] and row[3]=='0 MiB'
