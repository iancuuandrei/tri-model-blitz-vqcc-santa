# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
def patch(p,*items):
    path=Path(p)
    s=path.read_text()
    for a,b in items:
        assert a in s,(p,a)
        s=s.replace(a,b)
    path.write_text(s)
patch('working_set.py',('mib=min(mib,440)','mib=min(mib,355)\n    else: mib=min(mib,1190)'))
patch('apex.py',('os.environ[key] = "2"', 'os.environ[key] = "1"'),('if val>4096','if val>3500'),('import numpy as np','from working_set import limit_rss\nlimit_rss(1190)\nimport numpy as np'))
patch('serial.py',('v[0]>4096','v[0]>3500'))
patch('experiment.py',('set_num_threads(2)','set_num_threads(1)'))
patch('train.py',('set_num_threads(2)','set_num_threads(1)'),('C=(9,127,53)','C=(9,127,48),K=(9,127,45),J=(11,127,36)'))
patch('readback.py',('os.environ["CUDA_VISIBLE_DEVICES"] = ""','assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"'),("not os.environ.get('CUDA_VISIBLE_DEVICES')","os.environ.get('CUDA_VISIBLE_DEVICES')=='-1'"),('37<=c<=62','36<=c<=62'),('process=dict(pid=',"process=dict(CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],pid="))
patch('certify.py',("CUDA_VISIBLE_DEVICES=''","CUDA_VISIBLE_DEVICES='-1'"))
patch('endgame.py',('C="base_9_127_53"','C="base_9_127_48",K="base_9_127_45",J="base_11_127_36"'))
for p in ['tables.py','physics.py']:
    path=Path(p)
    s=path.read_text()
    i=s.index('        self.process = subprocess.Popen(')
    j=s.index('        assert not rec["process"]',i)
    s=s[:i]+'''    def __enter__(self):
        return self
    def __exit__(self,typ,value,tb):
        pass
    def verify(self,path,local):
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
        data=subprocess.check_output([sys.executable,"-B",str(HERE/"readback.py"),str(path.resolve())],env=env)
        rec=json.loads(data)
        assert rec["process"]["CUDA_VISIBLE_DEVICES"]=="-1"
        self.log("cpu_reader",pid=rec["process"]["pid"],parent=os.getpid(),script=digest(HERE/"readback.py"))
'''+s[j:]
    path.write_text(s)

