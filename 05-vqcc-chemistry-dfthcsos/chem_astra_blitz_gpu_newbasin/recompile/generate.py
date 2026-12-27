# SPDX-License-Identifier: Apache-2.0
"""Minimal independent raw -> submission.npz training path (native NVIDIA CUDA).

Run from a fresh source directory. No input arrays other than the two in
the checked official benchmark are used. Build one.dll first per README.
"""
import os,sys,hashlib,time,json
from pathlib import Path
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from raw import raw,np
from dual import minimum
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def run():
    start=time.monotonic()
    # Quantities in this directory are always regenerated.
    raw()
    f=np.load('reference.npz')
    den,g=minimum(f['a'],f['g0'],v=f['v'],steps=3000,report=True)
    np.save('density.npy',den)
    from runs import stage
    from regular import fitreg
    from qat import run as quant
    from expand import grow
    from rescue import local
    from cotrain import cotrain
    from finalize import build,Evaluator
    import torch,scipy,platform
    stage('b',(10,145,54),31,10500,.0015)
    fitreg('br','b',[(2500,7.e-7,.00045,.003),(4500,2.e-7,.00012,.002),(3200,5.e-8,.00005,.001)])
    fitreg('br2','br',[(2600,1.8e-6,.0001,.004),(3200,6.e-7,.00003,.001)],shift=.00187)
    seq=np.r_[np.linspace(.006,.12,20),np.linspace(.135,.30,12),np.linspace(.325,.6,12),np.linspace(.65,1,8)]
    quant('q8fine','br2',8,135,1.3e-7,frac=seq)
    grow('q8fine','grow8')
    local('grow8','r8')
    cotrain('par1-7','r8',1,7,1.e-6)
    result=build(Evaluator(),'par1-7','best')
    files=['reference.npz','density.npy','b.npz','br.npz','br2.npz','q8fine.npz','grow8.npz','r8.npz','par1-7.npz','best/submission.npz']
    info=dict(result=result,sha256={p:sha(p) for p in files},seconds=time.monotonic()-start,
              versions=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                            scipy=scipy.__version__,numpy=np.__version__,gpu=torch.cuda.get_device_name()),
              peak_gpu_bytes=torch.cuda.max_memory_allocated())
    Path('generation.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info,flush=True)
if __name__=='__main__':run()
