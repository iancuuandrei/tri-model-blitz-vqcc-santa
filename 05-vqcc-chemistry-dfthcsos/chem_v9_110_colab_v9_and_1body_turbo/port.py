# SPDX-License-Identifier: Apache-2.0
"""Recreate portable #105 adaptations from the authorized source tree."""
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parent/'chem_v9_105_gpu_lm_shape_strike'
dst=here/'colab_v9_turbo'
for name in ['lm_engine','kernels','chemistry','seeds']:
    path=src/(name+'.py')
    s=path.read_text()
    if name=='lm_engine':
        s=s[:s.index('def start():')]+'''def start():
    if not t.cuda.is_available():raise RuntimeError('Select a CUDA runtime')
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    free,total=t.cuda.mem_get_info()
    if free < 5*2**30:raise RuntimeError('Need 5 GiB free GPU RAM')
    log('start',free=free,total=total,torch=t.__version__,cuda=t.version.cuda,gpu=t.cuda.get_device_name(),engine=sha(__file__))
def finish():
    flush()
    log('release',**stats())
'''+s[s.index('class Problem:'):s.index('def demo():')]
        s=s.replace("gpu(np.load('M.npy',mmap_mode='c'))","gpu(np.load(ROOT/'M.npy',mmap_mode='r').copy())")
        s=s.replace("self.checkpoint=ROOT/'checkpoints'","self.checkpoint=Path(os.environ.get('TITAN_OUTPUT',ROOT/'runs'))/'continuous'")
        s=s.replace('self.checkpoint.mkdir(exist_ok=True)','self.checkpoint.mkdir(parents=True,exist_ok=True)')
    if name=='chemistry':
        s=s.replace("Path('inputs.json')","(ROOT/'inputs.json')").replace("sha('","sha(ROOT/'").replace("np.load('context.npz')","np.load(ROOT/'context.npz')").replace('dm.lambda_h2','lambda_h2')
    if name=='seeds':
        s=s.replace("np.load('M.npy'", "np.load(ROOT/'M.npy'")
    if name=='kernels':
        s=s[:s.index('class Kernels:')]+'''class Kernels:
    """Linux CUDA via CuPy NVRTC on the active torch stream. The portable
    implementation is also used for differential tests and CPU smoke tests."""
    def __init__(self,native=True):
        self.cp=None
        if native and t.cuda.is_available():
            try:
                import cupy as cp
                self.functions={k:cp.RawKernel(code,k) for k in ('diff','adj')}
                for op in self.functions.values():op.compile()
                self.cp=cp
            except Exception as exc:
                import warnings
                warnings.warn('NVRTC unavailable, using PyTorch projector ops: '+str(exc))
    def __call__(self,name,u,x,index,out):
        if self.cp is not None:
            cp=self.cp
            args=(u,x,index,out)
            if not all(a.is_cuda and a.is_contiguous() for a in args) or (
                u.dtype!=t.float32 or x.dtype!=t.float32 or index.dtype!=t.int32 or out.dtype!=t.float32
            ):raise ValueError('kernel requires contiguous CUDA FP32 tensors and int32 index')
            grid,block=((12,u.numel()//76),(256,)) if name=='diff' else ((10,u.numel()//76),(32,8))
            with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
                self.functions[name](grid,block,tuple(cp.asarray(a) for a in args))
        elif name=='diff':
            i=index.long()//76;j=index.long()%76
            out.copy_((u[...,i]*x[...,j]+u[...,j]*x[...,i])*t.where(i==j,1.,2.).to(u).sqrt())
        elif name=='adj':
            # Packed gradients are pulled back through symmetric off-diagonals.
            d=t.eye(76,device=x.device,dtype=x.dtype)
            a=x[...,index.long()]*(2*d+2**.5*(1-d))
            out.copy_((a@u.unsqueeze(-1)).squeeze(-1))
        else:raise KeyError(name)
        return out
'''
    (dst/path.name).write_text(s.rstrip()+'\n',encoding='utf8')
