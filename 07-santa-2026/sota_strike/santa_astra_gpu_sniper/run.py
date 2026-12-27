"""Windows launcher. Send every completed solver candidate through the native gate."""
import json, os, re, subprocess, sys
from pathlib import Path
import campaign as gate

def load_all():
    gate.cases={k:(json.loads(r['starting_values']),json.loads(r['targets']),int(r['value_limit']),int(r['registers'])) for k,r in gate.load(gate.official).items()}
    gate.ref,gate.sec,gate.other=map(gate.programs,(gate.primary,gate.second,gate.aux))
    if gate.sha(gate.primary)!='134d6ed94898cc8fd5ca9b981e6e05d1310aab9ab5b0eeacfb49c2d12d605a18':
        raise ValueError('baseline changed')
    gate.best=gate.programs(gate.out)
    gate.gate(gate.out,sum(map(len,gate.best.values())))

def admit(path):
    item=json.loads(path.read_text())
    gate.accept(item['id'],item['program'],'sniper/'+item['method'])

def main():
    if not __debug__: raise RuntimeError('run without -O')
    mode=sys.argv[1]
    optional=('pack','extra','expanded','walk','repack')
    if mode not in ('gpu','cpu','deep',*optional):raise ValueError(mode)
    lo,hi=map(int,sys.argv[2:4])
    label=sys.argv[4] if len(sys.argv)>4 else mode
    if not re.fullmatch('[a-zA-Z0-9_-]+',label):raise ValueError(label)
    load_all()
    for path in sorted(Path('wins').glob('*.json')): admit(path)
    command=f'./santa_sniper {mode} {lo} {hi}'
    if mode in optional:command=f'./{mode} {lo} {hi}'
    if len(sys.argv)>5:
        src=Path(sys.argv[5])
        if not re.fullmatch('[a-zA-Z0-9_.-]+',str(src)) or not src.is_file():raise ValueError(src)
        command+=' '+str(src)
    width=int(os.getenv('TRIPLE_WIDTH','0'))
    command='export TMPDIR=$PWD/tmp LD_LIBRARY_PATH=$PWD/nvrtc/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib CUDA_CACHE_PATH=$PWD/cache OMP_NUM_THREADS=2 SNIPER_WORKERS=2 TRIPLE_WIDTH='+str(width)+'; ulimit -c 0; exec '+command
    with Path(label+'.log').open('w',encoding='utf8') as log:
        proc=subprocess.Popen(['wsl.exe','--exec','bash','-c',command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=gate.env)
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.startswith('WIN '):
                    admit(Path(line.strip().split()[1]))
                if not line.startswith(('GPU ','CPU ')) or int(line.split()[1])%25==0:print(line,end='',flush=True)
            if proc.wait():raise RuntimeError('WSL run failed, see '+log.name)
        finally:
            if proc.poll() is None:proc.terminate()
    gate.report()

if __name__=='__main__':main()
