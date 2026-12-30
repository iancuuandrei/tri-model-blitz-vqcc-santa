# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
def edit(s,a,b):
 p=Path(s+'.py');text=p.read_text();assert a in text;p.write_text(text.replace(a,b))
for s in ('relax98','regrow98'):
 edit(s,'        from fast144 import d,project,cpu','''        if os.getenv("CPU_SEARCH144"):
            y=y_of(decode(q[76:],raw.e),w)
            one=1000*np.linalg.norm(matched(raw.base-unpack(o.ravel()@y),decode(q[:76],raw.e))[0])
            return one,1000*np.linalg.norm(y.T@y-raw.M)
        from fast144 import d,project,cpu''')
for s in ('weights94','fixed_model96'):
 edit(s,"if os.getenv('SEARCH144') else","if not os.getenv('CPU_SEARCH144') and os.getenv('SEARCH144') else")
edit('weights94',"if not os.getenv('SEARCH144'):return x","if os.getenv('CPU_SEARCH144') or not os.getenv('SEARCH144'):return x")
edit('fit144.py'[:-3]," x=eng.t.as_tensor(y,device='cuda')\n e2="," if os.getenv('CPU_SEARCH144'):e2=float(np.linalg.norm(y.T@y-raw.M))\n else:\n    x=eng.t.as_tensor(y,device='cuda')\n    e2=")
edit('fit144'," if (HERE/'accel144.py').exists():"," if not os.getenv('CPU_SEARCH144'):")
edit('engine144','def stats(tag):','''def stats(tag):
 if os.getenv('CPU_SEARCH144'):
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules and peak_rss()<=1100000000
    with open('search_cpu.jsonl','a') as f:f.write(json.dumps(dict(tag=tag,time=time.time(),pid=os.getpid(),peak_rss=peak_rss()))+'\\n')
    print('CPU search',tag,peak_rss(),flush=True)
    return''')
edit('engine144',' raw.gtarget=t.as_tensor',' if os.getenv("CPU_SEARCH144"):return raw,load()\n raw.gtarget=t.as_tensor')
edit('run144',' eng.gpu()',' cpu=os.getenv("CPU_SEARCH144")\n if not cpu:eng.gpu()')
edit('run144','    eng.install()','    if not cpu:eng.install()')
edit('run144','    import accel144,coset144,fast144\n    accel144.install();coset144.install();fast144.install()','    if not cpu:\n        import accel144,coset144,fast144\n        accel144.install();coset144.install();fast144.install()')
edit('run144',' finally:eng.finish()',""" finally:
    if cpu:eng.stats('CPU search exited')
    else:eng.finish()""")

