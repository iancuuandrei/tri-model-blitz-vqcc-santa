# SPDX-License-Identifier: Apache-2.0
"""Serial GPU trials. Free graph pools and reset allocation counters at each boundary."""
from train92 import *
def main():
    mutex=slot()
    assert mem()==0
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(1)
    t.cuda.init()
    assert '5050' in t.cuda.get_device_name()
    t.cuda.set_per_process_memory_fraction(1460*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    raw=Packed()
    native=Native()
    for name in sys.argv[1:]:
        log=Log(HERE/'runs'/name)
        flush()
        t.cuda.reset_peak_memory_stats()
        log('start',stage=True,pid=os.getpid(),python=sys.version,torch=t.__version__,cuda=t.version.cuda,gpu=t.cuda.get_device_name(),numpy=np.__version__,tf32=False,cache=digest(CACHE),
            sources={f:digest(HERE/f) for f in ('series92.py','train92.py','device92.py','apex.py','codes92.py','working_set.py')})
        try:
            out=run(log,raw,native,name,.91)
        finally:
            flush()
            log('clear',stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
        out.update(peak_host_bytes=peak_rss(),sampled_peak_MiB=log.peak,allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,wall_s=clock()-log.t0)
        savejson(log.path/'report.json',out)
if __name__=='__main__':main()
