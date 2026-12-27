# SPDX-License-Identifier: Apache-2.0
"""Keep this job's serial build on the three assigned CPUs, including children
which upstream pins to just CPU 0. No other processes are touched."""
from pathlib import Path
import os,sys,time
root=Path(__file__).resolve().parent
def descendants(pid):
    d=Path('/proc')/str(pid)
    children=d/'task'/str(pid)/'children'
    try: kids=children.read_text().split()
    except OSError: return
    yield pid
    for kid in kids: yield from descendants(int(kid))
def main(pid):
    cpus=os.sched_getaffinity(0)
    assert len(cpus)<=3
    path=Path(f'/proc/{pid}/cmdline')
    while path.exists():
        try:
            if b'isr_source/build.py' not in path.read_bytes(): break
        except OSError: break
        for child in descendants(pid):
            try:
                if os.sched_getaffinity(child)!=cpus and Path(f'/proc/{child}/cwd').resolve().is_relative_to(root):
                    os.sched_setaffinity(child,cpus)
                    print('build task',child,'allowed',sorted(cpus),flush=True)
            except OSError: pass
        time.sleep(3)
if __name__=='__main__': main(int(sys.argv[1]))
