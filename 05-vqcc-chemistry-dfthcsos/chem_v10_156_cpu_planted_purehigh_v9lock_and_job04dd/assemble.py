# SPDX-License-Identifier: Apache-2.0
from common150 import *
import py_compile
q=w.parent/"chem_v10_a100_overnight"
src=next(q.glob("job_04db_*.py")).read_text(encoding="utf-8-sig")
worker=src[src.index('def run_worker'):src.index('        cdir = out_dir')]
worker=worker.replace('backup_base: Path | None) -> None:', 'backup_base: Path | None, args) -> None:')
worker=worker.replace('    from fine4 import write_state\n','').replace('    from followers import Grid, costs as f_costs, reorder as f_reorder\n','')
worker=worker.replace('    from raw_check import run as raw_run\n','')
worker=worker.replace('    from seeds import initialize\n','').replace('            u, w = initialize(', '            from seeds import initialize\n            u, w = initialize(')
worker=worker[:worker.index('        run_subs =')]+"""        run_subs = [RUN]+PREVIOUS
        warm=None
"""+worker[worker.index('        for rc_dir in search_roots:'):]
worker=worker.replace('        if u is not None:\n','        if u is not None:\n            warm=(best_ec,u.copy(),w.copy())\n')
worker=worker.replace('                        with np.load(sp, allow_pickle=False) as z:\n                            uc, wc = z["U"].astype(float), z["W"].astype(float)', '''                        try:
                            with np.load(sp, allow_pickle=False) as z:
                                uc,wc=z["U"].astype(float),z["W"].astype(float)
                        except Exception as exc:
                            print("Unreadable warm checkpoint",sp,repr(exc),flush=True)
                            continue''')
worker=worker.replace('        p = Problem()', '''        assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
        p = Problem()''')
worker=worker.replace('        begin = clock()', '''        if warm is not None:p.snap(u,w,name+'_warm')
        begin = clock()''')
def part(name):return Path(name).read_text(encoding='utf-8-sig')
out=w/"job_04dd_v10_a100_planted_purehigh_sub235m.py"
out.write_text('\n'.join([part('header.part'),part('grid156.py'),part('native.part'),worker,part('worker.part'),part('tail.part')]),encoding='utf-8',newline='\n')
py_compile.compile(str(out),cfile=str(w/'_tmp/check.pyc'),doraise=True)
print('py_compile PASS',g.sha256_file(out),g.peak_rss_bytes())

