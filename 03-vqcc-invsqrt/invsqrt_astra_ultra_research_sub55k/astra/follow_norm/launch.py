from env_local import *
import runpy
rel,what,*args=sys.argv[1:]
assert rel and all(t not in rel for t in (':','/','\\','..'))
root=use_src(rel)
assert what in ('build','ledger','branches','domain','audit_cost','verify_logic','edges','proof_rewrites','rebuild')
os.chdir(root)
sys.argv=[what+'.py']+args
start=time.perf_counter()
runpy.run_path(str(root/(what+'.py')),run_name='__main__')
print('elapsed and peak',time.perf_counter()-start,peak())
assert peak()<500000000,peak()
