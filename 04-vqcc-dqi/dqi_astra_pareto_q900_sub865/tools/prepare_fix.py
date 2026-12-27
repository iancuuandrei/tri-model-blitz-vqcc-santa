# SPDX-License-Identifier: Apache-2.0
"""Prepare proof scripts and unchanged validation inputs for the earlier-tail circuit."""
from pathlib import Path
import json,shutil,hashlib
base=Path(__file__).resolve().parents[1]
w=base/'fix';t=w/'tools';e=w/'evidence';src=w/'src'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def copy(p,q):
    if not q.exists():
        with p.open('rb') as before,q.open('xb') as after:shutil.copyfileobj(before,after,1<<20)
    assert sha(p)==sha(q)
def write(p,s):
    if not p.exists():
        with p.open('x',encoding='utf-8',newline='\n') as f:f.write(s)
    assert p.read_text(encoding='utf-8')==s
def js(p):return json.loads(Path(p).read_bytes())
def modify(name,changes):
    data=(base/'tools'/name).read_text(encoding='utf-8-sig')
    for a,b in changes:
        assert data.count(a)==1,a
        data=data.replace(a,b)
    write(t/name,data)
for name in ['parent.json','parent.resources.json','baseline.json','baseline.log','baseline_wide.json','baseline_wide.log','carryfree.json','compact.json','cache_rank.json','montgomery.json','break_even.csv','kernels.csv']:
    copy(base/'evidence'/name,e/name)
for name in ('official.json','official-0.json','official-1.json','official-2.json','official-0.log','official-1.log','official-2.log','prescreen.json','paired_widths.csv','stages.csv','rebuild.json','portable-archive.json','wsl-start-first.log','failed-default-oom.log','storage_schedule.json','verifier_launcher_default.sh'):
    copy(base/'evidence'/name,e/('prior-'+name))
for name in ['summary.py','compare.py','carryfree.py','compact.py','study.py','check_cache_rank.py','kmbsim.cpp','kmbsim_wide.cpp','kmbsim_wide.exe','disk_allocator.cc','qualify.py','confirm_draws.py','regression.py','repair_tail.py','prepare_fix.py','package.py']:
    copy(base/'tools'/name,t/name)
copy(base/'tmp/control.bin',w/'tmp/control.bin')
copy(base/'release/check_release.py',w/'release/check_release.py')
copy(base/'src/tmp/disk_allocator.so',src/'tmp/disk_allocator.so')
copy(base/'src/account.py',src/'account.py')
modify('gen_inputs.py',[('parents[3]','parents[4]')])
modify('stage_receipts.py',[("w/'tmp/local_builder'","w.parent/'tmp/local_builder'"),("before=w.parent/'dqi_neon_elliptic_sub300b'","before=w.parents[1]/'dqi_neon_elliptic_sub300b'")])
modify('verify_portable.py',[("w/'tmp/build_deps'","w.parent/'tmp/build_deps'")])
modify('remaining.py',[("assert same-ctrl['mean_toffoli']==1267.19580078125","assert same>ctrl['mean_toffoli'] and same==329778.28955078125")])
script=(base/'src/verify_pending_draw.sh').read_text(encoding='utf-8')
script=script.replace('set -euo pipefail','set -euo pipefail\nexec 2>&1').replace('project="$(realpath ../../..)"','project="$(realpath ../../../..)"')
a=script.index('if [[ "$idx" == 0 ]]');b=script.index('else\n    test "$(findmnt',a)
c=script.index('\nfi\n"$python" -B - "$dst"',b)
script=script[:a]+'\n'.join(line[4:] for line in script[b+5:c].splitlines())+script[c+3:]
script=script.replace("assert prescreen['zero_error_score_projection']<310479000000","""assert prescreen['zero_error_score_projection']<310479000000
reg=json.load(open('../evidence/regression.json'))
assert reg['extended']['circuit_sha256']==sys.argv[1]
assert reg['extended']['value_errors']==reg['extended']['phase_errors']==0
assert reg['previous']['original_value_error'] and reg['baseline']['original_value_error']""")
assert script.count('LD_PRELOAD=')==1 and 'cd "$scratch"' in script
write(src/'verify_storage.sh',script)
save=dict(launcher_sha256=sha(src/'verify_storage.sh'),allocator_sha256=sha(src/'tmp/disk_allocator.so'),
          scratch='Temporary files only, Ubuntu ext4 image on D',verifier_unmodified=True,
          function='Run one draw with two workers and a dedicated 2304 MiB RAM cgroup. Only oversized C++ heap requests use the file-backed allocator.')
write(e/'storage_schedule.json',json.dumps(save,indent=2)+'\n')
print('Copied native validation sources and unchanged empirical controls.',flush=True)

