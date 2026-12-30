# SPDX-License-Identifier: Apache-2.0
"""Serial replay, on Windows in a fresh source-only copy at the original depth."""
from working_set import limit_rss
limit_rss(1040)
from pathlib import Path
import sys,os,subprocess,shutil,json
W=Path(__file__).parent.resolve()
up=W.parent/'chem_astra_gpu92_v8omega_pilot'
def run(program,*args,gpu=False):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if gpu else '-1')
    subprocess.run([sys.executable,'-u','-B',program,*args],cwd=W,env=env,check=True)
def passes(f):
    return json.loads((W/f/'table.cpu.json').read_text())['passes']
def main():
    assert not any((W/x).exists() for x in ('prep','runs','hybrids','fci_cache','RESULTS.json'))
    assert Path(os.environ['TMP']).resolve()==W
    adj=['omega_37_16_12_2','local_42_80_8_2_swap']
    for suffix in ('','_equal','_all65','_equal65'):
        for name in adj:shutil.copytree(up/'prep'/name,W/'prep'/(name+suffix))
    run('controls93.py')
    for suffix in ('','_equal','_all65','_equal65'):
        names=[n+suffix for n in adj]
        for name in names:
            if suffix.endswith('65'):run('all65.py',name,'12' if suffix=='_equal65' else '110',gpu=True)
            else:run('matched93.py' if suffix else 'train92.py',name,'0',gpu=True)
        if suffix!='_all65':
            run('recover92.py','primary',*names)
            run('recover92.py','deep',names[0])
            run('reopen92.py','3',names[0])
        if suffix in ('','_all65'):run('recover93.py',*[n+'/reset' for n in names])
    original=['A_omega_37_2_0','A_omega_42_2_0','A_local_42_2_0','A_local_37_2_0']
    alt=['A_omega_37_2_2','A_omega_42_2_2']
    run('prep93.py',*original)
    for n in original:run('train93.py',n,'.91',gpu=True)
    run('recover93.py',*[n+'/main' for n in original])
    run('recover93.py',original[1]+'/main-1',original[0]+'/main-1')
    run('prep93.py',*alt)
    run('coset93.py',*alt)
    for n in alt:run('train93.py',n+'c','.94',gpu=True)
    for stage in ('main','main-1'):
        run('recover93.py',*[n+'c/'+stage for n in alt])
    run('recover93.py',alt[0]+'c/main-2')
    gate37='runs/A_omega_37_2_2c/main-2'
    gate42='runs/A_omega_42_2_0/main-1'
    second42='runs/A_omega_42_2_2c/main-1'
    for c,gate in [(37,gate37),(42,gate42)]:
        assert passes(gate),'No 2-lock pass. Do not advance to four.'
        run('raw93.py',gate+'/table.npz=gate_omega_'+str(c)+'_2')
        n=f'A_omega_{c}_4_0'
        run('prep93.py',n)
        if c==42:
            run('train93.py',n,'.91',gpu=True)
            run('recover93.py',n+'/main')
        run('coset93.py',n)
        run('train93.py',n+'c','.94',gpu=True)
        run('recover93.py',n+'c/main')
        assert not passes('runs/'+n+'c/main'),'New 4-lock pass. Review the changed outcome.'
    run('raw93.py','runs/A_omega_42_2_2c/main/table.npz',second42+'/table.npz')

    for tag,base in [('first42',gate42),('rank37',gate37),('rank42',second42)]:
        run('hybrid93.py','init',base+'/table.npz',tag)
        for width in ('m22','m20'):
            d='hybrids/'+tag+'/'+width
            if tag=='first42':run('hybrid93.py','proof',d)
            run('hybrid93.py','refit',d,'refit')
    for c in ('37','42'):
        run('triple93.py',c)
        for variant in (['trio','pair','single'] if c=='37' else ['trio','pair']):
            run('hybrid93.py','refit',f'hybrids/multi{c}/{variant}','refit')
    run('polish93.py','hybrids/multi37/single/refit','hybrids/multi37/pair/refit','hybrids/rank37/m22/refit')
    run('bridge93.py')
    run('tight93.py')
    run('onebody93.py','hybrids/multi42/pair/refit/tight')
    replay=[]
    for f in sorted((W/'hybrids').rglob('table.cpu.json')):
        if json.loads(f.read_text())['passes']:
            d=f.parent.relative_to(W).as_posix()
            replay.append(d+'/table.npz')
            run('hybrid93.py','proof',d)
    if replay:run('raw93.py',*replay)
    run('raw93.py','runs/omega_37_16_12_2_equal65/reopen3/table.npz','runs/local_42_80_8_2_swap_equal65/primary/table.npz',
        'runs/omega_37_16_12_2_all65/reset/table.npz','runs/local_42_80_8_2_swap_all65/reset/table.npz',
        *[f'runs/A_local_{c}_2_0/main/table.npz' for c in (37,42)],*[f'runs/A_omega_{c}_4_0c/main/table.npz' for c in (37,42)])
    for root in ('runs','hybrids'):
        for f in sorted((W/root).rglob('table.cpu.json')):
            if json.loads(f.read_text())['passes']:
                run('-c',"from full92 import *; print(make(HERE/sys.argv[1],0,True))",f.with_name('table.npz').relative_to(W).as_posix())
    (W/'gpu_final.csv').write_bytes(subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu','--format=csv']))
    run('audit_inputs93.py')
    run('audit93.py')
    run('allraw93.py')
    run('publish93.py')
    subprocess.run(['python','-B','schema93.py'],check=True,cwd=W)
    run('chart93.py')
    run('quality93.py')
    run('checksums92.py','--build')
if __name__=='__main__':main()



