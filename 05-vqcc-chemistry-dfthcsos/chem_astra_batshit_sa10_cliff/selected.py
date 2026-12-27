# SPDX-License-Identifier: Apache-2.0
"""Regenerate the measured family starting with the checked FCIDUMP and fixed shift."""
from retrain import run
from pathlib import Path
import json,os,sys
def main(bits):
    assert bits in (10,11,12)
    os.environ['CLIF_ROWS']='128'
    run('raw.py')
    run('prepare.py')
    run('-c','from launch import run;run(3,316,139,8700,445)')
    run('cone.py','r3b316c139')
    run('wide_diagnostics.py','r3b316c139_s3')
    if bits==12:
        run('promote.py','r3b316c139_s3:12')
        run('tangent.py')
        output='tangent12'
    else:
        run('-c',"from roundwide import refine;refine('r3b316c139_s3',%d,1)"%bits)
        os.environ['CLIF_ROWS']='32'
        os.environ['PYTORCH_ALLOC_CONF']='max_split_size_mb:64'
        src=f'r3b316c139_s3_fix{bits}_pol'
        out=src+'_sparse'
        run('-c',f"from discrete import polish;from promote import fromref;polish('{src}','{out}',{bits},iters=24,cycles=4,pen=1.5e-6);fromref('{out}',{bits},force=True)")
        output='clean'+str(bits)
        if bits==10:run('ten.py')
        else:run('canonical.py',out+'_b11_scaled','11',output)
    run('screen.py',output+':'+str(bits))
    r=json.loads(Path(output+'.screen.json').read_text())
    if not r['pass_requested_gate']:raise RuntimeError('No acceptable rebuilt table. Do not compile.')
    print('SHA256',r['sha256'])
if __name__=='__main__':
    settings=json.loads(Path('selection.json').read_text())
    main(int(sys.argv[1]) if len(sys.argv)>1 else settings['bits'])

