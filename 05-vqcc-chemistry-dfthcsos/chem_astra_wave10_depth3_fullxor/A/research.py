# SPDX-License-Identifier: Apache-2.0
"""Optional diagnostic paths after completing the six-word release."""
from rebuild import run,Path,sys,json
def sevenbit():
    # Keep the second research stage after the 3-salt, eight-bit admission.
    if not Path('stage1_doublecliff_b8/certificate.json').exists():
        for label in ('default','wave10-chem-A','wave10-chem-B'):
            r=json.loads((Path('receipts/h3strict')/(label+'.json')).read_text())
            assert r['status']=='PASS'
    run('stage2.py','continuous')
    run('stage2.py','b7seed:q7try:7:absolute:test:3e-6')
    run('finish.py','q7try:0.21')
    run('stage2.py','b7seed:q7soft:7:absolute:long:1.6e-6')
    run('polish.py','q7soft:q7best:6:1.75e-6')
    run('stage2.py','b7seed:q7free:7:relative:long:1.75e-7')
    run('finish.py','q7free:0.21')
    run('polish.py','q7free:q7relaxed:4:2.1e-7')
    run('tight7.py')
    run('readback.py','seven-metrics','b7seed','q7try-measured','q7best-measured','q7free-measured','q7tight-measured')
    run('blockfloor.py','q7best-measured','q7tight-measured')
def tenbit():
    run('cold.py','seven')
    run('water.py','sevenend1:seven8:8:absolute:full:test:1.6e-6','sevenend1:sevenwf:8:absolute:wf8.35:test:2.5e-6')
    run('finish.py','seven8','sevenwf')
    for split,name in [('4','ten46'),('3','ten37')]:
        run('compile.py','sevenwf',name,split)
        run('prove.py',name)
    run('water.py','sevenend1:sevenlow:8:absolute:wf8.0:test:2.5e-6')
    run('low10.py')
    run('cone7.py')
    run('stage2.py','c135long1:q66try:8:absolute:test:3e-6')
    run('finish.py','q66try:0.31')
    run('readback.py','ten-metrics','seven-continuous','seven8-measured','sevenwf-measured','lowcenter-measured','c135long1','q66try-measured')
    run('blockfloor.py','seven8-measured','sevenwf-measured','q66try-measured')
if __name__=='__main__':
    for op in sys.argv[1:]:
        if op=='seven':sevenbit()
        elif op=='ten':tenbit()
        elif op=='gauge':run('signfold.py')
        else:raise ValueError(op)

