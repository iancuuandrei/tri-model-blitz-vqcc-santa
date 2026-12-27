# SPDX-License-Identifier: Apache-2.0
"""Run the manwithacat retain and measure-out passes on locally generated loaders."""
import sys,json
from pathlib import Path
from build import REPOS
sys.path.insert(0,str(REPOS/'manwithacat-tools/scripts'))
import qhdl_kmb as km
import qhdl_retain as rt
import qhdl_measure_out as mo

def screen(dest):
    report=[]
    for i in range(15):
        path=Path(dest)/f'angle_k_{i}.kmb'
        wire=km.read(str(path))
        n=len(wire.op_types)
        sites=rt.analyse(wire,0,n)['sites']
        stat=rt.summarise(sites,0,n,'all')
        chosen,blocked=mo.select(wire,sites)
        stat.update(slot=i,measure_out_chosen=len(chosen),blocked=dict(blocked))
        if chosen:
            lines,bits=mo.edit_lines(chosen,int(wire.num_bits))
            stat.update(edit_script=lines,bits=bits)
        print(i,stat,flush=True)
        report.append(stat)
    Path(dest+'.qhdl.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':screen(sys.argv[1])
