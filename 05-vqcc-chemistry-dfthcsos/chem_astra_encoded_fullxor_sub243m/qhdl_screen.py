# SPDX-License-Identifier: Apache-2.0
"""Run the manwithacat retain and measure-out passes on locally generated loaders."""
import sys,json
from pathlib import Path
from build import REPOS
sys.path.insert(0,str(REPOS/'manwithacat-tools/scripts'))
import qhdl_kmb as km
import qhdl_retain as rt
import qhdl_measure_out as mo
import qhdl_measure_first as mf
import qhdl_lifetime_allocator as la
import numpy as np
from emit import prove
import kickmix

def screen(dest):
    report=[]
    trial=Path(dest+'.recolour')
    trial.mkdir(exist_ok=True)
    words=np.load(Path(dest)/'submission.npz')['angle_words']
    delta=words.reshape(len(words),15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    for i in range(15):
        path=Path(dest)/f'angle_k_{i}.kmb'
        wire=km.read(str(path))
        n=len(wire.op_types)
        sites=rt.analyse(wire,0,n)['sites']
        stat=rt.summarise(sites,0,n,'all')
        chosen,blocked=mo.select(wire,sites)
        stat.update(slot=i,measure_out_chosen=len(chosen),blocked=dict(blocked))
        first=mf.scan(path)
        stat['measure_first']={k:first[k] for k in ('sites','ccx_sites','toffoli_saving_static','sha256')}
        ops,qs,order,_=la.references(wire)
        iv=la.build_intervals(wire,ops,qs,order,la.reset_ops(wire)[0])
        regs=la.register_qubits(wire)
        col=la.colour(iv,n,regs,False)
        streams,ids=la.recolour(wire,ops,qs,order,iv,col)
        newq=max(int(ids.max())+1,max(regs)+1)
        alt=trial/path.name
        km.patch_qubits(wire,str(alt),streams,{},newq)
        stat['recolour']=dict(width_in=int(wire.num_qubits),width_out=newq,
            equivalence=la.check_equivalence(str(path),str(alt)),
            proof=prove(kickmix.Circuit.from_file(alt,format='kmb'),delta[i]))
        assert newq<=wire.num_qubits
        if chosen:
            lines,bits=mo.edit_lines(chosen,int(wire.num_bits))
            stat.update(edit_script=lines,bits=bits)
        print(i,stat['free_total'],len(chosen),first['toffoli_saving_static'],newq,flush=True)
        report.append(stat)
    Path(dest+'.qhdl.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':screen(sys.argv[1])
