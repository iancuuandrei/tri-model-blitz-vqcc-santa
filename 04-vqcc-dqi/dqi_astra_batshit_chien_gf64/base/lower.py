# SPDX-License-Identifier: Apache-2.0
"""Lower only a fresh local compiler output. Save receipts for every attempted pass."""
from pathlib import Path
import argparse, csv, gc, json, os, shutil, sys, time
import post as p

def loads(path):
    return json.loads(path.read_text())

def main(folder):
    assert folder.parent==p.ROOT and (folder/'fusion_counts.json').exists()
    assert loads(folder/'wires.json')['num_qubits']==889
    out=folder/'post_0_8'
    if not (out/'post.json').exists():p.optimize(folder,0,8)
    head=loads(out/'post.json')
    path=out/head['output']
    info=loads(path.with_suffix('.resources.json'))
    assert p.digest(path)==info['sha256']
    stages=info['stages']
    # Preserve the first full candidate for a separate, independent screen.
    (folder/'candidate.txt').write_text(str(path.relative_to(p.ROOT).as_posix())+'\n')
    print("CANDIDATE",path,flush=True)
    p.sweep(folder,8)
    log=dict(source=p.digest(folder/'full.kmb'),after_retention=p.digest(path),passes=head)
    scan,rows=p.measure_runs(path,stages)
    p.dump(out/'measure-first.json',scan)
    log['measure_first']=scan['toffoli_saving_static']
    if rows:
        updated=out/'first.kmb'
        rec=p.MF.apply_rewrite(str(path),str(updated),rows)
        p.dump(out/'measure-first-applied.json',rec)
        if updated.exists():
            path=updated
            stages=p.ledger(path,folder)
    del rows
    gc.collect()
    k=p.K.read(str(path))
    regions=[]
    chosen=[]
    for r in stages:
        if not r['unconditional_T']:continue
        lo,hi=r['start'],r['stop']
        hits=p.RT.analyse(k,lo,hi)['sites']
        info=p.RT.summarise(hits,lo,hi,r['stage'])
        selected,skip=p.MO.select(k,hits)
        info.update(measure_out=len(selected),skipped=dict(skip))
        regions.append(info)
        chosen.extend(selected)
        p.dump(out/'measure-out.json',regions)
        print(info,flush=True)
    lines,bits=p.MO.edit_lines(chosen,k.num_bits)
    del k
    log['measure_out']=bits
    if bits:
        script='\n'.join(lines)+'\n'
        (out/'out.qed').write_text(script)
        p.ED.edit_file(path,script,out/'out.kmb')
        path=out/'out.kmb'
    gc.collect()
    p.ledger(path,folder,True)
    rec=loads(path.with_suffix('.resources.json'))
    log['recolour']=rec['qhdl']
    narrow=path.with_suffix('.narrow.kmb')
    if narrow.exists() and rec['qhdl']['recolour_Q']>=889:
        path=narrow
        p.ledger(path,folder)
    log.update(selected=path.relative_to(p.ROOT).as_posix(),sha256=p.digest(path))
    p.dump(folder/'lowering.json',log)
    print("LOWERED",log,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    main(ap.parse_args().folder.resolve())
