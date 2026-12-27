# SPDX-License-Identifier: Apache-2.0
"""Assemble the measured records, fresh replay and independent serializer audit."""
from pathlib import Path
import sys,json,hashlib,zipfile,math,shutil,io
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from package12 import work,release,complete,digest
from audit12 import inspect
def read(p):return json.loads(Path(p).read_text())
def table(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
def method():
    txt=(root/'method12.template').read_text(encoding='utf-8')
    results=[];metrics=[];salts=[];files=[];screen=[];water=[]
    for name in ['best','strict']:
        a=inspect(work,name,True)
        r=read(work/'receipts'/name/'default.json')
        m=r['metrics']
        assert math.isclose(r['score'],r['num_qubits']*r['lambda_eff']*r['toffoli_count'],abs_tol=1e-5)
        if name=='best':score=r['score']
        results.append([name+'.zip','reachable' if name=='best' else 'full XOR',a['J'],r['num_circuits'],a['width'],r['num_qubits'],f"{a['ccx']:,}",f"{int(r['toffoli_count']):,}",f"{r['lambda_eff']:.9f}",f"{r['score']:,.2f}"])
        metrics.append([name+'.zip',f"{1000*m['error_1']:.9f}",f"{1000*m['error_2']:.9f}",f"{m['E_gap']:.12f}",f"{m['Lambda']:.9f}",a['max_id'],a['mutations']])
        if name=='best':margin=19.95-m['error_2']*1000
        for cell in a['receipts']:
            salts.append([name+'.zip',cell['salt'] or 'empty','PASS',f"{cell['shots']:,}",f"{cell['rss_KiB']:,}"])
        packet=read(work/(name+'.packets.json'))
        assert packet['archive_sha256']==a['zip'] and packet['totals']['ccx']==a['ccx']
        assert packet['totals']['mismatched_addresses']==packet['totals']['nonzero_phase_coefficients']==0
        if name=='best':assert packet['loaders'][1]['zero_input_xor_mismatches']==1678
    for p in sorted(work.glob('*.screen.json')):
        v=read(p)
        if v['shape'] in [[13,127,33],[15,127,28]]:continue
        screen.append([*v['shape'],v['A'],(v['A']-1).bit_length(),f"{v['continuous_mHa']:.6f}"])
    assert len(screen)==12
    screen.sort(key=lambda t:(t[4],t[1],t[2]))
    for tag in ('w12','w13','w15','w15third'):
        r=read(work/(tag+'joint.json'));cfg=read(work/(tag+'.allocation.json'))
        stride=np.array(cfg['stride'])
        widths=[int(np.count_nonzero(stride>=b)) for b in (2,4,8)]
        with np.load(work/(tag+'joint.npz')) as x:
            w=x['angle_words'];J=r['J'];n=int(x['brot'])
            for j in range(J):
                for b in (1,2,4):
                    subset=w[:,j::J][:,stride[j::J]>b]
                    if subset.size:assert np.all((subset&b)==(subset[:,:1]&b))
            assert n==7
        water.append([' × '.join(map(str,r['shape'])),J,' / '.join(map(str,widths)),cfg['removed'],f"{r['error_1']*1000:.6f}",f"{r['error_2']*1000:.6f}"])
        if tag=='w15third':assert widths[-1]>=2
    for name in ['best.zip','strict.zip','source.zip']:
        files.append([name,'`'+digest(release/name)+'`'])
    for k,v in dict(SCORE=f"{score:,.2f}",DELTA45=f'{336254183.20092756-score:,.2f}',DELTA42=f'{332507004.3423207-score:,.2f}',DELTA46=f'{316501090.1913581-score:,.2f}',MARGIN=f'{margin:.3f}',SCORES=table(results),METRICS=table(metrics),SCREEN=table(screen),WATER=table(water),SALTS=table(salts),DIGESTS=table(files),REPLAY='All 28 KMB files, both parameter archives, both submission ZIPs, both compilation records and both proof reports matched byte for byte.').items():
        assert '‡'+k+'‡' in txt,k
        txt=txt.replace('‡'+k+'‡',v)
    assert '‡' not in txt
    (release/'METHOD.md').write_text(txt,encoding='utf-8',newline='\n')
def main():
    replay=root/'replay'
    assert (root/'logs'/'replay.err').read_bytes()==b''
    log=(root/'logs'/'replay.log').read_text()
    assert log.count('proof and ZIP match')==2
    manifest=read(root/'release12.json')
    for k,r in manifest['runs'].items():
        rec=inspect(replay/'work',k,False)
        for key in ('zip','proof','compile','members','params','mode'):assert rec[key]==r[key],(k,key)
    with zipfile.ZipFile(release/'source.zip') as s:
        assert len(s.namelist())==116 and s.testzip() is None
        assert not any(n.endswith(('.kmb','.kmx','.dll','.exe','.so')) for n in s.namelist())
        assert all((replay/n).read_bytes()==s.read(n) for n in s.namelist())
    method()
    complete(replay)
    # The independent reader is solely an evidence check, separate from the generator.
    with zipfile.ZipFile(release/'evidence.zip','a') as z:
        extras=[('packets/independent.py',work/'independent.py'),('packets/LICENSE',root/'LICENSE'),('packets/NOTICE',root/'NOTICE.wave11'),('packets/NOTICE.compiler',root/'compiler'/'NOTICE'),('selection/release12.json',root/'release12.json')]
        for name,path in extras:
            rec=zipfile.ZipInfo(name,(2026,1,1,0,0,0));rec.external_attr=0o100644<<16
            z.writestr(rec,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    names=['best.zip','strict.zip','source.zip','evidence.zip','METHOD.md']
    (release/'SHA256SUMS.txt').write_text(''.join(f'{digest(release/k)}  {k}\n' for k in names),newline='\n')
    for k in names:
        if k.endswith('.zip'):
            with zipfile.ZipFile(release/k) as z:
                assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
                print(k,len(z.namelist()),'members')
    print('FINAL MANIFEST')
    print((release/'SHA256SUMS.txt').read_text())
if __name__=='__main__':main()
