"""Make a local research archive and verify every archived member against the manifest."""
from common import *
import zipfile
def main():
    source=HERE.parent
    prior=source.parents[1]/'00-alphaevolve-arena'/'MASTER_ARCHIVE'
    paths=[source/'chem_astra_v5apex_rtx5050_allgreen'/p for p in ['geometry.py','trellis.cpp','schedule.py','RESULTS.md']]+[
        source/'chem_astra_v4apex_rtx5050_allgreen'/'RESULTS.md',
        source/'chem_astra72_cotrain_lowrank_m8_cpulab'/'V5_APEX.md',
        source/'chem_neon61_allgreen_753092_sub255m'/'compiler61.py',
        source/'chem_neon_xhigh_involution_sub195m'/'compiler_47.py',
        prior/'01_CHEMISTRY_DFTHCSOS_BIBLE.md',prior/'05_BIBLIORAFT_ESECURI_SI_TEORII.md']
    save('method_sources.json',{str(f):sha(f) for f in paths})
    assert json.load(open('results/audit.json'))['status']=='PASS'
    incl=[]
    for p in sorted(Path('.').rglob('*')):
        if not p.is_file() or p.parts[0] in ('cache','__pycache__'):continue
        if p.suffix.lower() in ('.zip','.dll','.sha256','.kmb','.kmx','.pyc') or p.name=='SHA256SUMS.txt':continue
        if len(p.parts)>1 and p.parts[0] not in ('notices','trees','tests','results','circuits','inputs'):continue
        if len(p.parts)==1 and p.suffix not in ('.py','.cpp','.ps1','.md','.html','.csv','.json','.npy','.v5','.log',''):continue
        incl.append(p)
    hashes={p.as_posix():sha(p) for p in incl}
    Path('SHA256SUMS.txt').write_text(''.join(f'{h}  {p}\n' for p,h in hashes.items()),encoding='utf8')
    fn=Path('Astra79_research.zip')
    with zipfile.ZipFile(fn,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in incl+[Path('SHA256SUMS.txt')]:
            meta=zipfile.ZipInfo(p.as_posix(),(2026,12,27,0,0,0))
            z.writestr(meta,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
    with zipfile.ZipFile(fn) as z:
        assert len(z.namelist())==1+len(incl)
        assert not z.testzip()
        for p,h in hashes.items():assert hashlib.sha256(z.read(p)).hexdigest()==h
    Path(str(fn)+'.sha256').write_text(f'{sha(fn)}  {fn.name}\n',encoding='utf8')
    print(len(incl),fn.stat().st_size,sha(fn))
    check()
if __name__=='__main__':main()
