# SPDX-License-Identifier: Apache-2.0
"""Serial native Round 2 verifier. Tests source patch application without building a circuit."""
import hashlib,sys,os,zipfile,subprocess,tempfile,json,time
from pathlib import Path
from verify import begin,peak
def patchcheck():
    from r2_patch import build,BASE,OUT
    new,diff=build()
    path=OUT/'candidate49.diff'
    assert path.read_bytes()==diff.encode()
    with zipfile.ZipFile(BASE/'source.zip') as s, tempfile.TemporaryDirectory(dir=OUT,prefix='patch_check_') as td:
        folder=Path(td)
        for n in new:
            if n in s.namelist():
                assert (folder/n).resolve().is_relative_to(folder.resolve())
                (folder/n).parent.mkdir(parents=True,exist_ok=True)
                (folder/n).write_bytes(s.read(n))
        for trial in (['--check'],[]):
            subprocess.run(['git','-c','core.autocrlf=false','apply','--whitespace=nowarn',*trial,str(path)],
                cwd=folder,check=True)
        for n in new:
            assert (folder/n).read_bytes()==new[n].encode(),n
        manifest=(folder/'SOURCES.sha256').read_text(encoding='utf-8')
        for line in manifest.splitlines():
            h,n=line.split('  ',1)
            raw=(folder/n).read_bytes() if n in new else s.read(n)
            assert hashlib.sha256(raw).hexdigest()==h,n
        # PowerShell parser only, never invoke the generated emitter.
        if os.name=='nt':
            subprocess.run(['pwsh','-NoProfile','-NonInteractive','-Command',
                "$e=$null; $t=$null; [void][System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path -LiteralPath 'emit49.ps1').Path,[ref]$t,[ref]$e); if($e.Count){$e;exit 1}"],cwd=folder,check=True)
        return dict(diff_sha256=hashlib.sha256(diff.encode()).hexdigest(),diff_applied=True,
            candidate_manifest_files=len(manifest.splitlines()),source_byte_matches=len(new),
            emitter_parsed=(os.name=='nt'),emitter_executed=False)
if __name__=='__main__':
    begin()
    import r2_audit,r2_replay,r2_kernels,r2_jets,r2_floor
    folder=Path(__file__).resolve().parent
    data={}
    for name,fn in [('patchcheck',patchcheck),('audit',r2_audit.run),('replay',r2_replay.run),
                    ('tensors',r2_kernels.run),('jets',r2_jets.run),('polarized',r2_floor.run)]:
        data[name]=fn()
        print(name,'passed',peak(),flush=True)
    data['source_script_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.py'))}
    data['peak_working_set_bytes']=peak()
    data['process_limit_bytes']=180_000_000 if os.name=='nt' else None
    data['raw_model']={'extract':55560+24-84-2,'terminal':6389,'synthesis':27720,'converter':42229,
        'chien':44031,'converter_return':47324-104-124,'synthesis_return':36102,'terminal_return':7772-310,
        'extract_return':60687-297-84-186}
    raw=sum(data['raw_model'].values())
    assert raw==326647
    data['model_totals']=dict(raw=raw,after_jets=raw-315,if_terminal_repeats=raw-315-25)
    (folder/'r2_results.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')

