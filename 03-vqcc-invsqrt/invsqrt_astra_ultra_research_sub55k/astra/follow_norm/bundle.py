from env_local import *
from pack_release import archive
import zipfile,re
def main():
    files={}
    for file in HERE.iterdir():
        if not file.is_file():continue
        if file.suffix.lower() in ('.py','.cpp','.ps1','.sh','.json','.md','.patch','.log','.txt') or file.name in ('norm9475-source.zip','cube3-clean.zip'):
            files[file.name]=file.read_bytes()
    for folder in ('clean','cond','pair3','pair39','pair3x','pair4x','norm9475','fresh','verified'):
        for file in (HERE/folder/'output').glob('*.json'):
            files[file.relative_to(HERE).as_posix()]=file.read_bytes()
    for archive_name,folder in [('norm9475-source.zip','verified'),('cube3-clean.zip','clean')]:
        with zipfile.ZipFile(archive_name)as z:
            for n in z.namelist():
                assert (HERE/folder/n).read_bytes()==z.read(n)
                files[folder+'/'+n]=z.read(n)
    for k in re.findall(r'\]\(([^)]+)\)',files['FOLLOW_NORM.md'].decode()):
        assert k in files,k
    assert not any(t.is_file()and t.suffix.lower()in('.kmx','.kmb')for t in HERE.rglob('*'))
    archive('norm9475-receipts.zip',files)
    refs=['norm9475-source.zip','norm9475.patch','branches_nested.patch','RESULTS.json','FOLLOW_NORM.md','norm9475-receipts.zip']
    Path('SHA256SUMS').write_text(''.join(f'{digest(k)}  {k}\n' for k in refs),encoding='ascii',newline='\n')
    print(peak())
if __name__=='__main__':main()
