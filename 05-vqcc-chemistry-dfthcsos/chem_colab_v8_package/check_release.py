from pathlib import Path
import tempfile,sys,json,types,subprocess,hashlib,os
p=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
nb=json.loads((p/'FeMoCo_V8_Colab_A100.ipynb').read_text(encoding='utf8'))
with tempfile.TemporaryDirectory(dir=p) as temp:
    cell=''.join(nb['cells'][0]['source'])
    cell=cell.replace('/content/drive/MyDrive/vqcc_chem_colab_v8',p.as_posix()).replace('/content/work',Path(temp).as_posix())
    sys.modules['google.colab']=types.SimpleNamespace(drive=types.SimpleNamespace(mount=lambda path:None))
    ns={}
    exec(cell,ns)
    path=ns['job']
    assert ns['source']==p
    for mode in ('11_127_37_500k','multiseed_11_127_37','r9_r10_revival'):
        args=[sys.executable,'-B','colab_run_v8.py','--mode',mode,'--plan']
        rows=json.loads(subprocess.check_output(args,cwd=path,env=ns['env']))
        print(mode,len(rows))
    subprocess.run([sys.executable,'-B','-c','from v8_utils import check_inputs; check_inputs()'],cwd=path,check=True)
    for line in (p/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split()
        assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h
    print('Release archive and notebook local staging PASS')
