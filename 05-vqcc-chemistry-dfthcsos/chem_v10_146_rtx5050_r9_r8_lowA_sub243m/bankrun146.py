# SPDX-License-Identifier: Apache-2.0
from campaign146 import *
import shutil
base=Path.cwd()
bank=base/'bank'
def sub(label,args,gpu):
 if Path('halt').exists():raise SystemExit(2)
 env=os.environ.copy()
 env.update(PYTHONPATH=str(bank),CUDA_VISIBLE_DEVICES='0' if gpu else '')
 if gpu:env.update(SEARCH144='1')
 if gpu:idle(label)
 with open('logs/'+label+'.log','a') as out,open('logs/'+label+'.err','a') as err:
    result=subprocess.run([sys.executable,'-u','-B',*args],stdout=out,stderr=err,cwd=bank,env=env)
 if gpu:idle('exit_'+label)
 print(label,result.returncode,time.ctime(),flush=True)
 result.check_returncode()
def do(name):
 rec=Path('receipts/'+name+'_base.raw.json')
 if not rec.exists() or not json.loads(rec.read_text())['chemistry_pass']:return
 sub(name+'_prepare',['prepare146.py',name],False)
 if name.startswith('9_127'):arms=['H1','H4full','H6_5xL12']
 else:arms=['H1','H4full','B1fit']
 def done(a):return bank/'work'/name/a/'done.json'
 for batch in range(2):
    todo=[a for a in arms if not done(a).is_file()]
    if todo:sub(name+'_bank'+str(batch),['run144.py',name,*todo],True)
    if json.loads(done('H1').read_text())['passes']:break
    arms+=['B1fit','F3','F4','F5']
 names=[]
 for dest in (bank/'work'/name).glob('*/done.json'):
    data=json.loads(dest.read_text())
    label=name+'_'+dest.parent.name
    f=base/'exports'/(label+'.npz')
    shutil.copyfile(bank/data['path'],f)
    assert __import__('hashlib').sha256(f.read_bytes()).hexdigest()==data['sha256']
    names.append(str(f.relative_to(base)))
 run(name+'_portfolio_raw','raw146.py',*names,cpu=True)
if __name__=='__main__':
 for name in (sys.argv[1:] or ['9_127_48','9_127_45','9_111_47','8_118_53']):
    do(name)
 idle('bank_end')
