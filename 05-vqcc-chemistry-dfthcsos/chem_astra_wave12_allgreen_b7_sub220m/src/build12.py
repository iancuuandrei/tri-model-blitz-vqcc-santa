# SPDX-License-Identifier: Apache-2.0
"""Fresh-replay and cold-build workflows for Wave 12."""
from rebuild import src,base,work,logs,digest,run,stage,os,sys,subprocess,json,time,Path
from build11 import compiler
import zipfile

def native():
    compiler('native','','native')
def replay(manifest):
    for name in ('best','strict'):
        record=manifest['runs'][name]
        file=base/'parameters'/name/'submission.npz'
        assert digest(file)==record['params']
        compiler('final12',f'rebuild {file} {name} {record["mode"]}',name)
        with zipfile.ZipFile(work/(name+'.zip')) as z:
            names=z.namelist()
            assert sorted(names)==sorted(record['members'])
            for k in names:
                path=work/name/k
                assert z.read(k)==path.read_bytes()
                assert digest(path)==record['members'][k]
        assert digest(work/(name+'.zip'))==record['zip']
        assert digest(work/(name+'.proof.json'))==record['proof']
        assert digest(work/(name+'.compile.json'))==record['compile']
        print(name,len(names),'members, compile report, symbolic proof and ZIP match',flush=True)
def main(task):
    if not __debug__:raise SystemExit('Python assertions must be enabled.')
    recipe=json.loads((base/'release12.json').read_text())
    if task=='replay':
        native()
        replay(recipe)
    elif task=='raw':
        stage('inputs')
        for command in recipe['training']:
            module,opts,log=command
            run(module,opts,log)
        run('verify_inputs','after','after')
        if (work/'before.json').read_bytes()!=(work/'after.json').read_bytes():raise ValueError('input or tool change')
        native()
        for name,record in recipe['runs'].items():
            model=record['model']
            compiler('final12',f'fit {model} {name} {record["mode"]}',name)
            print(name,'raw build',digest(work/(name+'.zip')),flush=True)
    elif task=='trials':
        stage('inputs')
        run('screen12')
        for command in recipe['experiments']:
            module,opts,log=command
            run(module,opts,log)
    else:raise ValueError(task)
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'replay')
