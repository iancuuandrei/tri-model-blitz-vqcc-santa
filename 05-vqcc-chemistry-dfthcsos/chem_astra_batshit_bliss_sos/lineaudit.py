# SPDX-License-Identifier: Apache-2.0
"""Per-line attribution and drift checks against the supplied package."""
from pathlib import Path
import ast,os,hashlib,csv,json
root=Path(os.environ.get('DFTHCSOS',Path(__file__).resolve().parents[2]/'data/official/verifiers/dfthcsos'))
sections={
1:"Contract and costs",77:"Imports and bindings",119:"Constants and hard gates",144:"Convert to verifier coordinates",
169:"Dimensions and read-only input object",200:"Validate factorization and force reference shifts",231:"Resolve tree",
263:"Evaluate recovered words",361:"Numerical gates",382:"Simulated loader charge",417:"SpinFreeData_V1",
470:"Combine persistent and temporary space",518:"Rejections and scalar objective",556:"Simulation and digest",
604:"Admission and official summary",677:"CLI arguments and result serialization",717:"Exports and entry point"}
def sha(b):return hashlib.sha256(b).hexdigest()
files={}
with open('lines.tsv','w',encoding='utf-8',newline='') as stream:
    writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
    writer.writerow(['file','line','section','enclosing_definition','statement','line_sha256'])
    for p in (root/'verify.py',*(sorted((root/'scoreinfra').glob('*.py')))):
        raw=p.read_bytes()
        src=raw.decode('utf-8').splitlines(keepends=True)
        if p.name=='verify.py':
            assert sha(raw)=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
            assert len(src)==744
        fn=['module']*len(src)
        kind=['layout']*len(src)
        tree=ast.parse(raw)
        for node in ast.walk(tree):
            if isinstance(node,ast.stmt):
                tag=type(node).__name__
                if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):tag='docstring'
                if isinstance(node,(ast.ClassDef,ast.FunctionDef)):
                    for k in range(node.lineno-1,node.end_lineno):fn[k]=node.name
                for k in range(node.lineno-1,node.end_lineno):kind[k]=tag
        path=p.relative_to(root).as_posix()
        files[path]=dict(sha256=sha(raw),lines=len(src))
        for idx,line in enumerate(src):
            typ='blank' if not line.strip() else 'comment' if line.strip().startswith('#') else kind[idx]
            name=sections[max(k for k in sections if k<=idx+1)] if p.name=='verify.py' else p.stem
            writer.writerow([path,idx+1,name,fn[idx],typ,sha(line.encode())])
Path('line-hashes.json').write_text(json.dumps(files,indent=2)+'\n')
print(files)
