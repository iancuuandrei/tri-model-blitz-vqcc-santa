# SPDX-License-Identifier: Apache-2.0
"""Check integration anchors against isolated files. Never import the emitter."""
from pathlib import Path
import ast,sys,textwrap,json,re,subprocess,hashlib
from leaf_patch import changed
from prepare import digest
home=Path(__file__).resolve().parent
def run():
    base=home/'source'
    patch49=home.parents[2]/'00-alphaevolve-arena/council_dqi/scripts_astra/candidate49.diff'
    pin='2c8fc25f0a5878d9c7503e37b228120b919e85203052bc9d3c4e6188503c3e49'
    c49=patch49.exists()
    local=home/'combined.diff';result={}
    def apply(path,cwd,check=False):
        subprocess.run(['git','-c','core.autocrlf=false','apply','--whitespace=nowarn',*(['--check'] if check else []),str(path)],check=True,cwd=cwd)
    for name in ['combined','council49_plus_leaf']:
        if name!='combined' and not c49:continue
        if name!='combined':assert digest(patch49)==pin
        ps=[local] if name=='combined' else [patch49,home/'leaf.diff']
        root=home/'checks'/name
        if root.exists():
            # A rerun verifies the previously patched source in place without replacing it.
            suffix=1
            while (home/'checks'/(name+str(suffix))).exists():suffix+=1
            root=home/'checks'/(name+str(suffix))
        root.mkdir(parents=True)
        for q in ps:
            for n in re.findall(r'^--- a/([^ \t\r\n]+)',q.read_text(),re.M):
                assert (root/n).resolve().is_relative_to(root)and(base/n).resolve().is_relative_to(base)
                if not (root/n).exists():
                    (root/n).parent.mkdir(exist_ok=True,parents=True)
                    (root/n).write_bytes((base/n).read_bytes())
            apply(q,root,True);apply(q,root)
        for rel,t in changed():
            assert (root/rel).read_text()==t,rel
        count=0
        for file in root.rglob('*.py'):
            compile(file.read_text(),str(file),'exec');count+=1
        e={}
        def fn(src,name):
            x=next(n for n in ast.parse(src).body if getattr(n,'name',None)==name)
            exec(compile(ast.Module(body=[x],type_ignores=[]),'fn','exec'),e)
            return e[name]
        fused=fn((base/'stack/fixed_input/runs/20261119T020000Z-dqi-peak/source_fusion_native.py').read_text(),'patch')
        s=(root/'stack/code/confluent_ext.py').read_text()
        ext=next(n for n in ast.parse(s).body if getattr(n,'name',None)=='Ext')
        orig=next(n for n in ext.body if getattr(n,'name',None)=='prefix')
        t='\n'.join(s.splitlines()[orig.lineno-1:orig.end_lineno])+'\n'
        import types
        fn0=fn((root/'polarized_gf16_kernels.py').read_text(),'patch_prefix_source')
        sys.modules['polarized_gf16_kernels']=types.SimpleNamespace(patch_prefix_source=fn0)
        u=textwrap.dedent(fused(t))
        compile(u,'fused','exec')
        assert u.index("rec['mE31']")<u.index('_divide_two_fused16') and "extraction.pop('mE31')" in s
        result[name]=dict(compiled_source_files=count,fusion_anchor=True,patched_copy=str(root.relative_to(home)),native_emission=False)
    (home/'patchcheck.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run()
