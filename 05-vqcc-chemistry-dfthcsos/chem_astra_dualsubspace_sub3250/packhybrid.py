# SPDX-License-Identifier: Apache-2.0
"""Build a second, fully source-only distribution for the coupled construction."""
import zipfile,shutil
from archive import write_zip,sha,dump
from pathlib import Path
src=Path('hybrid_source');src.mkdir(exist_ok=True)
with zipfile.ZipFile('source.zip') as z:z.extractall(src)
for file in 'bond.py auditdual.py freeze.py keeper.cc keeper.py realize.py morecache.py rightsearch.py checkmutations.py'.split():shutil.copyfile(file,src/file)
p=src/'compiler.py'
s=p.read_text()
a="""            invoke('all38',table,q)
            emit(table,[p,q])"""
b="""            invoke('all38',table,q)
            if optimized and table!=source:
                lock=root/'pinned'
                nextbank=root/'right'
                low=root/'mixed'
                final=root/'joined'
                try:
                    invoke('freeze','prepare',table,lock)
                    invoke('rightsearch',lock/'factor.npz',nextbank,10)
                    if not (nextbank/'factor.npz').is_file():raise ValueError('no matching right cache')
                    invoke('morecache',lock,low,11,28,5,7,1237,3)
                    if not (low/'coupled.plan').is_file():raise ValueError('missing joint solution')
                    invoke('bond',p,q,low,lock,nextbank,final)
                    def price(folders):
                        return sum(sum(x.startswith('s ')for x in file.read_text().splitlines())for folder in folders for file in folder.glob('angle_k_*.plan'))
                    if price([final])<price([p,q]):table=final/'factor.npz'
                except (ValueError,subprocess.CalledProcessError) as exc:
                    print('Keeping the complete preliminary construction',exc,flush=True)
                if table==final/'factor.npz':emit(table,[final])
                else:emit(table,[p,q])
            else:emit(table,[p,q])"""
assert a in s;s=s.replace(a,b)
s=s.replace("'solve_47_walsh','subalgebra')","'solve_47_walsh','subalgebra','wide38','keeper')")
s=s.replace("compile_table('guarded.npz','best',True)","compile_table('guarded.npz','hybrid',True)").replace("invoke('verify_all','best')","invoke('checkmutations','hybrid')\n        invoke('auditdual','guarded.npz','hybrid')")
p.write_text(s)
readme=src/'README.md'
s=readme.read_text().replace('.. best','.. hybrid').replace('verify.sh best','verify.sh hybrid').replace('archive.py best official','archive.py hybrid official').replace('best\\submission.npz','hybrid\\submission.npz')
readme.write_text(s+'''
## Coupled pass

The optional coded-table branch tries a second synthesis after the first complete result. It locks batches 0 through 10, generates three independent high checks for batch 11 from its own dead cells, covers their residue with one extra pair, and schedules pure and mixed forms on the same live wires. The right-hand chain through batch 14 is synthesized again and charged. The improved pass is used only if its total price is lower. The mutation interpreter shares the original prefix when testing an appended operation. Removing a phase correction replays the circuit. The independent non-memoized checker remains available as verify_all.py.
''')
pack=src/'pack_source.py';s=pack.read_text().replace('pack_source.py\x27\x27\x27.split()', 'pack_source.py bond.py auditdual.py freeze.py keeper.cc keeper.py realize.py morecache.py rightsearch.py checkmutations.py\x27\x27\x27.split()')
s=s.replace("sha('fixture.npz')==sha(Path('fixture.npz'))","sha('fixture.npz')=='bebbd70bd48d32c432d76cc795b8a16ee7b0f63b90290a0e3668f988edb333bf'")
pack.write_text(s)
members=sorted(list(src.iterdir()))
assert all(f.is_file()and f.suffix not in {'.plan','.exe','.kmb','.json','.dll','.so'} for f in members)
write_zip('source_hybrid.zip',[(f.name,f)for f in members])
dump('hybrid-inventory.json',dict(zip_sha256=sha('source_hybrid.zip'),members={f.name:sha(f)for f in members}))
print(len(members),sha('source_hybrid.zip'),flush=True)
with zipfile.ZipFile('source_hybrid.zip')as z:z.extractall('hybrid_rebuild')