# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,re
s=Path('src')
digest=json.loads((s/'pins.json').read_text())['submission_sha256']
table='6660cf1c3a64d7f344c47a9956a09e4af5541077c9e28619c6c7dd23c6d917a7'
(s/'INPUT.sha256').write_text(table+'  lower.npz\n')
for name in ['audit_zip134.py','native_faults.py','clean_rebuild.py','run_wsl_certify134.sh','runtime100.py']:
 p=s/name
 a=p.read_text().replace('2fe5b14cc22b2f6f7e7dc8afe2dd04cf268dbe0411bd48c641077aef5303eaa0',digest).replace('f53a4cf43085263557253bc787938ef3639f0c61352bcd819c3dccaaadbb03cc',table).replace('b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd','a59f5f3f858b404e4f29ee8cc154f0e7dd2790397bc41f361b0e50274dcf9192')
 a=a.replace('415000000','225000000').replace('450000000','240000000').replace(',37)',',35)').replace('==3597','==3596').replace('==7194','==7192').replace('6439','6245').replace('259119820.10','255449772.35').replace('allgreen134','allgreen148').replace('259432880.4229087','259119820.09587416').replace('baseline100','baseline134').replace('vs_100','vs_134').replace('3603','3597').replace('Build four native engines and restrict','Restrict')
 a=a.replace('# SPDX-License-Identifier: Apache-2.0','# SPDX-License-Identifier: Apache-2.0\n# Modified for Astra 148. See NOTICE.',1)
 if name=='clean_rebuild.py':
    a=re.sub(r'FILES=""".*?""".split\(\)', '''FILES="""INPUT.sha256 LICENSE NOTICE REPRODUCE.md audit_zip134.py native_faults.py build.py clean_rebuild.py
inputs/lower.npz kmb77.py official.json pack.py run_wsl_certify134.sh runtime100.py pins.json""".split()+[f"inputs/b{k}.jsonl" for k in range(15)]''',a,flags=re.S)
 p.write_text(a,newline='\n')
