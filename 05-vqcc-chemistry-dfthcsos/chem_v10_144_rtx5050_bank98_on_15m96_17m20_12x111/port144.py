# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
src=Path.cwd().parent/'chem_astra_gpu98_227k_sub256m_and_r9_gamma0'
def edit(module,*edits):
 p=Path(module+'.py')
 s=(src/p).read_text('utf8')
 for a,b in edits:
    assert a in s,a
    s=s.replace(a,b)
 p.write_text('# Modified by Astra #144 for dynamic shapes and bounded RTX search.\n'+s,encoding='utf8')
edit('chain',('tags96.dll','tags144.dll'))
edit('hybrid96',('def bounds(n):','from shape144 import B144\ndef bounds(n):'),('s+127','s+B144'),('76,n,127','76,n,B144'),(',dep,127,',',dep,B144,'))
edit('project96',('OFF=planted_shift(1473)','from shape144 import R144,B144,C144,A144\nOFF=planted_shift(A144)'),('1473','A144'),('size=(93,width)','size=((N+15)//16,width)'),('//127','//B144'),('*127','*B144'),('ome),127','ome),B144'),('reshape(-1,37)','reshape(-1,C144)'),('reshape(11,127,37)','reshape(R144,B144,C144)'),('k<=10','k<=12'),('s<=1024','s<=4096'),('    a=np.arange(n)\n    bills','    if len(x)>256 and k>10:\n        return np.concatenate([project_regular(x[i:i+256],g[i:i+256],h[i:i+256],ch,T[i:i+256],floor) for i in range(0,n,256)])\n    a=np.arange(n)\n    bills'))
edit('one96',('omega),127','omega),B144'))
edit('bank98',('loc//127','loc//w.shape[1]'),('sl=slice(4,len(u)-1)','sl=slice(4,len(u)-((len(u)+76)%16))'))
edit('polish96',('if m>=20:', 'if m>=20 or hi-lo>2:'))
edit('arms96',('typ>=20','typ>=18'))
edit('rebase96',('idx//127,np.arange(1397)//127','idx//B144,np.arange(A144-76)//B144'),('reshape(-1,37)','reshape(-1,C144)'),('reshape(11,127,37)','reshape(R144,B144,C144)'))
edit('bank_solver82',('import numpy as np','import numpy as np\nfrom shape144 import B144'),('//127','//B144'))
edit('table_prep77',('assert (R, B, C, A, m) == (11, 127, 37, 1473, 75)','assert A==76+R*B and m==75'))
edit('orientation',('and n<=1473','and (n+15)//16<=93'))
edit('physics',('if N+r*b>1473','if (N+r*b+15)//16>93'))
for s in ('jointfit96','relax98','regrow98'):
 edit(s,('if best[\'passes\']:promote(HERE/best[\'path\'],HERE/\'arms\'/tag)',"return best"),('raw=Raw();raw.dual()', 'from engine144 import context\n    raw,inp=context()'),('    inp=load()',''),('    folder.mkdir(parents=True)','    folder.mkdir(parents=True,exist_ok=True)') if s=='jointfit96' else (';folder.mkdir(parents=True)',';folder.mkdir(parents=True,exist_ok=True)'))

