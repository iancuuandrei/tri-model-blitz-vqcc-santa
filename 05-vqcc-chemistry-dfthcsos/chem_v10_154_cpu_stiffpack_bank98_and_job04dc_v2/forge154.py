# SPDX-License-Identifier: Apache-2.0
from local154 import *
import ast,hashlib
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(original)=='724f736f7441f474947e97ed52c90421eb2e88f21a37717c88719f830afdc79a'
s=original.read_text(encoding='utf-8')
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
def before(a,b):replace(a,b+'\n\n'+a)
replace('queue 04dc.', 'queue 04dc v2.\n\n#154 adds exact trace-E2 commuting tree selection, #150 mixed-plane leaders,\nfixed-prefix placement, and revised projection tables. Apache-2.0.')
replace('RUN = "V10_job04dc_bank98_mega_sub240m"','RUN = "V10_job04dc_bank98_mega_sub240m_v2"')
u0=next(line for line in s.splitlines() if line.startswith('UNITS = '))
u=ast.literal_eval(u0[8:])
p=s150/'price_table_softleader_v150.json'
t=json.loads(p.read_bytes())
for a,v in u.items():
 v['B0']=t['B0'][str(a)]['after'] if a!=1473 else t['real148']['0']['ref']
 for k,entry in t['entries'][str(a)].items():
    assert entry['errors']==entry['z_pow']==0 and entry['exp']==entry['obs']
    v[k]=entry['exp']
prices={'v143':ast.literal_eval(next(i.split(' = ')[1] for i in s.splitlines() if i.startswith('PRICE_SOURCE ='))),'v150':sha(p)}
p153=next(root.glob('chem_v10_153_*'))/'price_table_v153.json'
if p153.exists():
 exec(Path('prices153.inc').read_text())
replace(u0,'PRICE_SOURCES = '+repr(prices)+'\nUNITS = {\n'+''.join(f'    {a}: {v},\n' for a,v in sorted(u.items()))+'}')
replace('"H5_m18":make','"H4full_L13":make([2,3,5,6],c,L=13),\n            "H5_m18":make')
# A stable partition of any valid topological order by the selected ideal is legal.
before("        first=soften_order(e,h,first,spec,dict(improve=8,steps=9200,seed=seed+17))","        first=np.r_[first[first<25],first[first>=25]]")
before("    perm=soften_order(e,h,first,spec,dict(improve=8,steps=1250 if smoke else 12700,seed=seed))","    first=np.r_[first[first<25],first[first>=25]]")
replace("if a==b or (groups[a]==groups[b]","if (a<25)!=(b<25) or a==b or (groups[a]==groups[b]")
before("    require(np.max(abs(decode(q[:,perm],e[perm])-decode(q,e)))<1e-14,'edge order')","    require(set(perm[:25])==set(range(25)),'stiff prefix lost')")
exec(Path('patch154.inc').read_text())
if '--check' in sys.argv:
 assert v2.read_bytes()==s.encode('utf-8')
else:
 v2.write_text(s,encoding='utf-8',newline='\n')
print(sha(v2),prices)



