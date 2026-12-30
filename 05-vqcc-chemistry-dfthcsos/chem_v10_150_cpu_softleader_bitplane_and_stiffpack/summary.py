# SPDX-License-Identifier: Apache-2.0
from ledger import *
P=js('price_table_softleader_v150.json')
oracle={k:v for path in Path('chem').glob('oracle*.json') for k,v in js(path).items()}
mappings={nm:js('chem/mapping_'+nm+'.json') for nm in ['35','37']}
main=mappings['35']
assert np.array_equal(np.load('tree_stiffpack.npy'),main['tree'])
assert np.array_equal(np.load('candidate_stiffpack.npz')['angle_words'],np.load('chem/topo_car5_35.npz')['angle_words'])
for name,m in mappings.items():
 for tag in ['new_reparam_','new_snap_']:
  base=np.array(js('chem/stiff_'+name+'.json')['values'])
  cur=np.array(js('chem/stiff_'+tag+name+'.json')['values'])
  old=base[25:].sum(0);new=cur[25:].sum(0)
  m[tag+'post_stiffness']=dict(old=old,new=new,reduction_pct=100*(1-new/old),n_top25_in_prefix=len(set(np.argsort(-cur[:,1])[:25])&set(range(25))))
 assert set(m['new_to_old'][:25])==set(m['all_objectives']['trace_e2']['unrestricted'][:25])
 g.safe_dump_json(f'chem/packed_{name}.json',m)
g.safe_dump_json('reordered_mapping.json',dict(primary='35',new_to_old=main['new_to_old'],old_to_new=main['old_to_new'],tree=main['tree'],indexing='zero based; column permutation applies to original words. candidate_stiffpack.npz is independently regauged to car5_quad.',bases=mappings))
chem={}
for pattern in ['soft','pair','mix','joint','tune','splt*','abs']:
 for p in Path('chem').glob(pattern+'_*.json'):
  k=p.stem;s=js(p)
  chem[k]={j:s[j] for j in ('pre','post','planes','changed_words','sha256') if j in s}
  if 'act_'+k in P['all_trials']:chem[k]['verified_ccx']=P['all_trials']['act_'+k]['exp']
assert len(chem)==98
stats=P['verification']
demo=js('family_150.json');s=demo['official'];assert s['status']=='PASS' and s['verified_shots']==94272
baseline=js(b/'verify_logs/summary.json')
assert js('family_148.json')['sha']==baseline['angle_word_sha256']
assert np.array_equal(np.load('chem/mix_top_11_26.npz')['angle_words'],np.load('rank26_demo/submission.npz')['angle_words'])
peaks=[json.loads(line) for line in open('logs/peak.jsonl')];worst=max(peaks,key=lambda x:x['peak_rss_bytes'])
assert worst['peak_rss_bytes']<=240000000
assert len(P['entries'])==5 and all(len(row)==20 for row in P['entries'].values())
sources=[a/k for k in ['cache89_143.py','priority66_143.py','price_table_v143.json','v10_mega_compile_v143.py','car5_quad_143.py']]+[b/k for k in ['roll148.py','B0_4.json','SEARCH.md','release/best.zip','release/submission.npz']]+[c/f'11_127_{i}'/k for i in [35,37] for k in ['candidate.npz','tree.npy']]+[g.VERIFIER_DIR/'dfthcsos'/k for k in ['verify.py','FeMoCo76o113e.fcidump','scoreinfra/reference.py','scoreinfra/circuits.py','scoreinfra/dfthc_math.py']]+[g.DIR_136/'verify136.py',g.NATIVE_100/'leader.dll',g.NATIVE_100/'planes89.dll']
g.safe_dump_json('sources.json',{str(k):g.sha256_file(k) for k in sources})
z=dict(reference148=dict(ccx=3596,score=baseline['score'],gap_to_supplied_public=baseline['score']-243730000,same_word_improvement=0,kickmix_replay=js('family_148.json')),demo=demo,peak_worker=worst,peak_rss_bytes=worst['peak_rss_bytes'],verification=stats,grid=P['entries'],strict=P['strict_zero_to_absolute'],split=P['split'],b0=P['B0'],dense148=P['real148'],FCIDUMP=js('chem/raw.json'),raw_official=oracle,perturbations=chem,tree=mappings,fd_max_scaled_error=max(r['scaled_error'] for n in ('35','37') for r in js('chem/fd_'+n+'.json')),verdicts=dict(standalone_L12='GO compiler, REVISE chemistry',standalone_L13='GO small compiler savings',standalone_L14='KILL as a standalone cost strategy',literal_copy='KILL direct projection',mixed_rank26='GO as a seed, REVISE for full-pass score',rank24='REVISE',bitplane_one='KILL for 20 CCX target',bitplane_two_L4_L2='GO compiler, KILL naive snapping',B0='GO other shapes, no #148 win',dense148='KILL port for fixed 270 schedules',commuting='GO',reparameterization='GO exact representative change, REVISE true partition change'))
g.safe_dump_json('results.json',z)
print('OK',s['score'],worst)
def table(headers,rows):
 def row(x):return '| '+' | '.join(map(str,x))+' |'
 return '\n'.join([row(headers),row(['---']+['---:']*(len(headers)-1))]+[row(r) for r in rows])
grid=table(['L / m',*As],[[f'{L} / {m}',*[int(P['entries'][str(A)][f'L{L}_m{m}']['exp']) for A in As]] for L in Ls for m in Ms])
strict=table(['L',*As],[[L,*[int(P['strict_zero_to_absolute'][str(A)][f'L{L}_m30']['exp']) for A in As]] for L in Ls])
split=table(['Restricted bits','Values per 16','1408 CCX','Saved','1473 CCX','Saved'],[[n,L,*[int(P['split'][str(A)][f'{n}bits_L{L}'][key]) for A in (1408,1473) for key in ['exp','saving_vs_143_dense']]] for n in (5,10) for L in (8,4,2)])
soft=table(['Leader','m','35 e1 / e2','#148 e1 / e2'],[[f'B{k}' if k else 'All four',m,*[f"{v['e1_mHa']:.3f} / {v['e2_mHa']:.3f}" for v in [chem[f'soft_{nm}_{k}_{m}']['post'] for nm in ('35','148')]]] for m in (26,24) for k in (6,9,11,13,0)])
text=Path('report_template.md').read_text(encoding='utf-8')
for k,v in dict(GRID=grid,STRICT=strict,SPLIT=split,SOFT=soft,SCORE=s['score'],PEAK=worst['peak_rss_bytes'],HASH=s['submission_sha256'],GAP=s['score']-baseline['score']).items():text=text.replace('@'+k+'@',str(v))
Path('REPORT.md').write_text(text,encoding='utf-8')
