# SPDX-License-Identifier: Apache-2.0
"""Evidence for the partial compiler runs and explanation of the pure-low correction."""
from record149 import *
def enrich():
    data=read('results.json')
    by={a['name']:a for a in data['raw']}
    masks=read('receipts/structure.json')
    laws={m['name']:m for m in masks}
    proof=[]
    for depth in [14,13]:
        p=Path('compiled/strictC'+str(depth))
        source='strict20_'+str(depth)+'_94_8_7_5_4_b4'
        row=by[source]
        assert row['sha256']==laws[source]['sha256']
        man=read(p/'compile_manifest.json')
        words=np.load(row['path'])['angle_words']
        assert man['words_sha256']==hashlib.sha256(words.tobytes()).hexdigest()
        assert man['selected_batches']==[4,5,7,8]
        items=[]
        for r in man['records']:
            v=r['verify']
            assert r['structure']['m']==20 and r['structure']['L']==depth
            assert v['verified'] and v['qubits']<=128 and v['mutations_rejected']>=11 and v['shots_per_addr_per_dir']==64
            assert v['sha256']==sha(p/r['kmb'])
            assert all(v[f]==0 for f in ('word_errors','scratch_errors','phase_errors','selection_errors','z_pow'))
            items.append(dict(k=r['k'],sha256=v['sha256'],ccx=v['ccx'],mutations=v['mutations_rejected'],shots=v['shots_per_addr_per_dir'],qubits=v['qubits']))
        proof.append(dict(status='VERIFIED single loaders only',shape='11/127/35',source=source,receipt=str(p/'compile_manifest.json'),L=depth,m=20,loaders=items,chemistry=row['chemistry_pass']))
    assert laws['B8scale']['actual']['8']==[20,15]
    data['mask_experiments']=dict(verified=proof,structures=masks,control=dict(name='B8scale',status='PROJECTED',assumed_cost=3596,score=by['B8scale']['lambda_eff']*405*13437))
    for p in (Path('compiled/H1fit'),Path('compiled/scale149'),Path('compiled/floor1'),Path('compiled/floor4')):
        assert sha(p/'submission.npz')==read(R/(p.name+'.raw.json'))['sha256']
    save('results.json',data)
    markdown=Path('RESULTS.md').read_text(encoding='utf8')
    content=['## VERIFIED low-mask audit','',
    'The initial screen measured only the mixed terms. A nonzero pure-low term kept the full L15 cost even when every complete bank had identical parity. The [#143 structure audit](receipts/structure.json) checks both terms. Labels beginning with a16, a18, a19 or a20 refer to the initial mixed-term experiment. Only the corrected runs establish the advertised mask width. The strict variants first force the pure-low syndrome to zero at a common low address, then repair each bank inside the parity kernel.', '',
    f"The B8scale control passed chemistry at {by['B8scale']['e1_mHa']:.9f} and {by['B8scale']['e2_mHa']:.9f} mHa. Its actual signature remains m20/L15. At an assumed 3,596 CCX per pass and its measured λ of {by['B8scale']['lambda_eff']:.9f}, its PROJECTED score is {data['mask_experiments']['control']['score']:,.2f}. The table was excluded from release.",'',
    '|VERIFIED partial compilation|B4|B5|B7|B8|e₁ mHa|e₂ mHa|','|---|---:|---:|---:|---:|---:|---:|']
    for z in proof:
        row=by[z['source']]
        content.append(f"|[L{z['L']} m20](compiled/strictC{z['L']}/compile_manifest.json)|"+'|'.join(str(t['ccx']) for t in z['loaders'])+f"|{row['e1_mHa']:.9f}|{row['e2_mHa']:.9f}|")
    content+=['','Each of these eight isolated loaders passed 64 shots per address per direction and rejected at least 11 mutations. Both tables failed raw chemistry and have no submission score. The m16 L14 and L13 variants and the m22 L14 test were also confirmed by direct inspection of the angle words.','']
    point='## VERIFIED search coverage and limits'
    content.extend(['## VERIFIED endpoint summary','',
    'The 15/95/29 continuous error fell from 12.417837 to 12.403719 mHa on the RTX and then to 12.394461 mHa on CPU. The short CPU lock and weight refit finished at 29.278057 mHa. For the follower search, the previously passing margin_fit1 and its joint refit remained the stronger starting points. The lock did not achieve the requested 17.8 mHa base.','',
    '|VERIFIED endpoint|e₁ mHa|e₂ mHa|λ effective|','|---|---:|---:|---:|'])
    for label,key in [('New sorted tree after CPU lock','host11_127_35_1'),('New 15/95/29 after CPU lock','hostCPU15_1'),('H0','15_95_29__H0__scale__scale3'),('H5','15_95_29__H5__scale__scale3'),('H1','15_95_29__H1__coupled0'),('H1 with relax','15_95_29_H1_relax__step0'),('H1 m22','11_127_35__H1safe__scale__scale3'),('Corrected B8 L14 m20 after refit','strictB8ref_fit2')]:
        if key not in by:continue
        row=by[key]
        content.append(f"|[{label}]({row['receipt']})|{row['e1_mHa']:.9f}|{row['e2_mHa']:.9f}|{row['lambda_eff']:.9f}|")
    content.extend(['','All searches are finite. A chemistry miss rules out the measured endpoint only. The new high-margin GPU base and the requested device-wide zero reading remain unverified because a different compute process occupied the device.',''])
    markdown=markdown.replace(point,'\n'.join(content)+'\n'+point)
    markdown=markdown.replace('The script confirms mixed rank and active low masks after each change.','The corrected script confirms mixed rank and active low masks after each change.')
    Path('RESULTS.md').write_text(markdown,encoding='utf8')
if __name__=='__main__':enrich()




