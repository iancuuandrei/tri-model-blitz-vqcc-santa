# SPDX-License-Identifier: Apache-2.0
from strike147 import *
def existing(tag):
    return Path('exports/'+tag+'.npz'),json.loads(Path('receipts/'+tag+'.wave.json').read_text())
def bank(p,v,key):
    folder=Path('bank/layout/'+key+'_'+v)
    cfg=json.loads((folder/'config.json').read_text());src=folder/'projected.npz'
    assert sha(src)==cfg['initial'] and sha(Path('exports/order'+v+'.npz'))==cfg['source']
    layout={}
    for ch in cfg['chains']:
        for j in range(ch['start']+1,ch['stop']):
            m=ch['mode']
            layout[j]=('coset',16,12) if m=='omega' else ('trellis',m,15)
    assert min(layout)>=4
    tag=key+'_'+v
    return refit(p,tag,src,load(src)[0],layout,dict(mode='bank',design=key),steps=25 if len(layout)<9 else 16,iters=160 if len(layout)<9 else 90)
def chain(p,v):
    out,row=bank(p,v,'B14')
    last=14
    if row['best']['passed']:last=13
    for j in range(last,3,-1):
        if j==14:src=prep147(p,v);layout={}
        else:src=out;layout={int(k):tuple(z) for k,z in row['layout'].items()}
        tag='R'+v+'b'+str(j)
        stop=Path('receipts/'+tag+'.choice.json')
        if stop.exists():
            winner=json.loads(stop.read_text())['pass_tag']
            if not winner:break
            out,row=existing(winner)
            continue
        specs=[('coset',16,L) for L in (12,13,14)]+[('trellis',m,15) for m in (22,20,18,16)]
        opts=scan(p,src,layout,j,specs)
        def risk(pair):
            m=pair[1]['metrics']
            return m['e2_mHa']**2+.018*max(0,m['e1_mHa']**2-380)
        def priceopt(pair):
            m=pair[1]['spec']
            return project147(1473,{j:m},47)['ccx'][j]
        opts.sort(key=lambda pair:risk(pair))
        save('receipts/'+tag+'.screen.json',[i for x,i in opts])
        preferred=min(opts,key=lambda pair:priceopt(pair)+max(0,risk(pair)-390)*1.5)
        trials=[preferred]+[z for z in opts if z[1]['spec']!=preferred[1]['spec']]
        passingrows=[]
        for ix,(q,info) in enumerate(trials):
            spec=tuple(info['spec']);label=tag+'m'+str(spec[1])+'L'+str(spec[2])
            if ix>0 and risk((q,info))>max(540,risk(opts[0])+45):continue
            if passingrows and priceopt((q,info))>=min(rr['projection']['ccx'][j] for _,rr in passingrows):continue
            if j<14:assert np.array_equal(q[:,j*5:],load(src)[0][:,j*5:])
            candidate,r=refit(p,label,src,q,{**layout,j:spec},info,steps=23,iters=125)
            if r['best']['passed']:passingrows.append((candidate,r))
            if ix>=2 or (passingrows and ix>=1):break
        if not passingrows:
            save(stop,dict(pass_tag=None));break
        out,row=min(passingrows,key=lambda pair:pair[1]['projection']['score'])
        save(stop,dict(pass_tag=out.stem))
def run(p,name):
    v=name[-2:]
    if name.startswith('chain'):return chain(p,v)
    if name.startswith('hybrid'):
        key='H135' if v=='35' else 'H4full37'
        src=Path('inputs/'+key+'.npz')
        layout=layout144(key)
        j=3 if key=='H135' else 2
        if j<3:return
        x,info=scan(p,src,layout,j,[('trellis',22,15)])[0]
        return refit(p,name,src,x,{**layout,j:('trellis',22,15)},info)
    return bank(p,v,name[:-2])
