"""Read back the proof receipts, site totals, patch anchors and local links, and index them."""
from r2_base import *
def main():
    report=ROOM/'ROUND2_CONSENSUS_ASTRA.md'
    t=report.read_text(encoding='utf8')
    links=re.findall(r'\]\(([^)]+)\)',t)
    for x in links:
        p=(ROOM/x).resolve()
        if p!=W/'index.json':assert p.exists(),(x,p)
    assert not re.search('P_A_RANGE|P_B_RANGE|ROOT_PARAGRAPH|BCENSUS|BRAW|EXRET',t)
    script_files=sorted(BASE.glob('r2_*.py'))+[BASE/'r2_min.cpp']
    for f in script_files+[W/'phase17_component.py']:
        if f.suffix=='.py':compile(f.read_text(encoding='utf8'),str(f),'exec')
    probes=[readjson(W/f'probe_{q}.json') for q in (889,900)]
    a,b=probes
    for m in probes:
        assert m['static']==sum(m['stage'].values()) and m['B']==97514
        assert m['Q']==max(s.get('peak',0)for s in m['allocation'])
        assert m['bindings']['core']['stream220']==32
        assert m['bindings']['wave3']['outer2x2_centre']==16
    assert a['Q']==889 and a['static']==326536 and a['census']=={'phase17':7}
    assert b['Q']==900 and b['static']==323445 and b['census']=={'phase17':22,'phase59':15,'phasepowers[1, 1]':15,'stream179':24,'stream173':8,'deferred57':107}
    prices=readjson(W/'prices.json');ledger=readjson(W/'ledger.json')
    assert ledger['service']['static']==88094 and ledger['lift']['static']==195344
    L=readcsv(W/'events.csv');n=readcsv(W/'nested.csv');p=readcsv(W/'placements.csv')
    assert len(L)==860 and len(n)==1440 and len(p)==185
    for st in ('converter','converter_return','synthesis','synthesis_return','terminal','terminal_return','extract','extract_return'):
        G=[x for x in L if x['stage']==st]
        assert all(x['end_T']==y['begin_T']for x,y in zip(G,G[1:]))
        for g in ('service','lift'):
            if not any(x['type']==g for x in G):continue
            val=ledger[st+'/'+g]
            assert sum(int(x['static_T'])for x in G if x['type']==g)==val['static']
            assert abs(sum(float(x['mean_T'])for x in G if x['type']==g)-val['mean'])<1e-8
    for m in prices['models'][:5]:
        assert abs(sum(m['stages'])-m['mean'])<1e-8
        assert format(m['scoreB'],'.6f') in t
        assert format(m['mean'],',.3f')in t
        assert abs(score(m['Q'],m['mean'])-m['scoreB'])<1e-8
        c=m['strict_savings']['304.332']
        assert score(m['Q'],m['mean']-c)<304.332<=score(m['Q'],m['mean']-c+1)
    assert sum(prices['raw'][1])==a['static'] and sum(prices['raw'][2])==b['static']
    assert readjson(W/'phase.json')['stats']['outer_gates']==59
    assert readjson(W/'root.json')['same_locator']['jet_inputs']==[[0,0],[0,452]]
    assert readjson(W/'split.json')['replay']['w35_flags_from_zero']['wrong']==17
    assert readjson(W/'min.json')['hits']==0
    assert readjson(W/'rank.json')['neon']['formal']['excluded']
    assert readjson(W/'scan.json')['wide']['checks']==420
    assert readjson(W/'wide.json')['width']['stream179']==35
    rss={f.name:readjson(f)['peak_rss_bytes'] for f in W.glob('r2_*.rss.json')if f.stem!='r2_check.rss'}
    assert len(rss)==11 and max(rss.values())<200000000
    artifacts=[f for f in sorted(W.iterdir())if f.is_file()and f.name not in ('index.json','r2_check.rss.json','source_meter.rss.json')]
    inputs=[ZIP,EVID,P49,S53/'leaf.diff',S53/'wide.csv',S51/'check_split_and_ag.py',
        ROOM/'scripts_neon/f5_split_ring_gf12x12_breakthrough.py',ROOM/'ROUND1_NEON.md',ROOM/'ROUND1_FABLE.md',
        S51/'BREAKTHROUGH_DOSSIER.md',S53/'COMPILER_ARCHITECTURE_DOSSIER.md']
    dump('index.json',dict(status='PASS_SOURCE_AND_COMPONENTS_ONLY',input_digests=digest_files(inputs),
              scripts=digest_files(script_files),round2=digest_files(artifacts),report=sha(report),
              peaks_bytes=rss,max_peak_bytes=max(rss.values()),local_links=len(links)))
    print('PASS',len(links),'links,',len(artifacts),'receipts, peak',max(rss.values()),'report',sha(report))
if __name__=='__main__':main()
