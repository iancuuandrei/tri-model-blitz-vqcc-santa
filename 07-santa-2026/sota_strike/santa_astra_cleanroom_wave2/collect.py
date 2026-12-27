from admit import *
def archive():
    subprocess.run([sys.executable,'-B','audit.py','siblings'],check=True)
    records=json.loads(Path('siblings.json').read_text())
    out=Path('donors');out.mkdir(exist_ok=True)
    for folder,ll in records.items():
        for a in ll:
            if not (a.get('zero_overlap') and a.get('newer') and a.get('verified') and a.get('strict_wins')):continue
            f=Path(a['file']);h=a['sha256']
            if w.parent/folder not in f.resolve().parents:continue
            is_clean=f.name.startswith(('cleanroom_','submission_cleanroom_','submission_remat_test','submission_steiner_polished','submission_clean_'))
            if folder=='santa_neon_egraph_steiner' and f.name.startswith('submission_egraph_steiner.csv'):is_clean=True
            if folder=='santa_neon_egraph_steiner' and f.parent.name=='wave2' and f.name.startswith(('wave2_','probe_rescued','submission_wave2_')):is_clean=True
            if folder=='santa_neon_cleanroom_grandmaster' and f.name.startswith(('seed_merged_','bench_cva_','bench_gm','submission_cva_','submission_neon_cleanroom_')):is_clean=True
            if folder=='santa_neon_forensic_pt_lll' and f.name=='submission_forensic_pt.csv':
                # This path previously held an inadmissible submission. Only the
                # replacement reported in FORENSIC_118K_REPORT.md qualifies.
                is_clean=h=='54bf739e198f52743d4bf39cc82c38def220c49b4dd174f66f628627910bda08' and a['operations']==138477
            if folder=='santa_neon_cleanroom_grandmaster' and f.name.startswith(('seed_','bench_','submission_cleanroom','submission_neon_')):is_clean=True
            if folder=='santa_neon_new_lineage_hub':
                is_clean=f.name=='submission_clean_new_lineage.csv' and (f.parent/'build_verified_warm.py').is_file()
            if folder=='santa_neon_forensic_pt_lll' and f.parent.name=='wave4' and f.name.startswith(('wave4','smoke_gcg','smoke_hw')):is_clean=True
            if not is_clean:continue
            name=out/h
            if name.with_suffix('.json').exists() or sha(f)!=h:continue
            q=programs(f)
            if sha(f)!=h:continue
            assert not any(digest(t) in excluded for t in q.values())
            wins=[i for i in rank if len(q[i])<len(seed[i])]
            for i in wins:replay(i,q[i])
            with name.with_suffix('.raw').open('w',newline='\n') as fp:
                for i in wins:
                    print('R',i,len(seed[i]),len(q[i]),file=fp)
                    for ins in q[i]:print(*ins,file=fp)
            a['raw_sha256']=sha(name.with_suffix('.raw'))
            a['program_sha256']={i:digest(q[i]) for i in wins}
            name.with_suffix('.json').write_text(json.dumps(a,indent=2)+'\n')
            print('admissible',f.name,len(wins),a['potential_savings'],flush=True)
    return sorted(out.glob('*.raw'))
if __name__=='__main__':merge(archive())
