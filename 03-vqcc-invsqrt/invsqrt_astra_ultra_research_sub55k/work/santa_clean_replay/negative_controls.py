# SPDX-License-Identifier: Apache-2.0
"""Negative controls on synthetic fixtures and a disposable copy of a CSV.
All originals and the lab stay unmodified."""
from independent import *
import subprocess,os,contextlib,io
sys.path.insert(0,str(LAB))
from cone_audit import check,read
import witness,pilot
from crosscheck import run as historical
def run():
    toy=witness.tiny([2],[2])
    checks={}
    for bad in [{},'']:
        try:check(toy,bad)
        except Exception as e:checks['bad_type_'+type(bad).__name__]=type(e).__name__
        else:checks['bad_type_'+type(bad).__name__]='accepted'
    g=witness.join();checks['computed_common_helpers']=sorted(g)
    checks['common_costs']={h:len(r) for h,r in g.items()}
    for h in g:assert len(check(witness.tiny(sorted(witness.S),witness.T),witness.emit(g[h])))==3
    # Deliberately omit the only numeric row of an excluded family.
    simple={'test':{'program':'[]'}}
    selected=pilot.select(simple,{'test':'shared'},puzzles={'other':toy})
    checks['missing_puzzle_outside_two_families_accepted']=selected==[]
    # A true file-level divergence: a well-formed alternate header order.
    # Python's DictReader identifies fields by name, the Rust referee enforces the header.
    tmp=ROOT/'temporary_flipped_header.csv'
    with open(tmp,'x',encoding='utf-8',newline='')as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['program','id'])
        for r in get(IN['B']):out.writerow([r['program'],r['id']])
    try:
        p=keyed(DATA);rows=read(tmp)
        for i,r in rows.items():check(p[i],json.loads(r['program']))
        checks['flipped_header_checked_rows']=len(rows)
        r=subprocess.run([str(P/'target/release/elf-calc.exe'),'verify','--input',str(DATA),'--submission',str(tmp)],
                     cwd=ROOT,env={**os.environ,'RAYON_NUM_THREADS':'1'},capture_output=True,encoding='utf-8')
        checks['rust_referee']={'exit':r.returncode,'message':(r.stderr+r.stdout).strip()[:250]}
        assert r.returncode and 'expected id,program header' in r.stderr
    finally:tmp.unlink()
    # Change one reported numeric column in an isolated historical table.
    # Its ids and lengths are unchanged. A length-only cross-check cannot detect it.
    ana=P/'sota_strike/santa_astra_ultra_research_118k/results/anatomy.csv'
    r=get(ana)
    u=next(v for v in r if v['family']=='independent')
    u['B_private']=str(int(u['B_private'])+1)
    tmp=ROOT/'temporary_metric_control.csv';assert not tmp.exists()
    write_csv(tmp.name,r)
    try:
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):historical(REPLAY/'cones_B.csv',tmp)
        checks['single_changed_B_private_accepted']=True
    finally:tmp.unlink()
    checks['peak_bytes']=check_rss();print(checks)
    (ROOT/'negative_controls.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':run()
