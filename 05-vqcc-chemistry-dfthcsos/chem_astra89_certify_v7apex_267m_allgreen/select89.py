# SPDX-License-Identifier: Apache-2.0
"""Merge the finite searches by complete, verified circuit cost per loader."""
import hashlib,json,sys
from pathlib import Path
log=Path("verify_logs")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):Path(p).write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n","utf8",newline="\n")
def read(p):return json.loads(Path(p).read_bytes())
def rows(p):
    for line in p.read_text("utf8").splitlines():yield json.loads(line)
def merge(tag):
    choices=[[] for i in range(15)]
    for name in ['leaders','followers','cache','extra']:
        p=log/f"{name}_{tag}.jsonl"
        if not p.exists():continue
        for line in rows(p):
            k=line["k"];assert tag==line["tag"]
            for row in line.get('rows',[line]):
                if 'ccx' not in row:continue
                v=row["proof"]
                assert v['ccx']==row['ccx']==row['stats']['ccx'] and v['sha256']==row['sha256']
                assert v['nq']<=128 and v['max_id']<699050 and v['z_pow']==0
                pars=dict(k=k,m=line.get("m",30),ccx=v["ccx"],opts=row['opts'],sha256=row["sha256"],ops=v["ops"])
                if "locks" in row["stats"]:pars["hop"]=row["stats"]["locks"]
                choices[k].append(pars)
    print(tag,[(k,len(c),min([v['ccx'] for v in c],default=None)) for k,c in enumerate(choices)])
    if not all(choices):return None
    best=[min(c,key=lambda v:(v['ccx'],v['ops'])) for c in choices]
    inp=Path("inputs")/tag
    chem=read(inp.with_suffix(".official.json"))
    assert chem["archive_sha256"]==sha(inp.with_suffix(".npz")) and chem["gate"]
    assert chem["mixed_at_M16"]==[0]*5
    assert [r["m"] for r in best]==read(inp.with_suffix(".widths.json"))["post_sign_m16"]
    cc=sum(a["ccx"] for a in best);lam=chem["post_sign"]["lambda_eff"]
    score=lam*(6439+2*cc)*405
    print(tag,cc,score)
    return dict(tag=tag,circuits=best,successful_trials=[len(c) for c in choices],ccx=cc,modeled_score=score,
                prior_ccx={'A':3870,'B':3892}[tag],prior_chemistry=chem['post_sign'],post_sign_sha256=chem['post_sha256'],
                input_sha256=chem["archive_sha256"],shot_certified_here=False,checked_transitions=44190)
if __name__=="__main__":
    data={t:merge(t) for t in 'AB'}
    if '--freeze' in sys.argv:
        assert data["B"]["modeled_score"]<data["A"]["modeled_score"] and data["B"]["ccx"]<=3870
        save(log/'selection.json',dict(candidates=data,selected="B",criterion="Minimum modeled score across bidirectionally checked loaders, prior post-sign chemistry"))
        save('src/schedules.json',{t:v['circuits'] for t,v in data.items()})

