# SPDX-License-Identifier: Apache-2.0
"""Attribute every paid call to the innermost active walk level and line."""
from collections import Counter
import csv,json,re,sys
from pathlib import Path
src=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
load=lambda p:json.loads((src/p).read_text())
names={1196:"first_ratio",1199:"deflate_C",1256:"restore_C",1208:"lower_div",1206:"second_reentry",
       1212:"cross",1245:"cross",1213:"separate_E",1244:"separate_E",1217:"polarized_EY",1235:"polarized_EY",
       1222:"scalar_Y",1241:"scalar_Y",1224:"scalar_E",1238:"scalar_E",1249:"lower_restore",1251:"second_return",
       1260:"first_return",1309:"upper",1190:"upper_fused",1193:"upper"}
for line in [1274,1277,1278,1288,1290,1291,1299]:names[line]="upper_fused"
stages="converter","converter_return"
raw=Counter()
tot=Counter()
by={(s,i):Counter() for s in stages for i in range(8)}
for row in load("stack/calls.json"):
    s=row["stage"]
    if s not in stages:continue
    cost=row["static_T"]
    raw[s]+=cost
    lines=[int(x)for x in re.findall(r":(\d+)/fwalk_unified",row["path"])]
    if not lines:tot[s,"outside_walk"]+=cost;continue
    assert lines[:-1]==[1228]*(len(lines)-1)
    if lines[-1]==1166:
        assert len(lines)==9
        tot[s,"centre"]+=cost;continue
    key=names[lines[-1]]
    by[s,len(lines)-1][key]+=cost
    tot[s,"levels"]+=cost
assert list(map(raw.get,stages))==[42194,47038]
rows=[]
for s in stages:
    assert raw[s]==sum(tot[s,k]for k in ["outside_walk","levels","centre"])
    for j in load("receipts/panels63.json")["levels"]:
        i=j["i"];c=by[s,i]
        assert c["cross"]==j["cross"] and c["polarized_EY"]==j["polar"]
        assert c["deflate_C"]==c["restore_C"]==j["first"]
        assert c["separate_E"]==j["upper_e"]
        assert c["scalar_E"]+c["scalar_Y"]+c["polarized_EY"]==j["multiple"]
        rows.append(dict(direction=s,i=i,n=j["degree"],delta=j["delta"],**{k:c[k]for k in sorted(set(names.values()))},total=sum(c.values())))
with (src/"receipts/walk63.csv").open("w",newline="")as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
sums={k:sum(r[k]for r in rows) for k in list(rows[0])[4:]}
sums["scalar_total"]=sum(sums[k] for k in ("deflate_C","restore_C","separate_E","scalar_E","scalar_Y"))
assert sums["scalar_total"]==21336
assert sums["cross"]==13200 and sums["polarized_EY"]==11040
sums["locator_as_separate_products"]=sum((2*(r["n"]-1)+2*(r["n"]-2)*(r["n"]!=3))*42 for r in rows)
assert sums["locator_as_separate_products"]==22680
stage={s:dict(raw=raw[s],**{k:v for (t,k),v in tot.items() if s==t}) for s in stages}
report=dict(stage=stage,sums=sums,source_lines=names,static_lowered=dict(converter=41921,converter_return=47038),
    caveat="Inclusive raw walk pricing. Separate-product locator replaces a shared polarized E channel with a standalone one, so cannot be added to the measured walk. 273 T decrease outside the raw stage total during lowering.")
print(report)
(src/"receipts/walk63.json").write_text(json.dumps(report,indent=2))
