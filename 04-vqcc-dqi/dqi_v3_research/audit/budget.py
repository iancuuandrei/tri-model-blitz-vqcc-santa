# SPDX-License-Identifier: Apache-2.0
"""Disjoint #76 source buckets and a deliberately optimistic screen of one S3 schedule."""
import csv, io, json, os, re, zipfile
from pathlib import Path
from collections import Counter
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'audit'
BASE=ROOT.parent/'dqi_astra76_grandfusion_q889'
with zipfile.ZipFile(BASE/'evidence.zip') as z:
    get=lambda name:json.loads(z.read('isolated/stack/'+name+'.json'))
    calls=get("calls"); stage=get('stages'); scan=get('scan_fusion_calls')
    ct=get("fusion_counts"); assert ct['outer2x2_centre']==16
    assert get("jet")["savings"]["converter"]==273
    assert scan['live_qubits']==865 and scan['physical_words']==[36,35]

def count(stage,pattern):
    return sum(c['static_T'] for c in calls if c['stage']==stage and pattern in c['path'])
def level(line,depth=0):
    return sum(c['static_T'] for c in calls if c['path'].count('/fwalk_unified')==depth+1 and f':{line}/fwalk_unified' in c['path'])
def selected():
    out=[]
    for i in range(8):
        f=level(1245,i); r=level(1212,i)
        assert f==r
        c=level(1199,i)+level(1256,i)
        e=sum(level(j,i) for j in (1213,1224,1238,1244))
        payload=level(1222,i)+level(1241,i)
        triple=level(1217,i)+level(1235,i)
        assert c==4*42*(16-2*i)
        assert e==42*(0 if i==7 else (15-2*i)*(2 if i<4 else 4))
        assert payload==(0 if i<4 else 4*42*(15-2*i))
        assert triple==(2*(95*(15-2*i)+240) if i<4 else 0)
        out.append(dict(level=i,n=17-2*i,scalar_c=c,scalar_e=e,scalar_payload=payload,
                        three_rows=triple,cross_one_way=f,cross_pair=f+r))
    return out
levels=selected()
assert sum(r['cross_pair'] for r in levels)==13200
assert sum(r['scalar_c']+r['scalar_e']+r['scalar_payload'] for r in levels)==21336
assert sum(r['three_rows'] for r in levels)==11040
with (OUT/'levels.csv').open('w',newline='') as h:
    writer=csv.DictWriter(h,fieldnames=levels[0].keys());writer.writeheader();writer.writerows(levels)
f='converter';r='converter_return'
assert count(f,':1339/final_cells_fused0')+count(f,':1333/final_cells_fused0')-273==2079
assert count(r,':1365/final_cells_fused0')==726
assert count(r,':1367/final_cells_fused0')==7*726
assert count(r,':1371/final_cells_fused0')==8*84
assert level(1190)==557 and level(1196)==289
assert count(f,':78/finish_map')==84 and count(r,':68/finish_map')==84
# All concessions here refer to disjoint calls. The budget assumes all unspecified work remains identical.
old=dict(top_cross=levels[0]["cross_pair"],
    fused0_forward=sum(level(i) for i in (1274,1277,1278,1288,1290,1291)),
    fused0_reverse=726+84,
    one_centre_level_both_directions=2*(154+84),
    first_reentry_557_replaced_by_289=557-289,
    border_shears=2*84,
    seven_jets_without_top_trace=7*((297-252)+84))
assert old['fused0_forward']==366 and sum(old.values())==5907
new=dict(rectangles_both_directions=2*7*11*33,top_h_update=2*154,top_w_update=2*84)
assert sum(old.values())-sum(new.values())==349
stages=[x for x in stage if x['stage'] in ('synthesis','synthesis_return','terminal','terminal_return','extract','extract_return','chien',f,r)]
assert len(stages)==9 and all(x['peak']==889 for x in stages)
result=dict(VERIFIED=dict(stages=stages,baseline_scoped_buckets=old,source_peak=889,entry_live=865,free=24,
     note="The 289 and 252 substitutions are allowances for a particular schedule, not measurements of a new candidate."),
    PROJECTED=dict(hypothesis="At each of seven suffix places, form all four GF24 products for J both ways via 11 GF16 places at 33 T each. Keep separate reduced suffix jets and old locator access.",
      costs_before_other_work=new,upper_saving_T_if_remaining_work_free=349,
      simultaneous_fresh_4x24_Q_if_preserving_input=865+96,
      limits="No claim about streamed contractions, reuse of products in low output, or different uncomputation. Conditional mean accounting requires untouched guards outside the changed block.",
      eligible=False))
(OUT/'budget.json').write_text(json.dumps(result,indent=2)+'\n')
print(old,new,result['PROJECTED'])

# Local joint contraction W=(m*g)X + kY at each of seven places.
# Test that the reachable frame coefficients affinely span all ten coordinates.
import sys
sys.path.insert(0,str(ROOT/'source76/stack/fixed_input/src/dqi_math'))
import model as F
def rank(columns):
    piv={}
    for col in columns:
        v=F.trim(col)
        while v:
            d=len(v)-1
            if d not in piv:
                piv[d]=F.pscale(v,F.inv(v[d]));break
            v=F.trim(F.padd(v,F.pscale(piv[d],v[d])))
    return len(piv)
m=[3092,0,1,0,1]
frames=[]
for gamma in (0,1,2):
    for a,b in ((0,0),(1,0),(0,1),(1,1)):
        g=F.padd([1],F.pmul([gamma,1],[a,0,b]))
        if not F.trim(F.pmod(g,[F.sqrt(3092),1,1])): continue
        for c,d in ((1,0),(0,1),(1,1)):
            k=F.padd(F.pmul(m,[gamma,1]),F.pmul([c,0,d],g))
            frames.append(g+k)
affine_rank=rank([F.padd(frame,frames[0]) for frame in frames])
assert affine_rank==10
# For fixed nonzero (g,k), at least one of X or Y is multiplied by a nonzero
# polynomial. On the full four-word space this is injective, so slice rank >=4.
# Kill nine linear controls out of r terms on that ten-dimensional side.
# At least four terms must survive. This applies to the explicit separable layer.
min_field=10-1+4
allowance=sum(old.values())+7*(252+726)
fused=2*7*(11*33+42*min_field)+2*(154+84)
assert (allowance,fused,fused-allowance)==(12753,13202,449)
result['VERIFIED']['local_W_slice_bound']={'generic_frame_affine_dimension':affine_rank,'min_slice_rank':4,'min_base_field_products':min_field}
result['PROJECTED']['full_local_contraction']={'scope':'separate full four-product blocks and independent full W contractions per place both ways, precombination by field-linear maps, at 42 T per field product; other gates free','optimistic_budget':allowance,'priced_floor_T':fused,'regression_T_at_least':fused-allowance}
(OUT/'budget.json').write_text(json.dumps(result,indent=2)+'\n')
print(result['PROJECTED']['full_local_contraction'])