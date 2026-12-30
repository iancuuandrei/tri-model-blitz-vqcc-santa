"""Price all legal activation points with the same four-bit table.
Costs are exact emitted gate expectations. Only the selected cut and
the delayed reference are exported. No new LP or angle change.
"""
import packed as p
from packed import ROOT,create,Packing,model,json
import build as b

def item(point):
    c,_,_,_,d=create(point is not None,Packing(point or -7))
    exp=c.toffolis_exp()
    assert exp==sum(a+b for _,_,_,a,b in d['stages'])
    code=next(row for row in d['stages'] if row[0]=='DIV2_LOCAL_CODE')
    div=sum(row[3]+row[4] for row in d['stages'] if row[0] in ('DIV2_LINEAR','DIV2_SUFFIX'))
    return dict(point=point,remaining=9+point if point is not None else 0,
        live_before=code[1],code_fwd=code[3],code_rev=code[4],
        division=div,other=exp-div-code[3]-code[4],
        total=exp,extra=exp-1297.5,expected_score=(exp+model['fit']['charge'])*36)

def counters(point):
    # Cost attribution using the original register allocation. Suppressing
    # a group is for accounting only. These traces are NOT valid circuits.
    baseline=read_cost('packed'+str(-point))
    normal_load=p.load;normal_erase=p.erase;normal_except=p.exception
    p.load=b.load=lambda *a,**kw:None
    import erase
    p.erase=erase.erase=lambda *a,**kw:None
    try:
        base=item(point)['total']
        p.exception=lambda *a,**kw:None
        rest=item(point)['total']
    finally:
        p.load=b.load=normal_load;p.erase=erase.erase=normal_erase;p.exception=normal_except
    out=dict(table_operations=baseline-base,exception_arithmetic=base-rest,
             other_net_arithmetic=rest-1297.5)
    assert sum(out.values())==baseline-1297.5
    return out

def read_cost(name):return json.loads((ROOT/name/'cost.json').read_text())['expected']
if __name__=='__main__':
    items=[]
    for point in [-3,-4,-5,-6,-7,-8,None]:
        r=item(point);items.append(r);print(r,flush=True)
    assert items[-3]['total']==read_cost('packed7') and items[-1]['total']==read_cost('packed_late')
    assert items[-2]['total']==read_cost('packed8')
    doc=dict(points=items,packed7_attribution=counters(-7),packed8_attribution=counters(-8))
    print(doc['packed8_attribution'])
    (ROOT/'placements.json').write_text(json.dumps(doc,indent=2)+'\n')
