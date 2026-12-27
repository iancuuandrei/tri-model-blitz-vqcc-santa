"""Cost-only counterfactual. This script never emits a circuit or calls a verifier."""
import json,os
from build_v3 import ROOT,K,apply_c1_patches,programs,st_end_m7_q36_v3,st_main_m7_q36_v3
def main():
    apply_c1_patches()
    ns=programs(ROOT/'nets36')
    z={n:dict(inputs=p['inputs'],gates=[],outputs=[[]]) for n,p in ns.items()}
    for n,p in z.items():p['_nin']=len(p['inputs'])
    arr=[]
    for keep in ['0','1']:
        os.environ['KEEP_Y6']=keep
        c=K.Circ(n_fixed=30);c.cap=36;c.narrow=True;c.blocks={}
        s=list(range(7,10));v=list(range(7));u=list(range(10,30))
        c.tag('MAIN')
        fld=st_main_m7_q36_v3(c,u,v,s,z)
        mm=c.toffolis_exp()+c.toffolis_exp(K.Circ.mirror_blocks(c.ops,c.blocks))
        mark=len(c.ops)
        st_end_m7_q36_v3(c,fld,v,s,[1]*32,z,use_32r=True,astra_comp=True)
        end=c.toffolis_exp(c.ops[mark:])
        for F,fe in ((4,714.5),(5,741.0)):
            arr.append(dict(F1=F,keep_y6=int(keep),frontend=fe,main_skeleton=mm,end_skeleton=end,
                            subtotal=fe+mm+end,remaining_to_1300=1300-fe-mm-end))
    doc=dict(scope='Accounting only. Frontend without flag folding. MAIN/END Boolean program bodies and all of H1 assigned zero. Residual gadget scaffolding retained. These rows do not implement an inverse square root or bound all possible architectures.',rows=arr)
    print(json.dumps(doc,indent=2))
    (ROOT/'evidence').mkdir(exist_ok=True)
    (ROOT/'evidence/fixed_cost.json').write_text(json.dumps(doc,indent=2))
if __name__=='__main__':main()
