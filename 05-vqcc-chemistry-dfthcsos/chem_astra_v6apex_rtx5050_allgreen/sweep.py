# SPDX-License-Identifier: Apache-2.0
from resources import costs,HERE,csv_file,math
from readback import digest
L=46.935
def row(r,b,c):
    v=costs((r,b,c),L)
    m=v['by_J'][0]
    A=76+r*b
    H8=(A-1+7)//8; H16=(A-1+15)//16
    Q=m['Q'];T=m['T_without_loaders']
    out=dict(R=r,B=b,C=c,A=A,Xo=r*c+76,H8=H8,H16=H16,Q=Q,T_out=m['T_outer'],T_in=m['T_inner'],T_giv=m['T_givens'],T_nl=T,lam=L)
    for target in [250,243.73,238]:
        out[f'budget_{target}']=math.ceil((target*1e6/(L*Q)-T)/2)-1
    cc=4086+15*(H8-184)
    out.update(CCX_38=cc,proj_38=L*Q*(T+2*cc))
    for k in (6,8,10,12,14):
        for price in (185,195,205):
            # Reject an implicit saving of 75 when reducing A. Use the actual #61 mean minus bank savings.
            count=cc-k*(270+H8-184-price)
            out[f'ccx_{k}_{price}']=count
            out[f'proj_{k}_{price}']=L*Q*(T+2*count)
            out[f'proj_scaled_{k}_{price}']=L*Q*(T+2*(count+k*(H16-92)))
    out.update(model=v['model_sha256'],verifier=v['verify_sha256'])
    return out
if __name__=='__main__':
    rows=[row(r,b,c) for r,b,lo,hi in [(9,127,50,62),(10,127,45,54),(11,127,37,46),(12,111,44,52)] for c in range(lo,hi+1)]
    csv_file(HERE/'shapes.csv',rows)
    for z in rows:
        print(*(z[k] for k in ['R','B','C','A','Xo','Q','T_nl','budget_250']),*(round(z['proj_'+k]/1e6,2) for k in ['38','8_185','12_185','12_195','scaled_12_185']))
