"""Detailed GPU allocation and arithmetic model. No device calls."""
from chemdata import *
Mi=2**20
D=2944;U=1152;L=432;R=26;B=128;C=48;V=U*80+R*B*C
chunks={
 'M and anchor FP64':2*8*D*D,
 'FP32 anchor,trial,product':3*4*D*D,
 'FP64 check E':8*D*D,
 'unique Z/dZ/adjoint FP32':3*4*U*D,
 'physical gathered Z/dZ/adjoint FP32':3*4*R*B*D,
 'roots, differences and adjoints 6 FP32 + 2 FP64':(6*4+2*8)*L*D,
 'QR and unique support FP64':8*(R*B+U)*D,
 'unique span 4 FP64':4*8*U*U,
 'K,Gram,bases,spectral scratch FP64':12*8*R*B*B,
 '15 curvature pairs and 16 FP32 state vectors':46*4*V,
 'mixed discrete tile and 16 finalists':6*4*96*4*D+8*8*16*4*D,
 'indices, word state, tree, tangent, reductions':64*Mi,
 'cuBLAS, cuSolver fixed workspace cap':192*Mi,
 'graph/pool allowance':256*Mi,
 'context/other provisional allowance':512*Mi}
sizes={k:v/Mi for k,v in chunks.items()}
assert sum(sizes.values())<=2048
# Matrix FLOP model includes factor-difference products.
d=2926;r=416;b=127
base=4*r*d*d+6*r*b*d
extra=2*r*b*d
anchor=2*r*d*d+2*r*b*d
times=[]
for sp,dp,other in [(4.,.15,1.5),(2.5,.1,2.5),(1.6,.06,4.)]:
    t=(base+extra)/1.e9/sp+20*anchor/1.e12/dp+other
    times.append(dict(fp32=sp,fp64=dp,other=other,s_per_1k=t,main_20k=t*20,short_grid=t*8,
                      long_grid=t*32,one_extra_grid=t*8))
out=dict(bytes=chunks,MiB=sizes,total=sum(chunks.values()),total_MiB=sum(sizes.values()),
         reserve_MiB=2048-sum(sizes.values()),main_flops=base+extra,anchor_flops=anchor,scenarios=times,
         ceiling=(46.92**2/3.91491-559.1324731485038))
save('r2_resources.json',out);print(out)
