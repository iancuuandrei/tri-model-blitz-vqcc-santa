"""Allocation and runtime arithmetic only. No driver queries. One training process, no parallel candidates."""
from chemdata import *
d=2944;u=1152;l=480;r=26;b=128;c=48;n=80;k=96*4
x=u*n+r*b*c
# Arena chunks sized for any one candidate. Padded symmetric matrices are zero outside the true dimensions.
chunks={
 'M,Eanchor,Echeck float64':3*8*d*d,
 'Eanchor32,Cdelta,Etrial float32':3*4*d*d,
 'U-projectors,adjoints,dZ float32':3*4*u*d,
 'gathered Z,dZ,GZ float32':3*4*r*b*d,
 'Y0,Y,dY,H,Ygrad,PCG float32':6*4*l*d,
 'Y0,Ycheck float64':2*8*l*d,
 'Zunique,Q_group_all float64':8*(u+r*b)*d,
 'Z gram and four unique preconditioner matrices float64':5*8*u*u,
 'Gram-block,QR,projection,eigen work arrays float64':10*8*r*b*b,
 'L-BFGS 12 pairs and 12 vectors float32':36*4*x,
 'GC and history scalars,metrics,tree,IDs':32*2**20,
 'GN buffers, eight directions and parameters float32':8*4*x,
 'candidate tile 96,4 occurrences, six matrices float32':6*4*k*d,
 'candidate FP64 exact small batch 16x4, eight matrices':8*8*16*4*d,
 'small products and code masks':32*2**20,
 'library scratch policy':320*2**20,
 'graph/pool allowance':512*2**20}
tot=sum(chunks.values());assert tot<4.5*2**30
p=2926;L=416
flops=4*L*p*p+6*L*p*127
fp64=2*L*p*p
base=4*l*d*d+6*l*d*b
refs={'cone':37.74*1000/7600,'signed':135.1*1000/18500,'periodic':148.7*1000/(99*209),'wave10_periodic':217.1*1000/(90*201)}
price=[]
for rate32,rate64,extra in [(4.,.15,1.5),(2.5,.1,2.5),(1.6,.06,4.0)]:
    # additional time in seconds per 1,000 calls for vector work, graph and transfer overhead
    price.append(dict(fp32_TFLOPs=rate32,fp64_TFLOPs=rate64,other=extra,
             seconds_1000=flops/1.e9/rate32+16*fp64/1.e12/rate64+extra))
out=dict(bytes=chunks,total_bytes=tot,MiB=tot/2**20,headroom_MiB=4608-tot/2**20,
         true_main_flops=flops,anchor_flops=fp64,padded_all_max_flops=base,
         archived_seconds_per_1000=refs,what_if=price)
print(out);save('resources.json',out)
