"""Official SpinFreeData_V1 heuristic + ordinary unary-QROM ANGLES cost, to rank candidate shapes (context only)."""
import sys, math
sys.dont_write_bytecode=True
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def cost(R,B,C,brot=12,J=8):
    m=SpinFreeData_V1(R=R,B=B,C=C,N=76,chi=10,beta=brot); o,i=m.outer_state_prep_qubit_cost(),m.inner_state_prep_qubit_cost()
    A=76+R*B; n=(A-1).bit_length(); K=-(-75//J)
    Tang=2*K*(A-2); Th=m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
    Q=o["persistent"]+i["persistent"]+J*brot+max(o["temporary"],i["temporary"],n-1)
    return dict(T=Tang+Th,Tang=Tang,Tin=m.inner_state_prep(),Tout=m.outer_state_prep(),Q=Q,TQ=(Tang+Th)*Q,capok=n+J*brot+n-1<=128)
if __name__=="__main__":
    b=cost(65,60,60); print("baseline",b)
    for s in [(1,436,300),(1,540,320),(1,600,400),(1,948,330),(1,948,480),(1,948,948),(2,474,474),(2,474,240),(3,316,316),(3,316,160),(4,237,237),(4,237,120),(6,158,158),(8,118,118),(12,79,79),(16,59,59),(8,240,120),(16,120,60),(16,120,120),(24,80,40),(32,60,30),(32,60,60),(40,49,25),(32,28,18),(18,50,18)]:
        c=min((cost(*s,brot=12,J=J) for J in range(4,10) if cost(*s,brot=12,J=J)["capok"]),key=lambda d:d["TQ"])
        print(s,"RB",s[0]*s[1],"RBC",s[0]*s[1]*s[2],{k:c[k] for k in("T","Tang","Tin","Tout","Q")},"TQ gain x%.2f"%(b["TQ"]/c["TQ"]),"=> break-even lambda_eff %.1f"%(49.30*b["TQ"]/c["TQ"]))
