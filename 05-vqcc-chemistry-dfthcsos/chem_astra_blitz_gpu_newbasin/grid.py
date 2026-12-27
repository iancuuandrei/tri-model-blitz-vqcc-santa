# SPDX-License-Identifier: Apache-2.0
"""Sweep the untouched heuristic cost and exact Eckart-Young PSD rank bound."""
import csv,math,numpy as np
from dfthcsos.verify import heuristic_costs
from itertools import product
d=np.load("reference.npz")['d']
with open('grid.csv','w',newline='') as out:
    x=csv.writer(out)
    x.writerow('R B C brot J A K Q T rank_floor_mHa continuous_not_ruled_out max_lambda_3200_pass max_CCX_46_862_pass'.split())
    count=0
    skip=0
    for R,B,C,b in product(range(7,11),range(95,146),range(32,55),[6,7,8]):
        h=heuristic_costs(76,R,B,C,b)
        err=float(np.linalg.norm(d[R*C:]))
        A=76+R*B
        for J in range(3,7):
            Q=h['persistent_qubits']+J*b+max(h['temporary_qubits'],128-(A-1).bit_length()-J*b)
            T=h['toffoli']
            x.writerow([R,B,C,b,J,A,math.ceil(75/J),Q,T,err*1000,int(err<=.02),225e6/(Q*(T+6400)),math.ceil(.5*(225e6/(Q*46.862)-T))-1])
            count+=1
            skip+=err>.020
print(count,'rows',int(skip),'excluded by PSD rank alone')

