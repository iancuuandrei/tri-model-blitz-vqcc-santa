# SPDX-License-Identifier: Apache-2.0
"""Single-pass ranking of coupled arithmetic screens."""
from common import *
def read(code):
    f=BASE/f'receipts/wgrid{code}.csv'
    a=np.loadtxt(f,delimiter=',',dtype=I,skiprows=1)
    assert a.shape==(1024*128,12) and a[0,4:10].sum()==0
    return a
def key(c):return str(c)
def go(code='00'):
    a=read(code)
    print('perfect projected',np.sum((a[:,4]==0)&(a[:,9]==0)),'perfect realized',int(np.sum((a[:,6]==0)&(a[:,9]==0))))
    g=a[:,2]+a[:,3]
    rows={};winners=[]
    for n in range(18):
        grid=a[g==n]
        idx=np.lexsort((grid[:,6],grid[:,5],grid[:,4],grid[:,9]>0))
        v=grid[idx]
        print(n,len(v),v[0,:10].tolist(),int(v[0,10]),flush=True)
        rows[n]=v[:15].tolist();winners.append(v[0].tolist())
    write('wgrid'+code,dict(variants=len(a),N=N,perfect_optimistic=int(np.sum((a[:,4]==0)&(a[:,9]==0))),
            labels=['DIV1','DIV2','n1','n2','bad','lim40','old_selector','large','early','invalid','worst_flagged_margin','at'],
            best=winners,top=rows,csv_sha256=sha(BASE/f'receipts/wgrid{code}.csv')))
if __name__=='__main__':go(*sys.argv[1:])
