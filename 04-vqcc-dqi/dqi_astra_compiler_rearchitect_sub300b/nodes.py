# SPDX-License-Identifier: Apache-2.0
"""Partition the released operations by stage, T block, and phase interface."""
import csv,json,itertools
from array import array
from bind import dump
from collections import Counter
def run():
    t=array('i');names=[];gates=array('b')
    with open('gates.csv')as f:
        for r in csv.DictReader(f):
            t.append(int(r['op']));gates.append(int(r['t']))
    n=len(t)
    meta=['lowered']*n
    for r in csv.DictReader(open('paths.csv')):
        i,j=int(r['release_first']),int(r['release_last'])
        if i<0 or j<0:continue
        name=r['path'].split(' > ')[-1].split('/')[-1]
        meta[i:j+1]=[name+'_'+r['path_id']]*(j-i+1)
    for r in csv.DictReader(open('algebra.csv')):
        i,j=int(r['start']),int(r['end'])
        if i<0:continue
        meta[i:j+1]=[r['kind']+'_'+r['id']]*(j+1-i)
    for i in range(7):
        a=129502+297*i
        for k in range(3):meta[a+99*k:a+99*(k+1)]=[f'jet{i+1}_L24_{k}']*99
    for k in range(3):meta[61683+42*k:61683+42*(k+1)]=[f'border_K12_{k}']*42
    owner=['']*n;views=['']*n
    for r in csv.DictReader(open('sites.csv')):
        a,j=int(r['t0']),int(r['t1'])
        owner[a:j+1]=[r['kind']+'_'+r['id']]*(j-a+1)
        if r['kind']=='reverse_pair':
            for k,v in ((297,'adjoint_conj_s_squared'),(396,'undo_square_s_norm'),(586,'scale_inv_squared'),(670,'undo_inv_square_norm_recovery')):
                views[a+k]=v
    starts=[];blocks=[];pos=0
    def add(s,l,h,x,y,kind,own='',view=''):
        if l==h:return
        assert not blocks or blocks[-1]['stop']==l
        blocks.append(dict(node=len(blocks),stage=s,start=l,stop=h,T_first=x,T_stop=y,kind=kind,site=own,source_view=view))
    for line in open('stages.txt'):
        s,l,h,sz=line.split();l,h,sz=map(int,(l,h,sz))
        add(s,l,t[pos] if sz else h,pos,pos,'linear_and_classical')
        j=pos
        while j<pos+sz:
            k=j+1
            while k<pos+sz and meta[k]==meta[j] and owner[k]==owner[j] and not views[k] and (meta[j]!='lowered' or gates[k]==gates[j]):k+=1
            add(s,t[j],t[k-1]+1,j,k,meta[j]if meta[j]!='lowered'else f'lowered_op{gates[j]}',owner[j],views[j])
            add(s,t[k-1]+1,t[k] if k<pos+sz else h,k,k,'linear_and_classical',owner[j],views[k] if k<pos+sz else '')
            j=k
        pos+=sz
    assert pos==327469 and blocks[-1]['stop']==67835041 and sum(r['T_stop']-r['T_first']for r in blocks)==pos
    dump('nodes.csv',blocks)
    with open('ends.txt','w')as f:
        for r in blocks:print(r['stop'],file=f)
    print('nodes',len(blocks))
if __name__=='__main__':run()
