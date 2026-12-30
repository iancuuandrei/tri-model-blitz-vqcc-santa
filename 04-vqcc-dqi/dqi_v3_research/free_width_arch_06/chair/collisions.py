# SPDX-License-Identifier: Apache-2.0
"""Adversarial 5 -> 7 fixtures. Only the corrected R representation is used."""
from local6 import *
sys.path.insert(0,str(HERE6/'chair'))
import importlib.util
from recent import chart,test
spec=importlib.util.spec_from_file_location('recent_chart_test',HERE6/'chair'/'exchange.py')
local=importlib.util.module_from_spec(spec);spec.loader.exec_module(local)
to_recent,from_recent=local.to_recent,local.from_recent

def main():
    src=read(HERE6/'astra_storage'/'receipt.json')['VERIFIED']['collision_pairs']
    table={}
    for key,item in src.items():
        t=np.array(item['points'],np.int32).T;w=np.array(item['weights'],np.int32).T
        seq=[]
        for i in range(70):
            seq.append(np.bitwise_xor.reduce(w,axis=0));w=mul(w,t)
        s=np.stack(seq)
        eq(s[:10].T,np.array(item['S_prefix']))
        eq(s[10:,0],s[10:,1])
        # Every nonzero rescaling of the positions, weights kept fixed.
        # This rescales moment i by lambda^i and keeps the two tails equal.
        z=np.repeat(s[:14],4095,axis=1)
        u=np.tile(np.arange(1,4096,dtype=np.int32),2)
        p0=np.ones_like(u)
        for i in range(len(z)):z[i]=mul(z[i],p0);p0=mul(p0,u)
        d=homogeneous(len(u));q=d[:0];e=z
        for _ in range(5):d,q,e=ag.forward(d,q,e,1)
        eq(d[:,:4095],d[:,4095:]);eq(q[:,[0,4095]].T,np.array(item['B']))
        R,deg=chart(z, d)
        eq(R,to_recent(d,q))
        B,x=from_recent(d,R)
        eq(B,q);eq(x,z[:10])
        assert (R[:,:4095]!=R[:,4095:]).any(axis=0).all()
        delta=z[5:10,:4095]!=z[5:10,4095:]
        x,h,ref=head6(z,5,d,q)
        eq(ref,e);eq(h[:,[0,4095]].T,np.array(item['H']))
        table[key]=dict(p=int(deg[0]),l=int(5-deg[0]),pairs=4095,
            recent_only_collisions=pop(~delta.any(axis=0)),corrected_collisions=0,
            corrected_pair=R[:,[0,4095]].T.tolist(),failed=0)
        print('VERIFIED',key,table[key])
    assert table['even']['recent_only_collisions']==4095
    gates=test(data6(),5)
    done6('collisions',dict(adversarial=table,projection_and_rows=gates,
        scope='Three supplied base collisions and position rescalings on words. Additional gate test at m=5 uses only the common 103078 fixtures, not the extra adversarial pairs. No extra savings credited.'),
        dict(chart_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
