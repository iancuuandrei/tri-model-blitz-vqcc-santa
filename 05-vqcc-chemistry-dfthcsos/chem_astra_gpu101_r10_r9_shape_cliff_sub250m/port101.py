# SPDX-License-Identifier: Apache-2.0
"""Port the #98 compiler components. No binary circuit output."""
from prepare101 import *
def main():
    s=source(B,'leader.py').split('\ndef compile_leader_38(')[0]
    s=s.replace('(11, 127, 37), A = 1,473, ','variable private-group count, ')
    s=s.replace('assert A == 1473 and m == 30\n    G = D_active[:1472].reshape(184, 8, m)','''assert 1024<A<=192*8 and m==30
    H=(A+7)//8
    # Additive completion of illegal cells only, so the mixed part is zero there.
    G=np.empty((H,8,m),'u1')
    G.reshape(-1,m)[:A]=D_active
    if A%8:G[-1,A%8:]=G[-1,0]^G[0,A%8:]^G[0,0]''').replace('range(1, 184)','range(1, H)')
    s=s.replace('bw = 192 if dt >= 20 else beam','bw = beam')
    emit('leader.py',s)
    s=source(B,'cache89.py')
    s=s.replace('assert A == 1473','assert 1024<A<=192*8')
    s=s.replace('H_full = 185; H_steer = 184; mask184 = (1 << 184) - 1','''H_full = H_steer = (A+7)//8
    mask184 = (1 << H_full) - 1''').replace('(1 << 185)','(1 << H_full)').replace('range(185)','range(H_full)').replace(']],184)',']],H_full)').replace('190-2*d_cur','H_full+6-2*d_cur')
    s=s.replace('range(184)','range(H_full)').replace('res_1473','residual')
    s=s.replace('        if ((valG_185 >> 184) & 1) and ((valF_185 >> 184) & 1): p_vec |= 1 << 1472','        p_vec &= (1 << A) - 1')
    s=s.replace('        if (h185 >> 184) & 1: rem ^= 1 << 1472','        rem &= (1 << A) - 1')
    s=s.replace('        for h in range(H_full): assert ((rem >> (8 * h)) & 255) == l_byte\n        assert ((rem >> 1472) & 1) == 0','''        assert rem==((l_byte * ((1 << (8*H_full))-1)//255) & ((1<<A)-1)), "nonadditive residual on a legal row"''')
    emit('cache89.py',s)
    s=source(B,'columns93.py').replace('import leaders as lead','import leader as lead')
    emit('columns93.py',s)
    s=source(B,'follower93.py').replace('import leaders as lead','import leader as lead')
    s=s[:s.index('def joint(')]+s[s.index('def factors('):s.index('def capacity(')]
    s=s.replace('Z=t[:1472,idx].reshape(1472//M,M,-1)','''Z=np.zeros(((len(x)+M-1)//M,M,len(idx)),dtype='u1')
    Z.reshape(-1,len(idx))[:len(t)]=t[:,idx]''').replace('(H,L)==(92,5)','L==5').replace('rank=91','rank=len(X)-1')
    emit('follower93.py',s)
    s=source(B,'groups94.py').replace('from leaders import','from leader import').replace('L*m<=91','L*m<len(X)')
    emit('groups94.py',s)
    s=source(B,'council96.py')
    s=s[:s.index('START=')]+s[s.index('def highbase('):s.index('def lift(')]+s[s.index('def vals('):s.index('def extension(')]+s[s.index('def projected('):s.index('def timer(')]+s[s.index('def anf('):s.index('def emit38(')]+s[s.index('def low_group('):s.index('def b4cache(')]
    s=s.replace('    H=1472//M\n','')
    emit('council96.py',s)
    s=source(B,'schedule96.py')
    s=s[:s.index('def emit_leader(')].replace("z['checked']==2946","z['checked']==zz['checked']==2*len(x) and not any(zz['errors'].values()) and zz['z_pow']==0").replace("stats['checked']==44190","stats['checked']==30*len(q)")
    s=s[:s.index('def leaderemit(')]+s[s.index('def total('):]
    emit('schedule96.py',s)
    s=source(B,'replay96.py').replace('==2946','==2*len(q)').replace('==44190','==30*len(q)').replace('checked=44190','checked=30*len(q)').replace("(6439+2*proof['ccx'])*405","(original['resources']['T_nl']+2*proof['ccx'])*original['resources']['Q']").replace("cost['T_nl']==6439","cost['T_nl']==proof['T_nl'] and cost['A']==proof['A'] and cost['H16']==proof['H16'] and proof['shape']==rec['shape']")
    s=s.replace("    assert proof['source_sha256']", "    assert proof['A']==len(q) and proof['H16']==(len(q)+15)//16\n    assert proof['source_sha256']")
    emit('replay101.py',s)
if __name__=='__main__':main()
