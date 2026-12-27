"""Audit the location of the singularity in the supplied #51 split fixture."""
from r2_base import *
def main():
    p=S51/'check_split_and_ag.py'
    s=p.read_text(encoding='utf-8-sig')
    s=s[:s.index('    print(f"  Trial')]+"""
    assert sq(s_val)==peval(D,r_hit)
    receipts.append([trial,locs[0],s_val,a_val,u_in,w_in,peval(D,sr_hit)])
"""
    assert 'locs = [sr_hit] + others' in s
    def cases(t):
        env={'print':lambda *a,**kw:None,'receipts':[]}
        exec(t,env)
        return env['receipts']
    baseline=cases(s)
    patched=cases(s.replace('if x != sr_hit','if x != r_hit').replace('locs = [sr_hit] + others','locs = [r_hit] + others'))
    assert baseline and patched and all(x[2]!=0 for x in baseline)
    assert all(x[2]==0 and x[3]!=0 for x in patched)
    # Vary just the valid Forney data for one locator. Its transformed coefficients
    # are F-linear in the square-root error vectors. Construct an exact collision
    # on the jet for two data vectors with all entries nonzero.
    t=s.replace('if x != sr_hit','if x != r_hit').replace('locs = [sr_hit] + others','locs = [r_hit] + others')
    t=t.replace('for trial in range(5):','for trial in range(1):')
    t=t.replace('errs = [rng.randrange(1, 4096) for _ in range(35)]','errs = [sq(x) for x in seed_values]')
    def linear_test(E):
        env={'print':lambda *a,**kw:None,'receipts':[],'seed_values':E}
        exec(t,env)
        x=env['receipts'][0]
        return x[4],x[5]
    cols=[linear_test([int(i==j) for j in range(35)])for i in range(35)]
    candidates=[(i,j,M(a,d)^M(b,c)) for i,(a,b) in enumerate(cols)for j,(c,d) in enumerate(cols[:i])if M(a,d)^M(b,c)]
    assert candidates
    i,j,k=candidates[0];E=[1]*35;D=E[:]
    h=next(h for h in range(1,4096) if 1 not in (M(cols[j][0],h),M(cols[i][0],h)))
    D[i]^=M(cols[j][0],h);D[j]^=M(cols[i][0],h)
    u,v=linear_test(E);a,b=linear_test(D)
    assert all(E) and all(D) and a==u and b!=v and b^v==M(h,k)
    out=dict(sha=sha(p),columns=['trial','forced','s','A','u','v','D(sqrt(r))'],original=baseline,corrected=patched,
             generic_hit_35=1-math.comb(4095-16,35)/math.comb(4095,35),
             same_locator=dict(i=i,j=j,h=h,original_sqrt=E,altered_sqrt=D,jet_inputs=[[u,v],[a,b]]))
    print(out);dump('root.json',out)
if __name__=='__main__':main()
