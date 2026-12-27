"""Construct a normal GF(8) basis for the actual 24-bit field. Check the
diagonal systematic projection and any result of the two-orbit search."""
from pathlib import Path
import random
import json
import subprocess
import fields as f
from fields import xs, mul, power, apply, coords, eval_cols
from orbits import packed


def experiment():
    F,B,V,C,conv,M=f.layout(3,8)
    rng=random.Random(277027)
    for _ in range(1000):
        beta=rng.randint(1,(1<<24)-1)
        normal=[power(beta,8**i) for i in range(8)]
        sq=[mul(x,x) for x in normal]
        try:
            decode=coords(eval_cols(normal,B))
            diag=coords(eval_cols(sq,B))
            break
        except ValueError:
            pass
    else:
        raise ValueError('no normal element found')
    off=[(i,j) for i in range(8) for j in range(i+1,8)]
    def val(t,j):
        return (t>>(3*j))&7
    def rotate(t):
        return ((t<<3)&0xffffff)|(t>>21)
    for i in range(8):
        for j in range(8):
            assert diag(mul(normal[(i+1)%8],normal[(j+1)%8]))==rotate(diag(mul(normal[i],normal[j])))
        assert diag(mul(normal[i],normal[i]))==1<<(3*i)
    W=[packed(3,[val(diag(mul(normal[i],normal[j])),t) for i,j in off]) for t in range(8)]
    inp='\n'.join(map(str,W))+'\n'
    Path('results/cyclic_a3.in').write_text(inp)
    res=subprocess.run(['./a3_orbits'],input=inp,capture_output=True,text=True,check=True)
    data=json.loads(res.stdout)
    data.update(normal_basis=normal,modulus='Y^2 + Y + 2048',base_bits=3,cap=16)
    if data['hits']:
        forms=[]
        for a in data['support']:
            for _ in range(8):
                forms.append(a)
                a=rotate(a)
        independent=[]
        columns=[]
        for u in forms:
            vals=[M[val(u,i)][val(u,j)] for i,j in off+[(i,i) for i in range(8)]]
            cand=[packed(3,[M[c][1<<k] for c in vals]) for k in range(3)]
            try:
                coords(columns+cand)
            except ValueError:
                continue
            independent.append(u)
            columns.extend(cand)
        solve=coords(columns)
        coeff=[solve(w|(1<<(84+3*i))) for i,w in enumerate(W)]
        out=eval_cols(sq,B)
        rows=[]
        for i,u in enumerate(independent):
            def dot(t):
                return xs(M[val(u,j)][val(t,j)] for j in range(8))
            a=packed(3,[dot(decode(x)) for x in V])
            c=packed(3,[val(v,i) for v in coeff])
            if c:
                rows.append((a,a,conv(apply(out,c))))
        f.verify(3,8,rows)
        from extras import write_terms
        write_terms(f'results/cyclic_a3.r{len(rows)}.txt',3,8,rows)
    Path('results/cyclic_a3.json').write_text(json.dumps(data,indent=2))
    print(data)


if __name__=='__main__':
    experiment()
