# SPDX-License-Identifier: Apache-2.0
"""Keep three native inverse DIV2 carries as temporary inputs to the scale decoder."""
from common import *
import shutil,re
def project(tag,base='cube3'):
    assert all(re.fullmatch(r'[a-zA-Z0-9_]+',p) for p in (tag,base))
    assert tag!=base
    w=BASE/'work';src=w/base;z=w/tag
    assert (src/'front.py').is_file()
    z.mkdir()
    for x in src.iterdir():
        if x.is_dir() and x.name in ('vendor','LICENSES'):shutil.copytree(x,z/x.name,ignore=shutil.ignore_patterns('__pycache__'))
        elif x.is_file() and (x.suffix=='.py' or x.name in ('NOTICE','LICENSE','check.sh','README.md')):shutil.copyfile(x,z/x.name)
    return z
def gap(s,a,b,H):
    i=s.index(a);j=s.index(b,i);return s[:i]+H+s[j:]
def patch(z,hit):
    A,B,C=map(hit.get,['fi','h0','h1'])
    assert hit['carry']==1
    f=z/'front.py'
    s=f.read_text()
    s=gap(s,'                NW.game_add(c, div, win, None, debts, len(c.free), top_phase=bit)','                c.flip(low)\n                c.reclaim([top])','''                # Fixed-width first row. Keep the low three of the
                # seven inverse carries across the scale boundary.
                # The leading 1 of div makes c1 the complement of sum0.
                keep = c.scale_holds
                c.free[:] = [w for w in c.free if w not in keep] + keep[::-1]
                c.x(low[0])
                cw = {1: ("w", low[0], 1)}
                for i in range(1, 9):
                    NW._xor_src(c, div[i], low[i])
                    NW._xor_lit(c, cw[i], low[i])
                    if i < 8:
                        p = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i+1))
                        cw[i+1] = ("w", p, 0)
                assert [cw[i][1] for i in (2,3,4)] == keep
                # Only a measurement sign is due for the old top bit.
                t = cw[8][1]
                c.z(t, bit)
                c.x(t); c.x(low[8])
                c.cz(t, low[8], bit)
                c.x(t); c.x(low[8])
                for i in (7,6,5,4):
                    _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i+1][1])
                # The caller owns these three values until the classifier
                # has paid their phases. No intervening gate aliases them.
''')
    f.write_text(s,encoding='utf8',newline='\n')
    f=z/'scale.py';s=f.read_text()
    s=gap(s,'# Pre-DIV2','\n# Astra #69',f'''# First reverse DIV2 carries c2..c4 supplement the pre-DIV2 digits.
# On the 255 saturated cases the first factor splits 132/123.
PRE_FI = {tuple(A)!r}
PRE_NINE = {tuple(B)!r}
PRE_EIGHT = {tuple(C)!r}
''')
    s=gap(s,'def _solve_rank1_quad','def _xor_mask','''def low_carries(bits):
    # Input and output of the inverse first adder differ by ones
    # complementation. Its carry chain equals the forward chain.
    frame = bits[17] ^ 1
    carry = bits[8] ^ frame
    result = []
    for i in range(3):
        v = bits[18+i]
        carry = carry ^ ((carry ^ v) & (carry ^ bits[9+i] ^ frame))
        result.append(carry)
    return result


''')
    s=gap(s,'def eval_split_tree_into','@lru_cache(None)\ndef specs', '''def retire(c, xs, live, j):
    # A majority is p XOR (p XOR a)(p XOR b), with p the prior carry.
    # In the first position p is the oriented input bit, not another wire.
    target=live[j]
    before=live[j-1] if j else xs[8]
    a,b=xs[18+j],xs[9+j]
    if j==0:c.xor(before, ONE, xs[17])
    c.cx(before,target)
    c.cx(before,a); c.xor(b,ONE,xs[17],before)
    c.and_erase(a,b,target)
    c.xor(b,ONE,xs[17],before); c.cx(before,a)
    if j==0:c.xor(before, ONE, xs[17])


def classify(c, joint, e, split, g):
    low=c.scale_holds
    e1=c.and_compute(e,split)
    c.cx(e1,e)
    # The first cofactor is the product of two affine forms on 28 bits.
    start=len(c.ops)
    t=c.alloc()[0]
    _and_affine_pair(c,joint+low,*PRE_NINE,t)
    undo=c.mirror(c.ops[start:])
    c.ccx(e,t,g)
    c.ops.extend(undo); c.free_([t])
    retire(c,joint,low,2)
    retire(c,joint,low,1)

    # The other cofactor uses c2 only.
    inputs=joint+low[:1]
    i=c.alloc()[0]
    l,w,v,A,B=PRE_EIGHT
    start=len(c.ops)
    t,u=c.alloc(2)
    _and_affine_pair(c,inputs,A,B,t)
    _xor_mask(c,inputs,v,t)
    _and_wire_affine(c,inputs,t,w,u)
    _xor_mask(c,inputs,l,u)
    undo=c.mirror(c.ops[start:])
    c.ccx(e1,u,i)
    c.ops.extend(undo); c.free_([t,u])
    c.cx(i,g)
    c.cx(e1,e)
    c.and_erase(e,split,e1)
    return i


''')
    s=s.replace('    fi = _fi_from_masks(len(pre), PRE_FI)','    pre += low_carries(pre)\n    fi = _fi_from_masks(len(pre), PRE_FI)')
    s=s.replace('    tree = build_split_tree(pre, hi, (k_orig >= 8).astype(int), PRE_STUMP_H0, PRE_STUMP_H1)','''    a,b = PRE_NINE
    l,w,p,q,r = PRE_EIGHT
    tree = ((a, (b,0,0)), (l,w,(p,q,r)))''')
    s=gap(s,'    def rebuild():\n        c.reclaim([g])','        c.z(i_r, mi)','''    c.scale_holds = c.free[:3]
    assert g not in c.scale_holds
    def rebuild():
        c.reclaim([g] + c.scale_holds)
        tree, fi = specs(c.variant)[0]
        joint = D + v
        aux_i = project(c, joint + c.scale_holds[:1], fi)
        first = c.and_compute(a, b)
        e = c.and_compute(first, d)
        c.and_erase(a, b, first)
        i_r = classify(c, joint, e, aux_i, g)
        c.ops.append(("HMR", e, c.fold_e_phase))
        c.free_([e])
        drop(c, joint + c.scale_holds[:1], fi, aux_i)
        retire(c,joint,c.scale_holds,0)
''')
    f.write_text(s,encoding='utf8',newline='\n')
    f=z/'verify_logic.py';s=f.read_text()
    s=s.replace('    hi=projection(pre,fi)','    from scale import low_carries\n    pre+=low_carries(pre)\n    hi=projection(pre,fi)')
    s=s.replace('PRE 6-T split stump','PRE 5-product split using three existing carries')
    f.write_text(s,encoding='utf8',newline='\n')
def make(tag,base='cube3',basisname='leaf65_2b_hit'):
    hit=json.loads((BASE/f'receipts/{basisname}.json').read_text())
    z=project(tag,base)
    patch(z,hit)
    basis=json.loads((BASE/f'receipts/{base}_basis.json').read_text())
    basis.update(carry_tree=hit)
    write(tag+'_basis',basis)
if __name__=='__main__':make(*sys.argv[1:])
