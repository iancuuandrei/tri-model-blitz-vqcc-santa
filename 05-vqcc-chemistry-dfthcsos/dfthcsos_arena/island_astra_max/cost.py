"""Inspectable Table III proxy. The competition's hidden prep model is not assumed."""
from itertools import product


def log(n):
    return int(n-1).bit_length()


def ceildiv(a,b):
    return (a+b-1)//b


def prep(n,r,b,c,coeff,ko,ki,uo,ui):
    """Table III alias/uniform rows. Outer once and inner twice including their adjoints."""
    outer_n = n+r*c
    a, d = log(outer_n), log(b+1)
    bo, bi = a+coeff, d+coeff
    fo = ceildiv(outer_n, ko)
    fi = r*c*ceildiv(b+1, ki)
    co = 8*a + fo + ko*bo + bo + ceildiv(outer_n, uo)+uo
    ci = 8*d + fi + ki*bi + bi + n + ceildiv(r*c, ui)+ui*(b+1)
    wo = max(0,a-2) + ko*bo + log(fo)
    wi = max(0,d-2) + log(fi) + (ki-1)*bi
    persistent = a+2 + bo+coeff + bi+coeff+log(r)+log(c)+2 + d+2
    return dict(C_out=co, C_in=ci, W_out=wo, W_in=wi, Q_prep=persistent,
                blocks=[ko,ki,uo,ui], coeff_bits=coeff)


def estimate(ranks, beta, j, angle_pass, anc, eff, coeff=11, n=76):
    r,b,c = ranks
    # Inverse block widths minimize cost independently in this approximation.
    blocks = [1 << i for i in range(log(max(n+r*c,b+1))+1)]
    uo = min(blocks, key=lambda x: ceildiv(n+r*c,x)+x)
    ui = min(blocks, key=lambda x: ceildiv(r*c,x)+x*(b+1))
    candidates = []
    for ko, ki in product(blocks, repeat=2):
        if ki > 1 << log(b+1):
            continue
        p = prep(n,r,b,c,coeff,ko,ki,uo,ui)
        t_fixed = 2*(n-1)*(2*beta-1)
        t = 2*angle_pass + p["C_out"] + 2*p["C_in"] + t_fixed
        q_perm = p["Q_prep"] + j*beta
        q = q_perm + max(anc, p["W_in"], p["W_out"])
        candidates.append(dict(**p, T_fixed=t_fixed, Q_persistent=q_perm, T_tot=t, Q_tot=q,
                               TQ=t*q, S=float(eff*t*q)))
    return min(candidates, key=lambda x:x["TQ"])
