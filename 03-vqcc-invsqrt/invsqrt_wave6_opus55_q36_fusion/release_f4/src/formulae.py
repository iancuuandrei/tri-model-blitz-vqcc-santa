# SPDX-License-Identifier: Apache-2.0
"""Production XOR-AND witnesses. The variables name binary digits. See NOTICE.
The expressions are evaluated symbolically to build the product graphs.
Replay on the arithmetic care sets is independent of the Boolean synthesis search.
"""
from polynomial import graph

@graph
def lift_neg(c0,c1,z0,z1,z2):
    a = (c0 ^ c1) & z2
    b = (c0 ^ a) & (z0 ^ z2 ^ a)
    d = (c0 ^ c1 ^ z1) & (z0 ^ a ^ b)
    return c0 ^ c1 ^ z2 ^ d, c0 ^ c1 ^ z2 ^ a

@graph
def w22(q21, q20, q19, q18, q17, q16, w21):
    m0 = (q21 ^ q20 ^ q19 ^ q17 ^ q16 ^ w21) & (q18 ^ q16 ^ w21)
    m1 = (q21 ^ q20) & (q19 ^ q17 ^ m0)
    m2 = (q21 ^ q18 ^ m0 ^ m1) & (q16 ^ w21 ^ m0 ^ m1)
    m3 = (q20 ^ q18) & (q19 ^ q17)
    m4 = (q20 ^ q18 ^ q17 ^ q16 ^ m0 ^ m1) & (q19 ^ m0 ^ m1)
    m5 = (q21 ^ q17 ^ q16 ^ m0 ^ m2) & (q19 ^ q16 ^ w21 ^ m0 ^ m1)
    return q21 ^ q20 ^ q17 ^ q16 ^ m3 ^ m1 ^ m4 ^ m5

@graph
def w23(q21, q20, q19, q18, q17, w22):
    # Two internal products only (m0, m1): four Toffolis with two clean
    # temporaries. Found by work/synth2.py on the reachable care set.
    m0 = (q21 ^ q19) & (q20)
    m1 = (q21 ^ q19 ^ q17 ^ w22 ^ m0) & (q20 ^ q19 ^ m0)
    m2 = (q20 ^ q18 ^ m0 ^ m1) & (q19 ^ q18 ^ w22 ^ m0)
    m3 = (q21 ^ w22 ^ m0) & (q20 ^ q18 ^ q17 ^ w22 ^ m0 ^ m1)
    return q17 ^ m0 ^ m1 ^ m2 ^ m3

@graph
def w24(q21, q20, q19, q18, w23):
    m0 = (q21 ^ q19 ^ q18) & (q20 ^ q19)
    m1 = (q21 ^ m0) & (q19 ^ w23)
    return 1 ^ q20 ^ q19 ^ m1

@graph
def w24b(q21, q20, q19, w22, w23):
    # The digit above w23 without q18: one internal product, so two Toffolis
    # with a single clean temporary (q18 is measured away just before).
    m0 = (q20 ^ w23) & (q21 ^ w22 ^ w23)
    m1 = (q19 ^ w23) & (q20 ^ w22 ^ m0)
    return 1 ^ q20 ^ w23 ^ m1

@graph
def q18(q17, w20, w21, w22, w23, w24, w25):
    m0 = (q17 ^ w20 ^ w22 ^ w24) & (w23)
    m1 = (q17 ^ w20 ^ w21 ^ w23 ^ w25 ^ m0) & (w24 ^ w25)
    m2 = (q17 ^ w20 ^ w22 ^ w23 ^ w24 ^ m0 ^ m1) & (w21 ^ w22 ^ w25 ^ m0)
    m3 = (w20 ^ w21 ^ w23) & (w24 ^ m0 ^ m1 ^ m2)
    m4 = (q17 ^ w20 ^ w21 ^ w25 ^ m1 ^ m2) & (w22 ^ w25)
    m5 = (q17 ^ w21 ^ w23 ^ w24 ^ m1) & (w20 ^ w21 ^ w23 ^ m0 ^ m2)
    return q17 ^ w20 ^ w22 ^ w23 ^ w24 ^ m1 ^ m3 ^ m4 ^ m5

@graph
def q19(q18, w21, w22, w23, w24, w25):
    m0 = (w22) & (w24)
    m1 = (q18 ^ w21 ^ w25) & (w22 ^ w23 ^ w25)
    m2 = (q18 ^ w21 ^ w23 ^ w25 ^ m0) & (w24 ^ w25 ^ m1)
    m3 = (q18 ^ w22 ^ w25) & (w21 ^ w22 ^ w25)
    return q18 ^ w21 ^ w25 ^ m2 ^ m3

@graph
def q20(q18, q19, w23, w24, w25):
    m0 = (q18 ^ w24 ^ w25) & (q19 ^ w24)
    m1 = (q18 ^ w23 ^ m0) & (q19 ^ w23)
    return 1 ^ w23 ^ w24 ^ m1

@graph
def frame16(v6, v5, v4, v3, r16):
    m0 = (v5 ^ v3) & (v4)
    m1 = (v6 ^ v4 ^ v3 ^ r16) & (v5 ^ m0)
    m2 = (v6 ^ v3 ^ m0) & (v5 ^ m1)
    return v6 ^ m2

@graph
def frame15(v6, v5, v4, v3, r15):
    m0 = (v6 ^ v5 ^ v4) & (v3 ^ r15)
    m1 = (v6 ^ v5 ^ r15) & (v4 ^ r15 ^ m0)
    m2 = (v5) & (r15 ^ m0 ^ m1)
    return v6 ^ v5 ^ r15 ^ m0 ^ m1 ^ m2

@graph
def frame14(v6, v5, v4, v3, r14):
    m0 = (v6 ^ v5 ^ v4 ^ v3) & (r14)
    m1 = (v6 ^ v4 ^ r14 ^ m0) & (v5 ^ v4 ^ m0)
    m2 = (v6 ^ m0 ^ m1) & (v5 ^ m1)
    return v6 ^ m0 ^ m2

# Shannon decomposition for the one-spare high digit.
def high_forms(q21, q20, q19, q18, q17, w22):
    f0 = 1 ^ (q21) ^ (q21 & q20) ^ (q21 & q19) ^ (q20) ^ (q19) ^ (q19 & q18) ^ (q19 & w22) ^ (q18 & w22)
    f1 = (q21 & q20) ^ (q21 & q19) ^ (q20 & q19)
    f2 = (q21 & q17) ^ (q19 & q18) ^ (q19 & q17) ^ (q18 & q17)
    return f0,f1,f2

selectors = [[[1, 2, 3, 5], 0], [[1], 1]]

# The lift carry as f0 XOR x5 AND (f0 XOR f1): f0 below (the first cofactor on
# its six live inputs) and the four-product difference d. Found by work/synth3.py
# on the full 64-row tables; checked against cofactor0/cofactor1 on all 128 rows.
@graph
def res_f0(x0, x1, x2, x3, x4, x6):
    # (x0^x3^x6)&(x0^x6) with disjoint factor carriers for the emitter
    x7 = (x3 & (x0 ^ x6)) ^ x0 ^ x6
    x8 = (x1 ^ x4 ^ x6) & (x0 ^ x2 ^ x3 ^ x7)
    return x3 ^ x8 ^ ((x1 ^ x3 ^ x4 ^ x6) & (x2 ^ x3 ^ x4 ^ x6)) ^ ((x3 ^ x4) & (x6 ^ x8))

@graph
def res_d(x0, x1, x2, x3, x4, x6):
    m0 = (x0 ^ x2) & (x1 ^ x2 ^ x3)
    m1 = (x2 ^ x4) & (x3 ^ x4 ^ m0)
    m2 = (x0 ^ x1) & (x4 ^ m0)
    return (x1 ^ x4 ^ x6 ^ m0 ^ m1) & (x3 ^ x4 ^ x6 ^ m1 ^ m2)

# Conditional carry after lifting the signed quotient.
def cofactor0(x0,x1,x2,x3,x4,x5,x6):
    x7 = ( x0 ^ x3 ^ x6 ) & ( x0 ^ x6 )
    x8 = ( x1 ^ x4 ^ x6 ) & ( x0 ^ x2 ^ x3 ^ x7 )
    return ( x3 ^ x8 ) ^ (( x1 ^ x3 ^ x4 ^ x6 ) & ( x2 ^ x3 ^ x4 ^ x6 )) ^ (( x3 ^ x4 ) & ( x6 ^ x8 ))

def cofactor1(x0,x1,x2,x3,x4,x5,x6):
    x7 = ( x3 ) & ( x1 ^ x2 ^ x6 )
    x8 = ( x0 ^ x2 ^ x6 ) & ( x0 ^ x2 )
    x9 = ( x6 ) & ( x1 ^ x2 ^ x4 )
    x10 = ( x0 ^ x1 ^ x3 ) & ( x3 ^ x9 )
    return ( x6 ^ x7 ^ x9 ) ^ (( x0 ^ x1 ) & ( x10 )) ^ (( x2 ^ x4 ^ x7 ^ x9 ) & ( x3 ^ x4 ^ x6 ))

projection_order = [9, 26, 29, 22, 21, 25, 1, 14, 18, 12, 7, 19, 23, 27, 24, 10, 4, 20, 11, 13, 2, 8, 6, 17, 16, 5, 3, 15, 0, 28]
