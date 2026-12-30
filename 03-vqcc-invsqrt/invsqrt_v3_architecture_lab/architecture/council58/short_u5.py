# SPDX-License-Identifier: Apache-2.0
# Adaptation of neon58_norm/dropin_norm_root_u5.py on the m=6 cut.
# The separate FOLD_K phase belongs to the Q36 schedule only.
def u5_reverse(c,X,F):
    f0,f1,f2,f3=F
    U=[f0,f1,f2,f3,c.and_compute(f1,f2)]
    # Flipped rev_all U5 route F_0_2 (17 switches per lane, executed in reverse i = 16..0).
    # Only TWO auxiliary witness wires (A0 on even lane, A1 on odd lane) are recorded:
    #   A0 = (P1^P2)*x0 ^ P2*x16 ^ P4*x12 ^ P6*x8 ^ P8*x4  (recorded on even sw [3, 6])
    #   A1 = P1*x3 ^ P2*x17 ^ P4*x13 ^ P6*x9 ^ P8*x5       (recorded on odd sw [3, 6, 7, 9, 11, 16])
    # Zero postponed switches are required; peak live width inside reverse NORM drops to 29Q.
    u5_route = (
        (0, 4, (2,)),
        (2, 6, (1, 2)),
        (0, 8, (0, 2, 3)),
        (2, 10, (0, 1, 2, 3, 4)),
        (0, 2, (0, 1)),
        (4, 6, (0, 1)),
        (8, 10, (0, 1)),
        (1, 3, (1,)),
        (5, 7, (1, 4)),
        (1, 5, (1, 2)),
        (3, 7, (0, 2)),
        (1, 9, (0, 1, 2, 3, 4)),
        (9, 2, (0,)),
        (7, 4, (0,)),
        (5, 6, (0,)),
        (3, 8, (0,)),
        (1, 10, (0,)),
    )
    rec_even = {3, 6}
    rec_odd = {3, 6, 7, 9, 11, 16}
    aux = {'A0': c.alloc()[0], 'A1': c.alloc()[0]}

    def switch_u5(lane, a, b, q_ctrl, rec_wire):
        y = X[2 * a + lane]
        if rec_wire is not None:
            c.cx(y, rec_wire)
        c.cswap(q_ctrl, y, X[2 * b + lane])
        if rec_wire is not None:
            c.cx(y, rec_wire)

    for lane, rec_set, rec_key in ((0, rec_even, 'A0'), (1, rec_odd, 'A1')):
        rw = aux[rec_key]
        for i in range(16, -1, -1):
            a, b, indices = u5_route[i]
            q_ctrl = U[indices[0]]
            for j in indices[1:]:
                c.cx(U[j], q_ctrl)
            switch_u5(lane, a, b, q_ctrl, rw if i in rec_set else None)
            for j in indices[1:]:
                c.cx(U[j], q_ctrl)

    # Exact 6-CNOT linear transform: U = [f0, f1, f2, f3, f1&f2] ->
    #   U[0] = f0 ^ f1 = (P3^P5^P7^P9) ^ P1, U[1] = P2, U[2] = P4, U[3] = P8, U[4] = P6.
    c.cx(U[1], U[0])
    c.cx(U[4], U[1])
    c.cx(U[2], U[1])
    c.cx(U[3], U[1])
    c.cx(U[3], U[2])
    c.cx(U[3], U[4])
    q = {'odd': U[0], '2': U[1], '4': U[2], '8': U[3], '6': U[4]}
    c.xor(q['odd'], "1", X[20], X[21])

    # Erase q['odd'] = P3^P5^P7^P9 in 0.00 T via exact 11-term Clifford identity:
    #   q_odd = P2 ^ P4 ^ P6 ^ P8 ^ A0 ^ A1 ^ P1*x0 ^ P1*x3 ^ P2*x0 ^ x3*A0 ^ A0*A1
    m_odd = c.hmr(q['odd'])
    for w in (q['2'], q['4'], q['6'], q['8'], aux['A0'], aux['A1']):
        c.z(w, m_odd)
    # Delay P1 materialization until the odd parity is gone.
    for j in (0,3):
        c.z(X[j],m_odd)
        c.cz(X[20],X[j],m_odd)
        c.cz(X[21],X[j],m_odd)
    c.cz(q['2'], X[0], m_odd)
    c.cz(X[3], aux['A0'], m_odd)
    c.cz(aux['A0'], aux['A1'], m_odd)
    c.free_([q['odd']])
    q['1']=c.alloc()[0]
    c.xor(q['1'], '1', X[20], X[21])

    # Erase A0 (6 CZs, 0.00 T) and A1 (5 CZs, 0.00 T).
    m_a0 = c.hmr(aux['A0'])
    for p_w, x_w in ((q['1'], X[0]), (q['2'], X[0]), (q['2'], X[16]),
                     (q['4'], X[12]), (q['6'], X[8]), (q['8'], X[4])):
        c.cz(p_w, x_w, m_a0)
    c.free_([aux['A0']])

    m_a1 = c.hmr(aux['A1'])
    for p_w, x_w in ((q['1'], X[3]), (q['2'], X[17]), (q['4'], X[13]),
                     (q['6'], X[9]), (q['8'], X[5])):
        c.cz(p_w, x_w, m_a1)
    c.free_([aux['A1']])

    # Erase P8, P6, P4 via exact 2-step double-threshold C^4Z (1.50 T each) and P2 via CCZ (0.50 T).
    # P_{2k} = P_{2k-2} & (~X[b3] & ~X[b2]) & (~X[b1] & ~X[b0])
    # Uses CANDC/CCZ/CANDE so every conditional repair conforms strictly to branches.py intervals.
    t1, t2 = c.alloc(2)
    for tgt_k, prev_k, (b0, b1, b2, b3) in (
        ('8', '6', (6, 7, 8, 9)),
        ('6', '4', (10, 11, 12, 13)),
        ('4', '2', (14, 15, 16, 17)),
    ):
        m = c.hmr(q[tgt_k])
        c.x(X[b0]); c.x(X[b1]); c.x(X[b2]); c.x(X[b3])
        c.cand_compute(X[b0], X[b1], t1, m)
        c.cand_compute(X[b2], X[b3], t2, m)
        c.ccz(q[prev_k], t1, t2, m)
        c.cand_erase(X[b2], X[b3], t2, m)
        c.cand_erase(X[b0], X[b1], t1, m)
        c.x(X[b3]); c.x(X[b2]); c.x(X[b1]); c.x(X[b0])
        c.free_([q[tgt_k]])
    c.free_([t1, t2])

    h = c.hmr(q['2'])
    c.x(X[18]); c.x(X[19])
    c.ccz(q['1'], X[18], X[19], h)
    c.x(X[18]); c.x(X[19])
    c.xor(q['1'], "1", X[20], X[21])
    c.free_([q['1'], q['2']])
