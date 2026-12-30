# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Only the trace builder of #77, no binary serialization.
class InvolutionBuilder:
    """Clean-room discussion/753092 reachable-state involution circuit builder.
    Supports both 3+8 streaming leaders and 4+7 streamed/peeled followers:
      - Invariant sign-gauge word controls (`word_j[6]` after `CX(word_j[5], word_j[6])`).
      - Zero-`tmp_q` in-place `CX`-bracketed multi-target word fanout.
      - Exact quadratic `HMR` + `CZ` measurement-based uncomputation (ZERO `Z_POW`!).
    """

    def __init__(self, ns: int = 11, brot: int = 7, J: int = 5):
        self.ns = ns
        self.brot = brot
        self.J = J
        self.word_lo = ns
        self.word_hi = ns + brot * J
        self.ops: list[tuple] = []
        self.next_bit = 0
        self.ccx_count = 0

    def add(self, *op):
        name = op[0]
        if name == "CX":
            assert op[1] != op[2]
        elif name == "CCX":
            assert op[1] != op[2] and op[1] != op[3] and op[2] != op[3]
            self.ccx_count += 1
        elif name == "HMR":
            assert op[1] >= self.word_hi, f"Cannot HMR public qubit q{op[1]}!"
        elif name == "CZ":
            assert op[1] != op[2]
        self.ops.append(op)

    def emit_gauge_conjugation(self):
        """Expose / restore bit 6 ^ bit 5 on all J words via 0-CCX CX(word_j[5], word_j[6])."""
        for j in range(self.J):
            q5 = self.ns + self.brot * j + 5
            q6 = self.ns + self.brot * j + 6
            self.add("CX", q5, q6)

    def emit_linear_xor(self, src_qubits, const_bit: int, target_q: int):
        if const_bit:
            self.add("X", target_q)
        for q in src_qubits:
            assert q != target_q
            self.add("CX", q, target_q)

    @staticmethod
    def _pick_pivots(U, V):
        U_set = set(U); V_set = set(V)
        diff_u = U_set - V_set
        if diff_u:
            u0 = min(diff_u)
            v0 = min(V_set)
            return False, u0, sorted(U_set - {u0}), v0, sorted(V_set - {v0})
        diff_v = V_set - U_set
        if diff_v:
            u0 = min(diff_v)
            v0 = min(U_set)
            return True, u0, sorted(V_set - {u0}), v0, sorted(U_set - {v0})
        return None

    def emit_product_to_target(self, U, c_u: int, V, c_v: int, target_q: int) -> int:
        U = sorted(set(U)); V = sorted(set(V))
        assert target_q not in U and target_q not in V
        if not U:
            if c_u:
                self.emit_linear_xor(V, c_v, target_q)
            return 0
        if not V:
            if c_v:
                self.emit_linear_xor(U, c_u, target_q)
            return 0
        if U == V:
            if c_u == c_v:
                self.emit_linear_xor(U, c_u, target_q)
            return 0
        swapped, u0, u_rest, v0, v_rest = self._pick_pivots(U, V)
        cu_use, cv_use = (c_v, c_u) if swapped else (c_u, c_v)
        if cu_use: self.add("X", u0)
        for q in u_rest: self.add("CX", q, u0)
        if cv_use: self.add("X", v0)
        for q in v_rest: self.add("CX", q, v0)
        self.add("CCX", u0, v0, target_q)
        for q in reversed(v_rest): self.add("CX", q, v0)
        if cv_use: self.add("X", v0)
        for q in reversed(u_rest): self.add("CX", q, u0)
        if cu_use: self.add("X", u0)
        return 1

    def emit_product_fanout_inplace(self, U, c_u: int, V, c_v: int, targets) -> int:
        targets = list(targets)
        if not targets:
            return 0
        U = sorted(set(U)); V = sorted(set(V))
        assert not ((set(U) | set(V)) & set(targets)), "Controls overlap targets!"
        t0 = targets[0]
        rest = targets[1:]
        for tj in rest:
            self.add("CX", t0, tj)
        used = self.emit_product_to_target(U, c_u, V, c_v, t0)
        for tj in reversed(rest):
            self.add("CX", t0, tj)
        return used

    def emit_quad_phase(self, b: int, U, c_u: int, V, c_v: int):
        U = sorted(set(U)); V = sorted(set(V))
        if not U:
            if c_u == 0: return
            if c_v: self.add("NEG", b)
            for q in V: self.add("Z", q, b)
            return
        if not V:
            if c_v == 0: return
            if c_u: self.add("NEG", b)
            for q in U: self.add("Z", q, b)
            return
        if U == V:
            if c_u != c_v: return
            if c_u: self.add("NEG", b)
            for q in U: self.add("Z", q, b)
            return
        swapped, u0, u_rest, v0, v_rest = self._pick_pivots(U, V)
        cu_use, cv_use = (c_v, c_u) if swapped else (c_u, c_v)
        if cu_use: self.add("X", u0)
        for q in u_rest: self.add("CX", q, u0)
        if cv_use: self.add("X", v0)
        for q in v_rest: self.add("CX", q, v0)
        self.add("CZ", u0, v0, b)
        for q in reversed(v_rest): self.add("CX", q, v0)
        if cv_use: self.add("X", v0)
        for q in reversed(u_rest): self.add("CX", q, u0)
        if cu_use: self.add("X", u0)

    def emit_hmr_and_quad_phase(self, q_target: int, U, c_u: int, V, c_v: int):
        b = self.next_bit
        self.next_bit += 1
        self.add("HMR", q_target, b)
        self.emit_quad_phase(b, U, c_u, V, c_v)

    def emit_hmr_and_repair(self, q_target: int, repair_terms: list[tuple]):
        b = self.next_bit
        self.next_bit += 1
        self.add("HMR", q_target, b)
        for term in repair_terms:
            if len(term) == 1:
                u = term[0]
                if u == 128:
                    self.add("NEG", b)
                else:
                    self.add("Z", u, b)
            elif len(term) == 2:
                u, v = term
                if u == 128 and v == 128:
                    self.add("NEG", b)
                elif u == 128:
                    self.add("Z", v, b)
                elif v == 128:
                    self.add("Z", u, b)
                elif u == v:
                    self.add("Z", u, b)
                else:
                    self.add("CZ", u, v, b)
            else:
                raise ValueError(f"Bad repair term {term}")

