# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Exact shortening of 255 simultaneous Chien checks. No extra quantum lanes.

Each original interval carries one coefficient x_j for a linear combination
of the public rows H. At an inactive point i require H[:,i].x = 0. Traverse
backwards, pivoting on the latest start. At the start of row j, its constraint
either determines x_j from older coefficients or leaves x_j free. Record it.

Go forward maintaining a reduced row basis B for the live projections of the
extendible combinations. Lane p accumulates the public trace in basis row p.
At an interval's end j there is a closure iff e_j is in this span, equivalently
row j is e_j. Otherwise, when j was a pivot, pivot that row on a remaining
column and perform identical XORs and swaps on the quantum lanes. This also
works at an inactive endpoint. Only active cells execute any Toffolis.
"""
from trace_plan import bits, chart, plan, SCAN

W=14

class Shortener:
    def __init__(self,b,mask_words,acc):
        self.b,self.acc=b,acc
        emits,self.closes,checks=plan()
        assert len(checks)==255 and len(mask_words)==len(emits)==len(SCAN)
        self.starts={lo:j for lo,hi,j,n in checks}
        assert len(self.starts)==len(checks)
        self.col=[e | (1<<j if j>=0 else 0) for e,j in zip(emits,self.closes)]
        self.live=[]
        open_rows=[]
        for i,j in enumerate(self.closes):
            if i in self.starts:
                assert self.starts[i] not in open_rows
                open_rows.append(self.starts[i])
            self.live.append(tuple(open_rows))
            assert all(p in open_rows for p in bits(self.col[i]))
            if j>=0:open_rows.remove(j)
        assert not open_rows
        self.owned=[]
        def allocate(n):
            reg=b.alloc_bits(n)
            b.bit_store(reg,False)
            self.owned.append(reg)
            return reg
        active=self.active=allocate(len(emits))
        for i,m in enumerate(mask_words):b.bit_store(active[i],True,control=m)
        tri=self.tri={lo:allocate(W) for lo in self.starts}
        scratch=self.tmp=allocate(W)
        self.B=[allocate(W) for j in range(W)]
        self.close=allocate(1)[0]
        self.sel=allocate(W)
        # Each column addresses slots whose original intervals overlap here.
        # The stored rows keep the slot names from their own start coordinates.
        slot={}
        for i in reversed(range(len(emits))):
            j=self.closes[i]
            if j>=0:slot[j]=tri[self.start_of(i,j,checks)]
            h=self.col[i]
            if h:
                b.x(active[i])
                b.push_condition(active[i])
                b.bit_store(scratch,False)
                for k in bits(h):b.bit_store(scratch[k],True)
                live=self.live[i]
                # Entries after the latest nonzero coefficient remain zero.
                last=max(live.index(k) for k in bits(h))
                for u in range(last,-1,-1):
                    p=live[u]
                    row=slot[p]
                    b.push_condition(scratch[p])
                    if u:
                        b.x(row[p])
                        b.push_condition(row[p])
                        for q in live[:u]:b.cx(scratch[q],row[q])
                        b.pop_condition()
                        # A fresh pivot cancels the entire remaining tail.
                        for q in live[:u]:b.cx(row[q],scratch[q])
                    b.bit_store(row[p],True)
                    b.pop_condition()
                b.pop_condition()
                b.x(active[i])
            if i in self.starts:del slot[self.starts[i]]
        assert not slot

    @staticmethod
    def start_of(end,slot,checks):
        return next(lo for lo,hi,j,n in checks if hi==end and j==slot)

    def prepare(self,i):
        b,B=self.b,self.B
        live=self.live[i]
        if i in self.starts:
            j=self.starts[i]
            row=self.tri[i]
            b.bit_store(B[j][j],True)
            b.cx(row[j],B[j][j])
            for k in live:
                if k!=j:
                    b.push_condition(row[k])
                    for p in live:
                        if p!=j:b.cx(B[p][k],B[p][j])
                    b.pop_condition()
        # If e_j belongs to this span, j must be active. A constraint
        # on an inactive endpoint would have excluded e_j.
        j=self.closes[i]
        b.bit_store(self.close,False)
        if j>=0:
            b.cx(B[j][j],self.close)
            for k in live:
                if k!=j:b.bit_store(self.close,False,control=B[j][k])
        b.bit_store(self.sel,False)
        for k in bits(self.col[i]):
            for p in live:b.cx(B[p][k],self.sel[p])
        if j>=0:b.cx(self.close,self.sel[j])

    def drop(self,i):
        j=self.closes[i]
        if j<0:return
        b,B,acc=self.b,self.B,self.acc
        others=[p for p in self.live[i] if p!=j]
        # If a replacement exists, record the first one and its column,
        # then do a single elimination, irrespective of replacement index.
        b.bit_store(self.tmp,False)
        b.bit_store(self.sel,False)
        b.bit_store(self.close,True)
        for k in others:
            b.push_condition(self.close)
            b.cx(B[j][k],self.tmp[k])
            b.pop_condition()
            b.push_condition(self.tmp[k])
            b.bit_store(self.close,False)
            for p in others:b.cx(B[p][k],self.sel[p])
            b.pop_condition()
        for p in others:
            b.push_condition(self.sel[p])
            for k in others:b.cx(B[j][k],B[p][k])
            b.cx(acc[j],acc[p])
            b.pop_condition()
        for k in others:
            b.push_condition(self.tmp[k])
            for t in others:b.cx(B[j][t],B[k][t])
            b.swap(acc[j],acc[k])
            b.pop_condition()
        b.bit_store(B[j],False)
        for p in others:b.bit_store(B[p][j],False)

    def finish(self):
        for reg in reversed(self.owned):
            self.b.bit_store(reg,False)
            self.b.free(reg)

    def cell(self,i,d,v,m,lad):
        from tower_inverse import apply_inplace_linear,rows_from_columns
        from field_tensor import invert_binary_columns
        from narrow_field130 import _selected_parity_ccz
        b=self.b
        self.prepare(i)
        b.push_condition(self.active[i])
        rows,lin=chart()
        inv=tuple(invert_binary_columns(rows_from_columns(rows)))
        apply_inplace_linear(b,d,rows)
        b.x(d)
        first=[lad[k] for k in range(5)]
        for k in range(4):b.init_and(d[2*k],d[2*k+1],first[k])
        def mix():
            # Convert pair five to the trace bit or vice versa.
            for k in bits(lin):b.cx(d[k],first[4])
            if lin.bit_count()&1:b.x(first[4])
            for q in first[:4]:b.cx(q,first[4])
        j=self.closes[i]
        if j>=0:
            b.push_condition(self.close)
            b.swap(self.acc[j],first[4])
            b.pop_condition()
            b.x(self.close)
            b.push_condition(self.close)
        b.init_and(d[8],d[9],first[4])
        mix()
        if j>=0:
            b.pop_condition()
            b.x(self.close)
        for p in self.live[i]:
            b.push_condition(self.sel[p])
            b.cx(first[4],self.acc[p])
            b.pop_condition()
        mix()
        factors=[*first,d[10],d[11]]
        pairs=[(factors[0],factors[1])]+[(lad[4+k],factors[k+1]) for k in range(1,5)]
        for k,(l,r) in enumerate(pairs):b.init_and(l,r,lad[5+k])
        _selected_parity_ccz(b,lad[9],d[11],[v],m)
        for k in reversed(range(5)):b.del_and(*pairs[k],lad[5+k])
        for k in reversed(range(5)):b.del_and(d[2*k],d[2*k+1],first[k])
        b.x(d)
        apply_inplace_linear(b,d,inv)
        b.pop_condition()
        self.drop(i)
