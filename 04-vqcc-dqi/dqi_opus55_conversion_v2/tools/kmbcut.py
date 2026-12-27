# SPDX-License-Identifier: Apache-2.0
"""Prefix / range cuts of a kickmix v2 .kmb that keep the register table (so the verifier interface still resolves).

Built on manwithacat-tools `qhdl_kmb.py` (Apache-2.0, James Barlow): read() memory-maps the streams and write_kmb()
writes a v2 file from arrays. Here the register packets are carried over, so `DQITask`/`run_batches` can address the
syndrome and E registers of a truncated circuit.
"""
import sys
import numpy as np

for _p in ('/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts',
           'D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'):
    sys.path.insert(0, _p)
import qhdl_kmb as K  # noqa: E402


class Cutter:
    def __init__(self, path):
        self.k = k = K.read(path)
        self._cum = {}
        t = k.op_types
        self.tag_ops = np.flatnonzero(t == K.INFO_TAG)
        self._tags = None
        self.registers = [(name, [(is_q, i) for is_q, i, _ in contents]) for name, contents in k.registers]

    def _c(self, key):
        """Lazy int32 prefix counts (index i -> number of matching ops before op i)."""
        if key not in self._cum:
            t = self.k.op_types
            m = {'c3': lambda: (t & 0x30) == 0x30, 'c2': lambda: (t & 0x30) == 0x20, 'c1': lambda: (t & 0x30) == 0x10,
                 'cb': lambda: (t & 0x40) > 0, 'cc': lambda: (t & 0x80) > 0, 'ca': lambda: (t & 0x7F) == 0x13,
                 'ct': lambda: t == K.INFO_TAG}[key]()
            out = np.zeros(len(t) + 1, dtype=np.int32)
            np.cumsum(m, dtype=np.int32, out=out[1:])
            self._cum[key] = out
        return self._cum[key]

    c3 = property(lambda self: self._c('c3'))
    c2 = property(lambda self: self._c('c2'))
    c1 = property(lambda self: self._c('c1'))
    cb = property(lambda self: self._c('cb'))
    cc = property(lambda self: self._c('cc'))
    ca = property(lambda self: self._c('ca'))
    ct = property(lambda self: self._c('ct'))

    def condition_depth_at(self, ops):
        """Condition-stack depth in force at the given op indices (PUSH_CONDITION +1, POP_CONDITION -1)."""
        t = self.k.op_types
        d = np.zeros(len(t) + 1, dtype=np.int32)
        np.cumsum((t == K.PUSH_CONDITION).astype(np.int8) - (t == K.POP_CONDITION).astype(np.int8), dtype=np.int32,
                  out=d[1:])
        return d[np.asarray(ops)]

    @property
    def tags(self):
        if self._tags is None:
            self._tags = self.k.info_tags()
        return self._tags

    def write(self, path, a, b, keep_tags=False):
        k = self.k
        ot = np.array(k.op_types[a:b])
        st = {}
        for n, c in [('qqq0', self.c3), ('qqq1', self.c3), ('qqq2', self.c3), ('qq0', self.c2), ('qq1', self.c2),
                     ('q0', self.c1), ('b0', self.cb), ('bc', self.cc)]:
            st[n] = np.array(k.stream(n)[c[a]:c[b]])
        tags = ()
        if keep_tags:
            tags = [t.encode() for t in self.tags[self.ct[a]:self.ct[b]]]
        else:
            ot = ot[ot != K.INFO_TAG]
        off, _, _ = k.offsets['angles']
        ang = bytes(k.raw[off + 16 * self.ca[a]: off + 16 * self.ca[b]])
        K.write_kmb(path, ot, st, ang, tags, self.registers, num_qubits=k.num_qubits, num_bits=k.num_bits)


if __name__ == '__main__':
    c = Cutter(sys.argv[1])
    print('ops', len(c.k.op_types), 'qubits', c.k.num_qubits, 'bits', c.k.num_bits, 'regs', len(c.registers))
    for i, (op, tag) in enumerate(zip(c.tag_ops.tolist(), c.tags)):
        print(i, op, tag[:160])


def tag_index(cut):
    """Vectorised '@c<k>' / '@r<k>' / '@p<j>' positions: dict kind -> int64 array (index -> op), plus stage tags."""
    k = cut.k
    off, n, _ = k.offsets['info_tags']
    ends = np.frombuffer(k.raw, dtype='<u8', count=n, offset=off).astype(np.int64)
    chars = np.frombuffer(k.raw, dtype=np.uint8, count=int(k.counts['info_tag_chars']), offset=off + 8 * n)
    starts = np.concatenate([[0], ends[:-1]])
    ops = cut.tag_ops
    kind = chars[np.minimum(starts + 1, len(chars) - 1)]
    is_at = chars[starts] == ord('@')
    out = {}
    for ch in 'crp':
        sel = np.flatnonzero(is_at & (kind == ord(ch)))
        # parse decimal numbers after '@x'
        nums = np.zeros(len(sel), dtype=np.int64)
        s0 = starts[sel] + 2
        ln = ends[sel] - s0
        maxlen = int(ln.max()) if len(ln) else 0
        for d in range(maxlen):
            has = ln > d
            dig = chars[np.minimum(s0 + d, len(chars) - 1)].astype(np.int64) - 48
            nums = np.where(has, nums * 10 + dig, nums)
        arr = np.full(int(nums.max()) + 1 if len(nums) else 0, -1, dtype=np.int64)
        arr[nums] = ops[sel]
        out[ch] = arr
    stages = []
    for i in np.flatnonzero(~is_at).tolist():
        stages.append((int(ops[i]), bytes(chars[starts[i]:ends[i]]).decode()))
    out['stages'] = stages
    return out
