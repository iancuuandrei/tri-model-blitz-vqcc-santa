"""Higher-level emitted blocks: +/- row accumulation (multiplication without gating ANDs),
one-hot decoders and measured QROM unloading."""
import numpy as np
from rsim import Tape
import rarith as R


def pm_rows(t: Tape, W, A, rows, grow=True):
    """Signed accumulation  W += sum_b (2*c_b-1) * (A[lo_b:] << off_b)   (two's complement).

    rows = [(ctrl_wire, lo, off)].  One adder per row, no gating ANDs (free conditional
    complement).  With grow=True the window is sign-extended just enough for each row, so a
    row costs (addend width + 1) ANDs.  Returns (W, log) ; undo with pm_rows_undo."""
    log = []
    for ctrl, lo, off in rows:
        addend = A[lo:]
        ext = []
        if grow:
            need = off + len(addend) + 2
            while len(W) < need:
                q = t.new()
                src = W[-1] if W else None
                if src is not None:
                    t.cx(src, q)
                W.append(q)
                ext.append((q, src))
        seg = W[off:]
        t.x(ctrl)
        for q in seg:
            t.cx(ctrl, q)
        R.add(t, seg, addend)
        for q in seg:
            t.cx(ctrl, q)
        t.x(ctrl)
        log.append((ctrl, lo, off, ext))
    return W, log


def pm_rows_undo(t: Tape, W, A, log):
    for ctrl, lo, off, ext in reversed(log):
        addend = A[lo:]
        seg = W[off:]
        for q in seg:               # inverse: subtract when ctrl=1, add when ctrl=0
            t.cx(ctrl, q)
        R.add(t, seg, addend)
        for q in seg:
            t.cx(ctrl, q)
        for q, src in reversed(ext):
            if src is not None:
                t.cx(src, q)
            assert W[-1] == q
            W.pop()
            t.free(q)
    return W


def onehot(t: Tape, bits):
    """One-hot decode of k = len(bits) wires on exactly 2^k wires: 2^k - 2 ANDs as emitted
    (2^k - k - 1 is possible), measured uncompute is free."""
    outs = [None]
    log = []
    # outs[v] = wire equal to [value of processed bits == v]; None means constant 1
    for b in bits:
        nxt = []
        for v, w in enumerate(outs):
            if w is None:
                hi = t.new(); t.cx(b, hi)
                lo = t.new(); t.cx(b, lo); t.x(lo)
                log.append(("copy", hi, lo, b))
            else:
                hi = t.and_(w, b)
                t.cx(hi, w)                    # parent wire becomes the low child in place
                lo = w
                log.append(("and", hi, lo, w, b))
            nxt.append((lo, hi))
        new = [None] * (2 * len(outs))
        for v, (lo, hi) in enumerate(nxt):
            new[v] = lo
            new[v + len(outs)] = hi
        # parents stay allocated (needed for free uncompute); track them in log
        outs = new
    return outs, log


def onehot_undo(t: Tape, log):
    for item in reversed(log):
        if item[0] == "copy":
            _, hi, lo, b = item
            t.x(lo); t.cx(b, lo); t.free(lo)
            t.cx(b, hi); t.free(hi)
        else:
            _, hi, lo, w, b = item
            t.cx(hi, w)                        # restore the parent
            t.unand(hi, w, b)


def qrom_unload(t: Tape, addr, table, targets):
    """Measurement-based unload of targets == table[addr] (asserted).  The X-basis outcomes
    leave a phase (-1)^{F[addr]}; it is repaid with CZs between two one-hot halves of the
    address, so the only Toffolis are the two half decoders (emitted for real here)."""
    p = len(addr)
    val = t.read_int(addr)
    for lo in range(0, len(targets), 30):          # compare in 30-bit chunks
        chunk = targets[lo:lo + 30]
        tab = np.asarray([(int(v) >> lo) & ((1 << len(chunk)) - 1) for v in table],
                         dtype=np.int64)[val]
        assert np.array_equal(t.read_int(chunk), tab), "QROM unload: targets do not hold the table"
    for q in targets:                # HMR: the wires are clean and reusable at once
        t.w[q][:] = 0
        t.free(q)
    h = p // 2
    o1, l1 = onehot(t, addr[:h])
    o2, l2 = onehot(t, addr[h:])
    # (free CZ network between o1 and o2 goes here)
    onehot_undo(t, l2)
    onehot_undo(t, l1)
