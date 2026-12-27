"""Unary iteration, clean SelectSwap and two-way measurement erasure."""
from .arithmetic import cswap


def setbits(w):
    while w:
        yield (w & -w).bit_length()-1
        w &= w-1


def select(c, address, data, lanes, payload=True):
    """XOR selected block into zeroed words. Address's low bits pick a lane."""
    ell = len(lanes).bit_length()-1
    high = address[ell:]
    if len(lanes) != 1 << ell or not high or len(data) != 1 << len(address):
        raise ValueError("invalid lookup shape")
    # The normalized input cannot have prefix 00, except zero (mapped to zero).
    if any(data[:len(data)//4]):
        raise ValueError("nonzero unreachable quarter")

    def walk(prefix, bits, enable):
        if prefix == 0 and bits <= len(high)-2:
            return
        if bits == 0:
            if payload:
                for j, lane in enumerate(lanes):
                    for i in setbits(data[(prefix << ell) + j]):
                        c.emit("CX", enable, lane[i])
            return
        control = high[bits-1]
        child, = c.allocate()
        c.emit("AND", enable, control, child)
        walk(2*prefix+1, bits-1, child)
        c.emit("CX", enable, child)
        walk(2*prefix, bits-1, child)
        c.emit("CX", enable, child)
        c.emit("AND_DAG", enable, control, child)
        c.free([child])

    walk(1, len(high)-1, high[-1])
    c.emit("X", high[-1])
    walk(0, len(high)-1, high[-1])
    c.emit("X", high[-1])
    for j in range(ell):
        for index in range(0, len(lanes), 2 << j):
            for a, b in zip(lanes[index], lanes[index+(1 << j)]):
                cswap(c, address[j], a, b)


def _onehot(c, address):
    regs = c.allocate(1)
    c.emit("X", regs[0])
    for bit in address:
        child = c.allocate(len(regs))
        for p, q in zip(regs, child):
            c.emit("AND", p, bit, q)
            c.emit("CX", q, p)
        regs += child
    return regs


def erase(c, address, data, lane, payload=True):
    """Measure table bits, then cancel their signs using two small decoders.

    Only used after reversing any swaps; one lane selected by all address bits.
    b0 is reserved for immediate AND_DAG feedback.
    """
    for j, wire in enumerate(lane, 1):
        c.emit("HMR", wire, j)
    c.free(lane)
    mark = len(c.gates)
    split = len(address)//2
    low = _onehot(c, address[:split])
    high = _onehot(c, address[split:])
    decode = c.gates[mark:]
    if payload:
        for i, word in enumerate(data):
            for j in setbits(word):
                c.emit("CZ_IF", low[i % len(low)], high[i >> split], j+1)
    for j in range(1, len(lane)+1):
        c.emit("CHECK", j)
    c.undo(decode)
