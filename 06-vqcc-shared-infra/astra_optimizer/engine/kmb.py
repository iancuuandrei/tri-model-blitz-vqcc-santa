"""Kickmix v2 serializer. A logical gradient is lowered to native Z_POWs."""
from struct import pack
import math


def encode(c):
    c.check.finish()
    p = [bytearray() for _ in range(12)]
    p[0].extend(pack("<II", 1, len(c.x)) + b"x")
    for t in c.x:
        p[0].extend(pack("<I", t + 0x80000000))
    p[11].extend(bytes(8))
    max_q, max_b, rotations, ts = len(c.x)-1, -1, 0, 0

    def append(op, *qubits, bit=None, cond=None, angle=None):
        nonlocal max_q, max_b, rotations, ts
        p[1].append(op)
        max_q = max(max_q, *qubits)
        start = (0, 7, 5, 2)[len(qubits)]
        for col, t in enumerate(qubits, start):
            p[col].extend(pack("<I", t))
        for index, value in [(8, bit), (9, cond)]:
            if value is not None:
                p[index].extend(pack("<I", value))
                max_b = max(max_b, value)
        if angle is not None:
            # Z_POW text uses half-turns. Binary payload stores full turns.
            p[10].extend(pack("<QQ", 0, angle % (1 << 64)))
            if angle % (1 << 61):
                rotations += 1
            elif angle % (1 << 62):
                ts += 1

    for g in c.gates:
        op = g[0]
        if op in ("ALLOC", "FREE", "CHECK"):
            continue
        if op == "PG":
            for j, t in enumerate(g[1:]):
                append(0x13, t, angle=1 << (65 - len(g) + j))
        elif op == "AND_DAG":
            append(0x50, g[3], bit=0)
            append(0xa0, g[1], g[2], cond=0)
        elif op == "HMR":
            append(0x50, g[1], bit=g[2])
        elif op == "CZ_IF":
            append(0xa0, g[1], g[2], cond=g[3])
        elif op in ("T", "TDG", "RZ"):
            append(0x13, g[1], angle=g[2] if op == "RZ" else (1 if op == "T" else -1) << 61)
        else:
            append({"X": 0x11, "CX": 0x21, "AND": 0x31, "CCX": 0x31}[op], *g[1:])

    magic = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    header = pack("<16s4I9Q", magic, 2, max_q+1, max_b+1, 1, len(p[1]),
                  *(len(p[j])//4 for j in (2, 5, 7, 8, 9)), len(p[10])//16, 0, 0)
    binary = header + b"".join(pack("<QQ", j, len(v)) + v for j, v in enumerate(p))
    stats = dict(Q_peak=max_q+1, N_Toffoli=len(p[2])//4, exact_T_angles=ts,
                 fine_rotations=rotations, instructions=len(p[1]))
    return binary, stats


def price(stats, min_slack):
    """Paper's real-valued synthesis heuristic, separate from logical counts."""
    n = stats["fine_rotations"]
    if min_slack <= 0:
        raise ValueError("no error margin")
    t = stats["exact_T_angles"]
    if n:
        t += n * (0.56 * math.log2(n / (math.pi * min_slack)) + 5.3)
    return dict(stats, N_T_modeled=t,
                C_fusion_modeled=stats["Q_peak"] * (stats["N_Toffoli"] + t/4))


def text_format(c):
    """Emit the same native circuit as KMX, with exact finite decimals."""
    from decimal import Decimal, localcontext

    def power(t, ticks):
        with localcontext() as ctx:
            ctx.prec = 100
            exponent = format(Decimal(ticks)/(1 << 63), "f")
            return f"Z_POW q{t} {exponent}" + ("" if "." in exponent else ".0")

    for t in c.x:
        yield f"APPEND_TO_REGISTER q{t} r0"
    yield 'REGISTER r0 "x"'
    for g in c.gates:
        op = g[0]
        if op in ("ALLOC", "FREE", "CHECK"):
            continue
        if op == "PG":
            for j, t in enumerate(g[1:]):
                yield power(t, 1 << (65-len(g)+j))
        elif op == "AND_DAG":
            yield f"HMR q{g[3]} b0"
            yield f"CZ q{g[1]} q{g[2]} if b0"
        elif op == "HMR":
            yield f"HMR q{g[1]} b{g[2]}"
        elif op == "CZ_IF":
            yield f"CZ q{g[1]} q{g[2]} if b{g[3]}"
        elif op in ("T", "TDG", "RZ"):
            yield power(g[1], g[2] if op == "RZ" else (1 if op == "T" else -1) << 61)
        else:
            yield ("CCX" if op == "AND" else op) + "".join(f" q{t}" for t in g[1:])
