import math, sys
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
sys.path.insert(0, "/home/andrei/opus55_kickmix")
from dfthcsos import verify as V

shapes = [
    (9, 127, 45, 5), (9, 127, 48, 5), (9, 127, 50, 5), (9, 127, 52, 5), (9, 127, 54, 5), (9, 127, 56, 5),
    (8, 127, 50, 6), (8, 127, 54, 6), (8, 127, 58, 6), (8, 127, 60, 6), (8, 127, 63, 6),
    (8, 118, 50, 7), (8, 118, 54, 7), (8, 118, 58, 7), (8, 118, 62, 7),
    (7, 127, 58, 7), (7, 127, 63, 7),
]
for R, B, C, J in shapes:
    c = V.heuristic_costs(76, R, B, C, 7)
    A = 76 + R * B
    sel = (A - 1).bit_length()
    H = math.ceil(A / 16)
    bq = 11 + sum(1 for m in range(1, H) if m & (m - 1))
    lq = sel + J * 7 + bq
    pers = c["persistent_qubits"] + J * 7
    tmp = max(c["temporary_qubits"], max(0, lq - sel - J * 7))
    Q = pers + tmp
    hT = c["toffoli"]
    print(
        f"({R:2d},{B:3d},{C:2d}) RC={R*C:3d} A={A:4d} sel={sel:2d} H={H:2d} J={J} lQ={lq:3d} | "
        f"Q={Q:3d} hT={hT:5.0f} | @3200={46.86*Q*(hT+6400)/1e6:6.2f}M | "
        f"@3000={46.86*Q*(hT+6000)/1e6:6.2f}M | @2800={46.86*Q*(hT+5600)/1e6:6.2f}M"
    )
