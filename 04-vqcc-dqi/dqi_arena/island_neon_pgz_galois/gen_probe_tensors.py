"""Generate test tensors for:
1. F_2[t]/(t^4), F_2[t]/(t^5), F_2[t]/(t^6)
2. F_4[t]/(t^2), F_4[t]/(t^3)
3. I_2 x F_8  (6 x 3 x 6, naive 12 -> lift step in tower inverter!)
4. I_2 x F_64 (12 x 6 x 12, naive 30 -> lift step in tower inverter!)
5. GF(2^12) mod 0x1053 (12 x 12 x 12)
"""
def gf_mul(a, b, n, mod):
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << n):
            a ^= mod
        b >>= 1
    return res

def write_tensor(path, n0, n1, n2, T):
    with open(path, "w") as f:
        f.write(f"{n0} {n1} {n2}\n")
        for i in range(n0):
            f.write(" ".join(f"{T[i][j]:x}" for j in range(n1)) + "\n")

# 1. F_2[t]/(t^k)
for k in (4, 5, 6):
    T = [[(1 << (i + j)) if (i + j) < k else 0 for j in range(k)] for i in range(k)]
    write_tensor(f"t_f2_tk{k}.txt", k, k, k, T)

# 2. F_4[t]/(t^k) for k=2, 3 (dim = 2k)
for k in (2, 3):
    n = 2 * k
    T = [[0] * n for _ in range(n)]
    for i in range(n):
        ti, bi = i // 2, 1 << (i % 2)
        for j in range(n):
            tj, bj = j // 2, 1 << (j % 2)
            if ti + tj < k:
                prod = gf_mul(bi, bj, 2, 0x7)
                T[i][j] = prod << (2 * (ti + tj))
    write_tensor(f"t_f4_tk{k}.txt", n, n, n, T)

# 3. I_2 x F_8: inputs (a, b) in F_8^2 (6 bits), u in F_8 (3 bits) -> (a*u, b*u) (6 bits)
T = [[0] * 3 for _ in range(6)]
for i in range(6):
    blk, bi = i // 3, 1 << (i % 3)
    for j in range(3):
        prod = gf_mul(bi, 1 << j, 3, 0xB)
        T[i][j] = prod << (3 * blk)
write_tensor("t_i2_f8.txt", 6, 3, 6, T)

# 4. I_2 x F_64: inputs (a, b) in F_64^2 (12 bits), u in F_64 (6 bits) -> (a*u, b*u) (12 bits)
T = [[0] * 6 for _ in range(12)]
for i in range(12):
    blk, bi = i // 6, 1 << (i % 6)
    for j in range(6):
        prod = gf_mul(bi, 1 << j, 6, 0x43)
        T[i][j] = prod << (6 * blk)
write_tensor("t_i2_f64.txt", 12, 6, 12, T)

# Also build rank-30 seed for I_2 x F_64 from best_gf6.txt!
gf6 = []
with open("best_gf6.txt") as f:
    for line in f:
        p = line.split()
        if len(p) == 3:
            gf6.append(tuple(int(x, 16) for x in p))
with open("seed_i2_f64_30.txt", "w") as f:
    for u, v, w in gf6:
        f.write(f"{u:03x} {v:03x} {w:03x}\n")
    for u, v, w in gf6:
        f.write(f"{(u << 6):03x} {v:03x} {(w << 6):03x}\n")

# 5. GF(2^12) mod 0x1053
T = [[gf_mul(1 << i, 1 << j, 12, 0x1053) for j in range(12)] for i in range(12)]
write_tensor("t_gf12.txt", 12, 12, 12, T)

# 6. GF(2^9) mod 0x211 (x^9+x^4+1) and GF(2^10) mod 0x409 (x^10+x^3+1)
#Wait: also check F_2[x]/(x^5) and F_2[x]/(x^6) and GF(2^8)
T8 = [[gf_mul(1 << i, 1 << j, 8, 0x11B) for j in range(8)] for i in range(8)]
write_tensor("t_gf8.txt", 8, 8, 8, T8)
print("Wrote all probe tensors!")
