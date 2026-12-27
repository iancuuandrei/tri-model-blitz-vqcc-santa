import time
from km_core import solve_pebble_dp

def count_tree(n, s):
    t0 = time.perf_counter()
    c, pol = solve_pebble_dp(n, s)
    t_dp = time.perf_counter() - t0
    memo = {}
    def dfs(v, p, d):
        if v == n and p == 0 and d == 0:
            return 1
        key = (v, p, d)
        if key in memo:
            return memo[key]
        k, pos = pol[key]
        def settle(pp, dd):
            return dd & ~pp & ~(pp << 1) & ~1
        if k == "P":
            p2 = p | (1 << pos); v2 = max(v, pos + 1)
            r = 1 + dfs(v2, p2, settle(p2, d))
        elif k == "E":
            p2 = p & ~(1 << pos)
            r = 1 + dfs(v, p2, settle(p2, d))
        else:
            p2 = p & ~(1 << pos)
            r = 1 + dfs(v, p2, settle(p2, d)) + dfs(v, p2, settle(p2, d | (1 << pos)))
        memo[key] = r
        return r
    return c, t_dp, dfs(0, 0, 0)

for ns in [(5, 2), (6, 2), (7, 2), (8, 2), (7, 3), (8, 3), (9, 3), (10, 3), (11, 3), (9, 4), (10, 4), (11, 4)]:
    c, td, nodes = count_tree(*ns)
    print(f"({ns[0]:2d}, {ns[1]}): Tof={c:7.3f}, dp={td:6.3f}s, tree_nodes={nodes:,d}", flush=True)
