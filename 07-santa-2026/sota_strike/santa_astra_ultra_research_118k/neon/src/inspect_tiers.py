import csv, json, math
from collections import Counter, defaultdict

ROOT = r'D:\tri-model-blitz\03-santa-2026-elf-calc'
puzzles = {
    r['id']: {
        'starts': json.loads(r['starting_values']),
        'targets': json.loads(r['targets']),
        'limit': int(r['value_limit']),
        'K': int(r['registers']),
    }
    for r in csv.DictReader(open(ROOT + r'\data\official\puzzles.csv'))
}
subs = {
    r['id']: json.loads(r['program'])
    for r in csv.DictReader(open(ROOT + r'\sota_strike\santa_astra73_shared_dag_sub122k\submission_best_frontier.csv'))
}

for pid in ['scored_0844', 'scored_0031', 'scored_1000', 'scored_0140', 'scored_0098', 'scored_0051']:
    p = puzzles[pid]
    prog = subs[pid]
    Lbits = math.log2(p['limit'])
    regs = [None] * p['K']
    rn = [None] * p['K']
    nodes = []
    ts = set(p['targets'])
    for i, v in enumerate(p['starts']):
        regs[i] = v
        rn[i] = i
        nodes.append((i, v, 'START', -1, -1, v in ts))
    for st, (op, r1, r2, rd) in enumerate(prog):
        a, b = regs[r1], regs[r2]
        p1, p2 = rn[r1], rn[r2]
        v = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a // b
        idx = len(nodes)
        nodes.append((idx, v, op, p1, p2, v in ts))
        regs[rd] = v
        rn[rd] = idx
    print(f'=== {pid} (m={len(ts)}, Lbits={Lbits:.1f}, len={len(prog)}) ===')
    s_ops, m_ops, h_ops = Counter(), Counter(), Counter()
    h_mul_bits = []
    m_mul_bits = []
    m_add_src = Counter()
    for idx, v, op, p1, p2, ist in nodes[len(p['starts']):]:
        b = math.log2(v)
        if b < Lbits / 3:
            s_ops[op] += 1
        elif b < 2 * Lbits / 3:
            m_ops[op] += 1
            if op == '*':
                m_mul_bits.append((round(math.log2(nodes[p1][1]), 1), round(math.log2(nodes[p2][1]), 1)))
            elif op in ('+', '-'):
                b1, b2 = math.log2(nodes[p1][1]), math.log2(nodes[p2][1])
                c = lambda x: 'S' if x < Lbits / 3 else ('M' if x < 2 * Lbits / 3 else 'H')
                m_add_src[''.join(sorted([c(b1), c(b2)]))] += 1
        else:
            h_ops[op] += 1
            if op == '*':
                h_mul_bits.append((round(math.log2(nodes[p1][1]), 1), round(math.log2(nodes[p2][1]), 1)))
    print('  S ops:', dict(s_ops), 'M ops:', dict(m_ops), 'H ops:', dict(h_ops))
    print('  M +/- input tiers:', dict(m_add_src))
    print('  H-mul factor bit pairs (first 12):', h_mul_bits[:12])
    # For each target, look at its residual when subtracting the largest-bit operand
    t_res_bits = []
    for idx, v, op, p1, p2, ist in nodes[len(p['starts']):]:
        if ist and op in ('+', '-'):
            v1, v2 = nodes[p1][1], nodes[p2][1]
            small_v = min(v1, v2)
            t_res_bits.append(round(math.log2(small_v), 1))
    t_res_bits.sort()
    print('  Target add/sub smaller-operand bits (min/med/max):',
          t_res_bits[0] if t_res_bits else None,
          t_res_bits[len(t_res_bits)//2] if t_res_bits else None,
          t_res_bits[-1] if t_res_bits else None,
          'count=', len(t_res_bits))
    if pid in ('scored_0844', 'scored_0031'):
        print('  First 60 nodes:')
        for idx, v, op, p1, p2, ist in nodes[:60]:
            tag = '[T]' if ist else ''
            print(f'    N{idx:3d}: {op:5s} N{p1:3d},N{p2:3d} = {v:20d} ({math.log2(v):4.1f}b) {tag}')
