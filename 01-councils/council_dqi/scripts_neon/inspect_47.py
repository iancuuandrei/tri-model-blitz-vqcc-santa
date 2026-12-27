import zipfile, csv, io, json
from collections import defaultdict

EZ = zipfile.ZipFile(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip')
SZ = zipfile.ZipFile(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip')

def analyze_charged_paths():
    rows = list(csv.DictReader(io.StringIO(EZ.read('release/detail/charged-paths.csv').decode('utf-8'))))
    by_stage = defaultdict(list)
    for r in rows:
        by_stage[r['stage']].append(r)
    for st in ['extract', 'extract_return', 'terminal', 'terminal_return', 'synthesis', 'synthesis_return', 'converter', 'converter_return']:
        items = by_stage[st]
        agg = defaultdict(lambda: [0, 0.0, 0])
        for r in items:
            p = r['path']
            parts = p.split('>')
            key = '>'.join(parts[-3:]) if len(parts) >= 3 else p
            mean = sum(int(r[k]) for k in ['default_gate_shots','A_gate_shots','B_gate_shots','C_gate_shots','D_gate_shots']) / (5.0 * 102400.0)
            agg[key][0] += int(r['static'])
            agg[key][1] += mean
            agg[key][2] += 1
        top = sorted(agg.items(), key=lambda kv: -kv[1][1])
        tot_s = sum(v[0] for v in agg.values())
        tot_m = sum(v[1] for v in agg.values())
        print(f'\n=== TOP 18 {st} (static={tot_s}, mean={tot_m:.1f}, rows={len(items)}) ===')
        for k, (st_t, mn_t, cnt) in top[:18]:
            print(f'  static={st_t:6d} mean={mn_t:8.1f} (n={cnt:3d})  {k}')

if __name__ == '__main__':
    analyze_charged_paths()
