import zipfile, csv, io
from collections import defaultdict

ez = zipfile.ZipFile(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip')
rows = list(csv.DictReader(io.StringIO(ez.read('release/accounting/charge_paths.csv').decode('utf-8'))))
print('columns:', list(rows[0].keys()), 'rows:', len(rows))
by_st = defaultdict(list)
for r in rows:
    by_st[r['stage']].append(r)
for st in sorted(by_st):
    tot = sum(int(r['charged_static']) for r in by_st[st])
    print(f'  stage {st:20s}: static={tot:7d}, rows={len(by_st[st])}')
for st in ['terminal', 'terminal_return', 'synthesis', 'synthesis_return']:
    items = sorted(by_st[st], key=lambda x: -int(x['charged_static']))
    print(f'\n=== TOP 25 {st} ===')
    for it in items[:25]:
        print(f"  static={int(it['charged_static']):5d}  {it['source_path'][-120:]}")
