# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
p=Path('report144.py')
s=p.read_text()
s=s.replace("        f=Path('receipts')/(tag+'.official.json')","""        f=Path('receipts')/(tag+'.official.json')
        alt=Path('receipts')/(tag+'_refined.official.json')
        if alt.exists() and load(alt)['score']<load(f)['score']:
            r['initial_verified_score']=load(f)['score']
            r['initial_verified_ccx']=load(f)['resources']['angles_toffoli_per_pass']
            f=alt
            tag=tag+'_refined';r['tag']=tag""")
s=s.replace(" if Path('release144.csv').exists():", """ stats['peak_cpu_solver_rss_bytes']=max(json.loads(l)['peak_rss'] for l in Path('search_cpu.jsonl').read_text().splitlines())
 assert stats['peak_cpu_solver_rss_bytes']<=1100000000
 if Path('release144.csv').exists():""")
s=s.replace('The first H1 ran the native price and coset routines. Subsequent runs used batched CUDA implementations checked against those routines.', 'H1 ran the native price and coset routines with CUDA matrix and trellis operations. H4full on the 35-copy base and the start of H2B3 used CUDA coset searches tested against coset93.dll. When unrelated GPU use appeared, the device guard stopped the search after saving coupled0 for H2B3. That arm resumed on CPU and the remaining work ran on CPU. The CPU fallback uses the same native parity search with a separately checked five-word minimum-cost routine.')
s=s.replace('Arms far outside the error gates receive shorter restoration runs.', 'Arms whose recovery input exceeded 22.5 mHa of two-body error received shorter restoration runs. The two successful layouts also received independent regrow98 checks. All sub-3,421 CCX layouts missed the 21.5 mHa polish window.')
s=s.replace("Peak Windows working sets were {stats['peak_gpu_rss_bytes']:,} bytes for search and {stats['peak_cpu_rss_bytes']:,} bytes for CPU replay and verification.", "Peak Windows working sets were {stats['peak_gpu_rss_bytes']:,} bytes for the GPU worker, {stats['peak_cpu_solver_rss_bytes']:,} bytes per CPU search process and {stats['peak_cpu_rss_bytes']:,} bytes for CPU replay, compilation and verification.")
s=s.replace('Device-wide samples peaked', 'During our GPU runs device-wide samples peaked')
s=s.replace('Device-wide sampling can miss transient peaks.', 'This total includes other activity. The GPU still showed 2,854 MiB used after our last worker exited. The first compilation gate recorded 0 MiB at 12:37:43 local time. No external process was accessed. Device-wide sampling can miss transient peaks.')
s=s.replace("    md.extend([f\"## {r['tag']} · VERIFIED\"", """    if 'initial_verified_score' in r:
        md.extend([f"The first H1 compilation verified at {r['initial_verified_score']:,.2f} with {r['initial_verified_ccx']:g} CCX. Additional dense-loader seeds reduced the cost by {r['initial_verified_ccx']-r['verified_ccx']:g} CCX on the identical angle table. The selected family passed a fresh native replay, mutation checks and official verification.",''])
    md.extend([f"## {r['tag']} · VERIFIED" """)
p.write_text(s)

