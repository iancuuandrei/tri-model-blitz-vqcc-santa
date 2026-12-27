# SPDX-License-Identifier: Apache-2.0
"""Write source.zip (generators, analysis, chosen plans; no KMB, no binaries) and SHA256SUMS.txt."""
import hashlib, zipfile, sys, json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
name = sys.argv[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
src = root / 'source.zip'
keep = []
for pat in ['README.md', 'RESULTS.json', 'base/*.py', 'base/*.sh', 'base/*.cc', 'base/LICENSE', 'base/NOTICE',
            'base/vendor/**/*', 'base/plans_baseline/*.plan', 'base/plans_baseline/plan.json', 'eg/*.py',
            'runs/*.sh', 'runs/choices_*.json', 'runs/gauge_evidence.json', 'runs/r38/results.jsonl',
            f'subs/{name}_plans/*.plan', f'subs/{name}_plans/choices.json', f'subs/{name}.proof.json',
            f'subs/{name}.receipt.json', f'subs/{name}.*.json', f'subs/{name}.verify.log', f'subs/{name}.negative.json']:
    keep += [p for p in root.glob(pat) if p.is_file()]
keep = sorted(set(keep))
with zipfile.ZipFile(src, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in keep:
        info = zipfile.ZipInfo(str(p.relative_to(root)).replace('\\', '/'), (2026, 12, 25, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o100644 << 16
        z.writestr(info, p.read_bytes())
sums = [f'{sha(src)}  source.zip', f'{sha(root / "subs" / (name + ".zip"))}  subs/{name}.zip']
for p in sorted((root / 'subs' / name).iterdir()):
    sums.append(f'{sha(p)}  subs/{name}/{p.name}')
(root / 'SHA256SUMS.txt').write_text('\n'.join(sums) + '\n')
print(len(keep), 'files in source.zip'); print('\n'.join(sums))
