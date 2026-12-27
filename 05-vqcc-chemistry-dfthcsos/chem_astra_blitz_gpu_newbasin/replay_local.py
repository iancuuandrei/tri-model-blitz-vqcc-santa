from pathlib import Path
import os,json,hashlib,sys
import generate
root=Path.cwd()
replay=root/'replay'
replay.mkdir(exist_ok=True)
os.chdir(replay)
generate.run()
report=json.loads(Path('generation.json').read_text())
report['sha256_matched']={p:generate.sha(root/p)==h for p,h in report['sha256'].items()}
print('replay',report['sha256_matched'])
Path('comparison.json').write_text(json.dumps(report,indent=2)+'\n')
