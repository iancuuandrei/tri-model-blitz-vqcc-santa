# SPDX-License-Identifier: Apache-2.0
import guard143 as g
import os,json,hashlib
from pathlib import Path
assert Path.cwd()==g.WORK_DIR
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for t in iter(lambda:f.read(65536),b''):h.update(t)
 return h.hexdigest()
dest=Path('SHA256SUMS.txt')
receipt=Path('logs/manifest_peak.json')
def inventory():
 return sorted((p for p in Path('.').rglob('*') if p.is_file() and p not in [dest,receipt] and '_tmp' not in p.parts),key=lambda p:p.as_posix())
paths=inventory()
lines=[digest(p)+'  '+p.as_posix() for p in paths]
assert len(lines)==len(set(lines))==len(inventory())
assert all(digest(Path(s[66:]))==s[:64] for s in lines)
for j in range(3):
 probe=('\n'.join(lines)+'\n').encode().decode().splitlines()
 assert probe==lines
 del probe
receipt.write_text(json.dumps(dict(pid=os.getpid(),files_cross_checked=len(lines),peak_rss_bytes=g.peak_rss_bytes()))+'\n',encoding='utf-8')
lines.append(digest(receipt)+'  '+receipt.as_posix())
dest.write_text('\n'.join(lines)+'\n',encoding='utf-8')
assert dest.read_text().splitlines()==lines
for _ in range(5):
 peak=g.peak_rss_bytes()
 if peak==json.loads(receipt.read_text())["peak_rss_bytes"]:break
 receipt.write_text(json.dumps(dict(pid=os.getpid(),files_cross_checked=len(lines)-1,peak_rss_bytes=peak))+"\n",encoding="utf-8")
 lines[-1]=digest(receipt)+"  "+receipt.as_posix()
 dest.write_text("\n".join(lines)+"\n",encoding="utf-8")
assert g.peak_rss_bytes()==json.loads(receipt.read_text())["peak_rss_bytes"]
print(len(lines),digest(dest),g.peak_rss_bytes())
for s in lines:
 if s[66:] in ['REPORT.md','results.json','reordered_mapping.json','tree_stiffpack.npy','price_table_softleader_v150.json','candidate_stiffpack.npz']:print(s)

