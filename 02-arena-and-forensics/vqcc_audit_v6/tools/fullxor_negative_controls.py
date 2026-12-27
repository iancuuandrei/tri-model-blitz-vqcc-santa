# SPDX-License-Identifier: Apache-2.0
"""Negative controls for fullxor_check.py: it must reject (1) a swapped loader and
(2) a target-to-target CX between word registers appended to one loader."""
import io, json, subprocess, sys, tempfile, zipfile
from pathlib import Path
import kickmix as km
src, out, checker = sys.argv[1], sys.argv[2], sys.argv[3]
z = zipfile.ZipFile(src)
files = {Path(n).name: z.read(n) for n in z.namelist() if not n.endswith('/')}
res = {}
def run(tag, fam):
    d = Path(tempfile.mkdtemp(prefix=tag))
    for n, b in fam.items():
        (d / n).write_bytes(b)
    o = d / 'r.json'
    subprocess.run([sys.executable, '-B', checker, str(d), str(o), '--reps', '1'], check=True, capture_output=True)
    r = json.loads(o.read_text())
    res[tag] = dict(total_shots=r['total_shots'], total_failures=r['total_failures'], full_xor_pass=r['full_xor_pass'],
                    failing_loaders={k: v for k, v in r['per_loader'].items() if v['value'] + v['workspace'] + v['phase'] + v['selection']})
# (1) swapped loader
fam = dict(files); fam['angle_k_1.kmb'], fam['angle_k_2.kmb'] = files['angle_k_2.kmb'], files['angle_k_1.kmb']
run('swap_1_2', fam)
# (2) appended target-to-target CX word_0[0] -> word_1[0] in loader 3 (invisible only if word_0[0] is always 0)
d = Path(tempfile.mkdtemp(prefix='t2t'))
(d / 'a.kmb').write_bytes(files['angle_k_3.kmb'])
c = km.Circuit.from_file(str(d / 'a.kmb'), format='kmb')
regs = c.register_data
c.to_file(str(d / 'a.kmx'), format='kmx')
txt = (d / 'a.kmx').read_text().rstrip('\n') + f"\nCX q{regs['word_0'][0].id} q{regs['word_1'][0].id}\n"
(d / 'b.kmx').write_text(txt)
km.Circuit.from_file(str(d / 'b.kmx'), format='kmx').to_file(str(d / 'b.kmb'), format='kmb')
fam = dict(files); fam['angle_k_3.kmb'] = (d / 'b.kmb').read_bytes()
run('target_to_target_cx_k3', fam)
json.dump(res, open(out, 'w'), indent=2); print(json.dumps(res, indent=2))
