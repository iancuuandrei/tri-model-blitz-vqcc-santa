# SPDX-License-Identifier: Apache-2.0
"""Match every W block update in the six-sweep CPU ablation with all SHL words unchanged."""
from score102 import *
import shutil
checkenv()
folder=HERE/'runs/SHL_match'
folder.mkdir()
src=HERE/'inputs/shl9.npz'
assert digest(src)==json.loads((HERE/'pins.json').read_text())['inputs']['shl9.npz']['sha256']
shutil.copyfile(src,folder/'snap.npz')
ablation=json.loads((HERE/'runs/C_shlCPU/report.json').read_text())
cycles=sum(r['fit']['cycles'] for r in ablation['ledger'])+json.loads((HERE/'runs/C_shlCPU/cpu.json').read_text())['refit']['cycles']
run(['SHL_match'],cycles)
