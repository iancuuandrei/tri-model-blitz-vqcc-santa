# SPDX-License-Identifier: Apache-2.0
"""Fresh source-only compiler workspace. No saved IR, measurements or netlist positions."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parent
def run(*a):
    subprocess.run([sys.executable,'-B',*a],cwd=ROOT,check=True)
if __name__=='__main__':
    os.chdir(ROOT)
    assert sys.version_info[:2]==(3,13) and __debug__
    for f in ('tmp','receipts'):Path(f).mkdir(exist_ok=True)
    if Path('stack').exists():raise RuntimeError('Use a clean source extraction')
    run('cache_text.py')
    run('prepare.py','stack','--early')
    run('init_stack.py','stack')
    run('stack_config.py')
    run('wave3_config.py')

