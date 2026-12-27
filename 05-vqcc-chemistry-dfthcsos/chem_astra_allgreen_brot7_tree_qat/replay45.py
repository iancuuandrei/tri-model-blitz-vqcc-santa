# SPDX-License-Identifier: Apache-2.0
"""Finish the independently fitted 45-copy words while 48-copy training proceeds."""
from replay import *
assert hash_file('edit45.npz')==json.loads(Path('expected.json').read_text())['edit45.npz']
from refine import process
if not Path('one.dll').exists():
    subprocess.run(['g++','-O3','-std=c++17','-ffast-math','-static','-shared','one.cc','-o','one.dll'],check=True)
process('edit45',price=.09,alias='direct45')
assert hash_file('direct45-measured.npz')==json.loads(Path('expected.json').read_text())['edit45-measured.npz']
print('early independent numerical match',flush=True)
