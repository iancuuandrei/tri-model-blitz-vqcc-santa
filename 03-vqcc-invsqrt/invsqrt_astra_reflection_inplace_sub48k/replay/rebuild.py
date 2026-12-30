# SPDX-License-Identifier: Apache-2.0
"""Build a frozen pair from source without consuming a circuit, phase cache or raw answer table."""
from pathlib import Path
import json,sys,hashlib
from fuse import make,export
from nativepack import save
from narrow import render
def get(path):return json.loads(Path(path).read_text())
def main():
    conf=get('config.json')
    name='n'+'_'.join(map(str,conf['spec']))
    fit=get(name+'_33.json')
    assert conf['spec']==fit['spec'] and fit['margin']>0
    export(make(**conf),fit)
    save('invsqrt')
    if '--both' in sys.argv or '--all' in sys.argv:
        render()
        save('q36')
    if '--all' in sys.argv:
        render(35)
        save('q35')
if __name__=='__main__':main()
