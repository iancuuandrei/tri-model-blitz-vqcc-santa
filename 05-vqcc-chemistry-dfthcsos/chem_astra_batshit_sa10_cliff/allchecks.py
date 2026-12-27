# SPDX-License-Identifier: Apache-2.0
"""Run the official tensor routine on every final quantized candidate."""
from screen import *
def main():
    refdata=load()
    digests=json.loads(Path('inputs.json').read_text())
    for name in ['official_tei.npy','official_small.npz']:assert sha(name)==digests[name]
    todo=sorted(Path().glob('*_scaled.npz'))+sorted(Path().glob('*_joint.npz'))+sorted(Path().glob('*_direct*.npz'))
    for path in todo:
        prev=path.with_suffix('.screen.json')
        if prev.exists() and json.loads(prev.read_text())['sha256']==sha(path):continue
        if '_joint' in path.name:
            if not path.with_suffix('.json').exists():continue
            bits=int(re.search(r'_d([0-9]+)_joint',path.name).group(1))
        elif '_scaled' in path.name:bits=int(re.search(r'_b([0-9]+)_scaled',path.name).group(1))
        else:bits=int(re.search(r'_direct([0-9]+)',path.name).group(1))
        screen(path,bits,refdata)
if __name__=='__main__':main()

