# SPDX-License-Identifier: Apache-2.0
"""Bind concrete Windows search results to the emitter and compare them on rebuild."""
from pathlib import Path
import ast,json,argparse
def witness(log):
    lines=Path(log).read_text().splitlines()
    def table(label):
        row,=[s for s in lines if label in s]
        return ast.literal_eval(row.split("witness=")[1])
    return dict(cross=table('GF(16) R=5'),outer=table('outer2x2 flip-graph'))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('log');a.add_argument('--initial',action='store_true')
    r=a.parse_args()
    file=Path('witness.json')
    data=json.dumps(witness(r.log),indent=2)+'\n'
    if r.initial:
        with file.open('x',newline='\n') as f:f.write(data)
    assert file.read_text()==data
    print('Exact GF16 cross and GF4 outer witnesses matched')

