import csv, os, json, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import *
close, won = set(), set()
for f in ['logs/pipe_dag1.tsv', 'logs/pipe_dag2.tsv', 'logs/pipe_mixed1.tsv']:
    if not os.path.exists(f): continue
    for r in csv.DictReader(open(f), delimiter='\t'):
        o, b = int(r['ours']), int(r['base'])
        if o > 10**9: continue
        if o < b: won.add(r['id'])
        elif o <= b * 1.06: close.add(r['id'])
close -= won
open('out/ids_close3.txt', 'w').write('\n'.join(sorted(close)))
open('out/ids_won3.txt', 'w').write('\n'.join(sorted(won)))
print(len(close), len(won))
