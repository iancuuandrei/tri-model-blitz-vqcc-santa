# SPDX-License-Identifier: Apache-2.0
"""Regenerate all admitted improvements using only each track's seed and solver.
The search ledgers select puzzle IDs and modes. No candidate program is read.
"""
from pathlib import Path
import csv, hashlib, json, os, shutil, subprocess, sys
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=HERE.parents[1]
P=ROOT/'data/official/puzzles.csv'
EXE=ROOT/'target/release/elf-calc.exe'
BIN=HERE/'synth.exe'
if not BIN.exists():raise SystemExit('Run build.ps1 first.')
parameters={
    'B1':(0,0,73),'B6':(4300,9,785),'B7':(25700,9,44109),'B10':(0,10,7299),
    'B13':(0,12,185),'B14':(0,11,83721),'B16':(0,14,36729),'B17':(0,15,37123),'A15':(0,13,842),'A18':(9,12,604953),'B18':(4,12,604953)
}
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
expected=json.loads(Path('RESULTS.json').read_text(encoding='utf-8'))
out=HERE/'reproduction';out.mkdir(exist_ok=True)
for a,track in expected['tracks'].items():
    src=HERE/(a+'0.csv')
    if digest(src)!=track['seed_sha256']: raise ValueError('seed mismatch')
    for stage in track['stages']:
        tag=Path(stage['checkpoint']).stem
        rounds,level,seed=parameters[tag]
        rows=list(csv.DictReader(open(tag+'.csv.tsv'),delimiter='\t'))
        for row in rows:
            if int(row['gain'])<=0:continue
            rank=int(row['rank'])
            dest=out/(tag+'-'+row['id']+'.csv')
            args=[BIN,P,src,dest,rounds,level,seed,rank,rank+1,1]
            subprocess.run(list(map(str,args)),check=True)
            src=dest
        if digest(src)!=stage['sha256']:
            raise ValueError(f'Checkpoint mismatch for {tag} produced {digest(src)}. Check the compiler and seed data.')
    dest=out/track['submission']
    shutil.copyfile(src,dest)
    if digest(dest)!=track['sha256']:raise ValueError('final digest mismatch')
    subprocess.run([EXE,'verify','--input',P,'--submission',dest],check=True)
print('Admitted rows were reproduced byte for byte.')




