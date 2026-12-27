# SPDX-License-Identifier: Apache-2.0
"""Fixed-draw control comparing the two source variants, independent of file hashes."""
import argparse, json, os, sys
from pathlib import Path
import dqi_fast_rank as rank
ROOT=Path(__file__).resolve().parent
def member(x):return ROOT/(ROOT/x/'post_0_8.done').read_text().strip()
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,default=1,choices=[1,2,3])
    ap.add_argument('--draws',type=int,default=3)
    ap.add_argument('--n',type=int,default=32)
    a=ap.parse_args()
    base=member('hybrid')
    v2=member('early')
    results=ROOT/'receipts'/f'paired-{a.draws}'
    results.mkdir(exist_ok=True,parents=True)
    profile=results/('profile-'+rank.sha256_file(base)[:12]+'.json')
    if not profile.exists():
        rank.main(['profile','--base',str(base),'--out',str(results),'--draws',str(a.draws),'--threads',str(a.threads)])
    rank.main(['rank','--base',str(base),'--candidate',str(v2),'--profile',str(profile),
               '--n',str(a.n),'--threads',str(a.threads),'--out',str(results/'rank.json')])
