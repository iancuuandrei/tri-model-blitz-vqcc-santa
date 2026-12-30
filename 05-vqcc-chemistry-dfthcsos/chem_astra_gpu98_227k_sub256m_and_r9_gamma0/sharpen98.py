# SPDX-License-Identifier: Apache-2.0
"""Search ordinary leaders one at a time and replay the aggregate after each pass."""
from queue96 import *
def main():
    arm=sys.argv[1]
    d=D/'arms'/arm
    proof=json.loads((d/'proof.json').read_text())
    rows=[r for r in proof['rows'] if r['k'] and r['m']==30 and r['ccx']>270]
    tasks=[(arm+'_terminal_'+str(r['k']),['leader96.py',arm,r['k']]) for r in sorted(rows,key=lambda a:-a['ccx'])]
    queue(tasks,int(sys.argv[2]))
    if run(arm+'_gather_terminal',['batch96.py','arms/'+arm,'gather']):raise ValueError(arm)
    print(arm,'terminal',json.loads((d/'proof.json').read_text())['ccx'])
if __name__=='__main__':main()
