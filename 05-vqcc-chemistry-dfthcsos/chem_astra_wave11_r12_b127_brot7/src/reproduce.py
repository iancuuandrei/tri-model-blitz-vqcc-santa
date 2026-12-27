# SPDX-License-Identifier: Apache-2.0
"""Single-entry cold replay. The evidence archive is never opened."""
import sys
from extended import extension,stage,run
from rebuild import src,work,compare
def produce(mode):
    if mode=='controls':
        stage('wide')
        stage('research')
        stage('cycles')
        extension('alternate')
        extension('tests')
    elif mode=='prices':
        run('price','fin48 norm','norm')
        run('measure','norm0 norm1 norm2','normjoint')
    elif mode=='live':
        extension('live')
        run('measure','v1','check-live')
    elif mode=='bounds':
        run('blockfloor','clean160-best','floorbest')
    elif mode=='finish':
        run('readback','fin-metrics fin45-joint fin46-joint fin47-joint fin48-joint fin48-best clean160-best norm0-joint norm1-joint norm2-joint','fin-metrics')
        stage('read')
        compare()
    else:extension(mode)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions enabled')
    for op in sys.argv[1:] or ['inputs','base','local','direct','deep','accuracy','prices','finish']:
        produce(op)

