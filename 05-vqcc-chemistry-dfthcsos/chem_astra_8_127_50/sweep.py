# SPDX-License-Identifier: Apache-2.0
"""Fixed schedules for the target shapes. The 9x127x45 control is also refitted."""
from train import train
from pathlib import Path
import sys
runs=[
    (8,127,50,'primary_cont.npz','main',7,180,30,3,7.e-8),
    (8,127,51,'main_cont.npz','extra',7,160,29,3,6.e-8),
    (8,128,48,'main_cont.npz','wide',7,165,27,3,6.e-8),
    (9,127,45,'public','relax',0,160,0,3,0.),
    (9,127,44,'slim_fix.npz','thin',5,200,30,3,4.e-8)]
for row in runs:
    if len(sys.argv)>1 and row[4] not in sys.argv[1:]: continue
    train(*row)
