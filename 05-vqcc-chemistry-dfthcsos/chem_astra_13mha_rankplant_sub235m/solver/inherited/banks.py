# SPDX-License-Identifier: Apache-2.0
"""Constants for the 3+8 split."""
from synth import *
NB=153
ALLH=(1<<NB)-1
FREE=[ALLH]+[sum(((i>>b)&1)<<i for i in range(NB)) for b in range(8)]
