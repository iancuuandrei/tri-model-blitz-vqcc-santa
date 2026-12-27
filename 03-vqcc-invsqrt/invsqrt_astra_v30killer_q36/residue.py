# SPDX-License-Identifier: Apache-2.0
from emit import *
def rebuild(c,inputs,target):
    emit_cuts(c,[inputs[6],inputs[5]]+inputs[4::-1],target,program('c1')['cuts'])

