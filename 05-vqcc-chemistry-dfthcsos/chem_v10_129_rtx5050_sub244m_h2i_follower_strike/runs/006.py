# SPDX-License-Identifier: Apache-2.0
from tight129 import *
tr129.compiled()
for j in [14,12,10]:
    guard(t)
    tighten(p,j)
    flush()
