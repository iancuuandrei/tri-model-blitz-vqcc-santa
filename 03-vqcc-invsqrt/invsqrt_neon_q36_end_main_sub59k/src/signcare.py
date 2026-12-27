# SPDX-License-Identifier: Apache-2.0
from ladder import *
for name,sig in signs().items():
    v,z,o=compact(*sig)
    print(z,*v,o)
