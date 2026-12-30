# SPDX-License-Identifier: Apache-2.0
"""R30. Integrated test of the optimum 22 public links."""
from complete30 import Full,main
from fusion30 import diagonal
if __name__=='__main__':
    Full.kernel=staticmethod(diagonal)
    main('linked30','fusion30')
