# SPDX-License-Identifier: Apache-2.0
"""Exact 10-bit selector diagnostic, with both top bits equal in every word."""
from finish import finish
from signfold import go
from compile import run
from prove import run as prove
if __name__=='__main__':
    finish('sevenlow')
    go('sevenlow-measured','lowcenter')
    run('lowcenter','low46',4,[])
    prove('low46')
    run('lowcenter','low37',3,[])
    prove('low37')
