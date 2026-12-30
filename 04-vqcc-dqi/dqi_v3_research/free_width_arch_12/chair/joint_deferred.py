# SPDX-License-Identifier: Apache-2.0
"""All debts for the same pivot cross the actual phase, using index-only records."""
from joint_small import run
from deferred import late
def execute(dense):
    run('deferred_dense' if dense else 'joint_deferred',late,dense,879,259704,'deferred')
if __name__=='__main__':execute(False)
