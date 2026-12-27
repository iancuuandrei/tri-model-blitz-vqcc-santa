# SPDX-License-Identifier: Apache-2.0
# Modified for build 63. Keep the public U unchanged and maximize the
# number of admissible projected charts under the exact placement constraint.
def optimize(options,field):
    from chart63 import schedule
    return schedule(options)
