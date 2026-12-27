# SPDX-License-Identifier: Apache-2.0
from rebuild import run,sys,stage
if __name__=='__main__':
 for shape in sys.argv[1:]:
    if shape=='cold':stage('inputs')
    else:run('sweep',shape,'sweep'+shape)

