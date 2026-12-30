# SPDX-License-Identifier: Apache-2.0
"""Reproduce the two signed schedules through their exact stop boundaries."""
import bias,banks
from banks import *
def main():
    p=Problem()
    for module,stop in [(bias,(15,'affine','deep')),(banks,(24,'selective25','fresh'))]:
        done=False
        for mode in MODES[:4]:
            for r in (15,24):
                for source in (['deep','fresh'] if mode in MODES[:2] else ['fresh']):
                    if module==bias and (r,mode,source)==(15,'perbank','deep'):continue
                    module.attempt(p,r,74,mode,source,4,110)
                    flush()
                    if (r,mode,source)==stop:done=True;break
                if done:break
            if done:break
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
