# SPDX-License-Identifier: Apache-2.0
from campaign import *
def remaining(p):
    u,w=bestfit(9,127,46)
    u,w=fit(p,u,w,'resume46',148,[(.6,1.e-6,2.e-4,164),(1.,1.e-6,1.e-4,192)],interval=42)
    for c,seconds in [(45,290),(44,320)]:
        flush()
        w=shrink(p,u,w,c)
        p.snap(u,w,f'shrink{c}')
        u,w=fit(p,u,w,f'control{c}',seconds,[(.15,5.e-6,3e-4,90),(.72,1.e-6,1.3e-4,170),(1.,3e-7,8.e-5,192)])
    flush()
    warm(p)
def run():
    p=Problem()
    remaining(p)
if __name__=='__main__':
    start()
    try:run()
    finally:finish()

