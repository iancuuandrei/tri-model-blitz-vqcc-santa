from core import *
from front import front_start,div1
import json
c=Tape(36);c.variant='root'
F,d,v=front_start(c)
D=div1(c,d,v)
print(c.summary(),c.live,'tail',c.toffolis_exp(),c.toffolis_exp(c.rev(c.ops)))
