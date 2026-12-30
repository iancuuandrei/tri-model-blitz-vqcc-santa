# SPDX-License-Identifier: Apache-2.0
from masked import *
campaign=[('h350',400,350),('hybrid',800,550),('hybrid',1005,550),('hybrid',1020,550),
          ('hybrid',1116,550),('h700',1143,700),('h700',1316,700),('h850',1397,850),
          ('h850',1425,850),('h850',1512,850),('h1150',1764,1150),('h1150',1905,1150),('h1150',1920,1150)]
if __name__=='__main__':
    for src,d,cut in campaign:
        train(src,'d'+str(d),d,cut,12,1.55)

