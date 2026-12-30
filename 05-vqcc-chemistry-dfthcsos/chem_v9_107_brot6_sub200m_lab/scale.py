# SPDX-License-Identifier: Apache-2.0
from pursuit import *
if __name__=='__main__':
    for cut,D in [(190,400),(430,800),(650,1143),(845,1425),(910,1512)]:
        src='mp'+str(D)
        pursuit(src,'pairs',cut,D=D)
        train(src,'z'+str(D),D,cut,18,1.55)
    e,w,b,u=get('pairs')
    np.savez('base7.npz',tree_edges=e,words2=w*2,bits=7)
    pursuit('mp7','base7',1150)
    train('mp7','trained7',1920,1150,16,1.55)

