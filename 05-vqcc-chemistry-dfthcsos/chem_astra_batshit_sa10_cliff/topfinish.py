# SPDX-License-Identifier: Apache-2.0
from launch import run
from sweep import stages
from joint import Physics,train_case
def main():
    phys=Physics()
    for r,b,c in [(58,13,5),(29,15,10)]:
        path=f'r{r}b{b}c{c}'
        run(r,b,c,2200,3200+r)
        stages(path,6,quick=True)
        train_case(phys,path+'_d6',6,steps=17)
if __name__=='__main__':main()

