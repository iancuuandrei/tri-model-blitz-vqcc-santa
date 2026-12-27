from r2_fuse import *
if __name__=='__main__':
    execute('chassistune',[(str(i),{**spec('c7',2,1,0,'a','center'),'amp':1,'b8':i,'late':True,'speed':True}) for i in [9,10,11,13,14,15,16,17]])
    execute('chassisclass',[(str(i)+rule,{**spec('c7',2,1,0,rule,'center'),'amp':1,'b8':[i,16],'late':True}) for i in range(3,13) for rule in ('a','r')])