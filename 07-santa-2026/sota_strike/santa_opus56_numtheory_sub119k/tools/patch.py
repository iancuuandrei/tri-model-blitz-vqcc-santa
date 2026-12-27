"""patch.py file : apply replacements given on stdin as blocks  <<<\\nold\\n===\\nnew\\n>>>  (exact, must occur once)"""
import sys
p=sys.argv[1]; s=open(p,encoding='utf-8').read(); t=sys.stdin.read(); i=0; k=0
while True:
    a=t.find('<<<\n',i)
    if a<0: break
    m=t.index('\n===\n',a); e=t.index('\n>>>',m); old=t[a+4:m]; new=t[m+5:e]; i=e+4
    c=s.count(old)
    if c!=1: print('PATCH FAIL',c,'times:',old[:120]); sys.exit(1)
    s=s.replace(old,new); k+=1
open(p,'w',encoding='utf-8',newline='\n').write(s); print(k,'patches ok')
