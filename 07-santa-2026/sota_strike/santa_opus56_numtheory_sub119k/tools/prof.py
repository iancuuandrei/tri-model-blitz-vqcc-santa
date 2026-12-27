"""prof.py exe logs/prof.txt : function shares from sampled addresses (addr2line with inline chains)"""
import subprocess, sys, re
from collections import Counter
exe,fn=sys.argv[1:3]; L=open(fn).read().split('\n'); base=int(L[0].split()[1],16); S=[(int(a,16),int(c)) for a,c in (l.split() for l in L[1:] if l)]
img=int(re.search(r'ImageBase\s+([0-9a-f]+)',subprocess.run(['C:/msys64/ucrt64/bin/objdump.exe','-p',exe],capture_output=True,text=True).stdout).group(1),16)
ad=[hex(a-base+img) for a,c in S]
o=subprocess.run(['C:/msys64/ucrt64/bin/addr2line.exe','-a','-i','-f','-C','-e',exe],input='\n'.join(ad),capture_output=True,text=True).stdout.split('\n')
blk=[];cur=None
for l in o:
    if l.startswith('0x'): cur=[]; blk.append(cur)
    elif cur is not None and l: cur.append(l)
tot=sum(c for a,c in S); self_=Counter(); incl=Counter()
def nm(x): x=re.sub(r'\(.*','',x); x=re.sub(r'<.*','',x); return x.split('::')[-1] if 'operator' not in x else x[:60]
for (a,c),b in zip(S,blk):
    names=[nm(x) for x in b[0::2]]; mine=[x for x in names if not x.startswith('_mm') and x not in ('??',)]
    self_[mine[0] if mine else (names[0] if names else '??')]+=c
    for x in set(mine): incl[x]+=c
print('samples',tot); print('SELF '); [print(f'  {100*c/tot:5.1f}% {n}') for n,c in self_.most_common(32)]
print('INCLUSIVE (inline chain only)'); [print(f'  {100*c/tot:5.1f}% {n}') for n,c in incl.most_common(24)]
