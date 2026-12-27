from functools import lru_cache
import sys
def play(L,C):
    def norm(a,b):
        return b&~((a<<1)|a|1)
    @lru_cache(None)
    def clean(a,b):
        if not b and not a:return 0
        # only insertions on shortest route to a requested predecessor.
        res=100
        for i in range(L):
            p=1<<i
            if a&p:
                if i==0 or a&(p>>1): res=min(res,clean(a^p,b))
                else: res=min(res,(clean(a^p,b)+clean(a^p,b|p))/2)
            elif (p==1 or a&p>>1) and a.bit_count()<C and b>p:
                h=a|p
                if b!=norm(h,b):res=min(res,1+clean(h,norm(h,b)))
        return res
    @lru_cache(None)
    def fix(a,b,i):
        if i==0: return 0
        if not (a|b) & (1<<(i-1)):return fix(a,b,i-1)
        if b&1<<(i-1):
            # rebuild up to i-1, with a lower clean bank
            start=(a&((1<<(i-1))-1)).bit_length()
            cnt=i-1-start
            if a.bit_count()+cnt>C:return 100
            return cnt+fix(a,b&((1<<start)-1),start)
        if i==1 or (a>>(i-2))&1: return fix(a^(1<<(i-1)),b,i-1)
        return .5*(fix(a^(1<<(i-1)),b|(1<<(i-1)),i)+fix(a^(1<<(i-1)),b,i-1))
    policy={}
    @lru_cache(None)
    def calc(a,b):
        j=a.bit_length()
        if j==L: return fix(a,b,L)
        poss=[]
        if a.bit_count()<C:
            poss.append((calc(a|1<<j,b),'+'))
        for i in range(j-1):
            p=1<<i
            if not (a&p):continue
            val=calc(a^p,b)
            if i and not a&p>>1:val=(val+calc(a^p,b|p))/2
            poss.append((val,str(i+1)))
        policy[(a,b)]=min(poss)
        return min(poss)[0]
    cost=calc(0,0)+L+1
    print(L,C,cost)
    def path(a,b,h):
        if (a,b) not in policy:print(h,round(fix(a,b,L),4));return
        t=policy[a,b][-1]
        if t=='+':path(a|1<<a.bit_length(),b,h+'+'+str(1+a.bit_length())+' ')
        else:
            p=1<<(int(t)-1)
            if p==1 or a&p>>1:path(a^p,b,h+'-'+t+' ')
            else:
                path(a^p,b,h+'g'+t+'=0 ')
                path(a^p,b|p,h+'g'+t+'=1 ')
    if L==7 and C==3:path(0,0,'')
for C in range(2,7):
 for L in range(4,11):play(L,C)

