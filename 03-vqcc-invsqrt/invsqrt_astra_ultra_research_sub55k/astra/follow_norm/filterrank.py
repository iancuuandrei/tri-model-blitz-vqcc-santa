from env_local import *
from netbase import care
from functools import lru_cache
@lru_cache(None)
def controls(q,c):
    return next((v for v in range(0,1024,2) if v&c==q and not ((v&770).bit_count()%2 or (v&1020).bit_count()%2)),None)
def parse(line):
    return [(v>>14,v>>10&15,v&1023) for v in map(int,line.split())]
def main():
    n=z=0
    with open('suitable.txt','w')as f:
        for path in ('nets.txt','reverse.txt','novel.txt','novel_mirror.txt'):
            for line in open(path):
                n+=1
                vs=[(a,b,controls(q,c))for a,b,q,c in care(parse(line))]
                if all(t is not None for a,b,t in vs):
                    z+=1
                    print(*(a<<14|b<<10|t for a,b,t in vs),file=f)
    print(n,z,peak())
    s=Path('rankpair.cpp').read_text().replace('score>=3 && hits[mask]<30','score>=4')
    Path('rankcompressed.cpp').write_text(s,newline='\n')
if __name__=='__main__':main()
