from r2_fuse import *
def campaign(kind):
    cases=[]
    if kind=='cross':
        for tag in ('a6','a7'):
            for L in (1,2,3,4):
                for ps in (0,1,2):
                    # native one-pair uses the identical 3/4 scaling and f=1 arithmetic
                    cases.append((f'{tag}L{L}p{ps}',spec(tag,L,ps,1,'a','center')))
    if kind=='direct':
        for tag in ('d5','d6','d4'):
            for L in (2,3):
                for ps in (0,1,2):
                    cases.append((f'{tag}L{L}p{ps}',spec(tag,L,ps,0,'r','center')))
    if kind=='chassis':
        for L in (2,3,4):
            for ps in (0,1,2):
                for f in (0,1):
                    cases.append((f'c7L{L}p{ps}f{f}',spec('c7',L,ps,f,'r' if not f else 'a','center')))
    if kind=='directguard':
        for tag in ('d5','d6','d4'):
            for L in (2,3):
                for ps in (0,1,2):
                    cases.append((f'{tag}L{L}p{ps}',spec(tag,L,ps,1,'a','center')))
    execute(kind,cases)
if __name__=='__main__':
    for kind in sys.argv[1:]: campaign(kind)