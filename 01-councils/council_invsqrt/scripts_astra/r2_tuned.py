from r2_fuse import *
def tests():
    for tag in ('a6','a7'):
        for L in (2,3,4):
            for ps in (0,1):
                for b in (-1,-2):
                    yield f'{tag}L{L}p{ps}b{b}',{**spec(tag,L,ps,1,'r','center',gray=False),'bias':b,'late':True,'speed':True}
    for tag in ('d5','d6','d4'):
        for L in (2,3):
            for ps in (0,1):
                yield f'{tag}L{L}p{ps}',{**spec(tag,L,ps,1,'a','center',gray=False),'late':True}
    for b in (0,-1,1,2):
        for ps in (0,1):
            yield f'c7L2p{ps}b{b}',{**spec('c7',2,ps,1,'r','center'),'bias':b,'late':True}
if __name__=='__main__':execute('tuned',list(tests()))