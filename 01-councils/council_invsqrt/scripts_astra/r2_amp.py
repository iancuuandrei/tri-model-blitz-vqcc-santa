from r2_fuse import *
def gen():
    for tag in ('a6','a7'):
        for L in (3,4):
            for ps in (1,2):
                for b in (-1,-2):
                    yield f'{tag}L{L}p{ps}b{b}',{**spec(tag,L,ps,0,'r','center',gray=False),'amp':1,'bias':b,'late':True,'raw_k':True}
    for tag in ('d5','d6','d4'):
        for L in (2,3):
            for ps in (1,2):
                yield f'{tag}L{L}p{ps}',{**spec(tag,L,ps,0,'a','center',gray=False),'amp':1,'late':True,'raw_k':True}
    for tag in ('c7',):
        for L in (2,):
            for b in (0,1,-1):
                for rule in ('a','r'):
                    for early in (0,1):
                        yield f'{tag}L{L}p1b{b}{rule}e{early}',{**spec(tag,L,1,0,rule,'center',gray=True),'amp':1,'bias':b,'late':not early}
if __name__=='__main__':execute('amp',list(gen()))