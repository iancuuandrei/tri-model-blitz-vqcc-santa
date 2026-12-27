from r2_fuse import *
def repair():
    for ps in (1,2):
        for b in (-1,0):
            yield f'd6L2p{ps}b{b}',{**spec('d6',2,ps,0,'a','center',gray=False),'amp':1,'bias':b,'late':True,'raw_k':True,'clip':15}
    for typ,rule,ex in [('center','a',0),('even','a',0),('center','r',0),('even','r',0),('even','a',1),('center','a',1),('even','r',1),('center','r',1)]:
        for style in ('late','cyclic'):
            yield f'c{typ}{rule}e{ex}{style}',{**spec('c7',2,1,0,rule,typ),'amp':1,'late':style=='late','cyclic':style=='cyclic','extra':ex}
if __name__=='__main__':
    sys.path.insert(0,str(CHAMP))
    execute('repair',list(repair()))