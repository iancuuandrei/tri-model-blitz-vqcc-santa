from helpforms import *
from variants import decode
def expanded(d,stage):
    h=[hspace(d,p,stage-1) for p in (0,1)]
    specs=[z for z in d['spec'] if z[0]<stage-1]
    for i in range(max(map(len,h))):
        pair=[]
        for p in range(2):
            z=h[p][i] if i<len(h[p])else 0
            pair.append(decode(d['nets'][p],9,z<<11))
        specs.append((20+i,[],pair))
    return Search(dict(spec=specs)),h
def main():
    d=json.load(open('pair4x.json'))
    for i in (4,6,8):
        s,h=expanded(d,i)
        print(i,h)
        z=s.check(fl(i),s.aid,bitflag(i))
        print(z)
if __name__=='__main__':main()
