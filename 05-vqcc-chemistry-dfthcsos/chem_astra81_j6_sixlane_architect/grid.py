from synth import *
from csv import DictWriter
def csvsave(path,rows):
    with open(path,'w',encoding='utf8',newline='') as f:
        out=DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
