"""seedC.py : pool C starts from the in-house clean-room csv (134,073); every program is replayed by the Python referee on load"""
import json,os,sys
sys.path.insert(0,'tools'); from elf import *
P=load_puzzles(PUZ); C=load_progs(CLEAN,P); assert len(C)==1000 and not os.path.exists('data/bestC.json')
json.dump({k:{'n':len(v),'prog':v,'src':'cleanroom 134073'} for k,v in C.items()},open('data/bestC.json','w'),separators=(',',':'))
print('pool C seeded:',len(C),'programs, total',sum(len(v) for v in C.values()))
