import json,sys
for l in open(sys.argv[1],encoding='utf8'):
    if not l.startswith('{'): continue
    r=json.loads(l); st=r.pop('stats',None); ps=r.pop('polish_stats',None); tr=r.pop('trace',None)
    for k in ('partial_program','final_program','best_program'): r.pop(k,None)
    print({k:v for k,v in r.items() if not k.startswith('arg_')})
    if tr: [print('   ',t) for t in tr]
    if st: print('   ',{k:v for k,v in st.items() if k!='accepted'}); print('   ',st['accepted'])
