import csv,json,sys,math
def fac(n):
    r=[];d=2
    while d*d<=n and d<3000000:
        while n%d==0: r.append(d); n//=d
        d+=1 if d==2 else 2
    if n>1: r.append(n)
    return r
rows={r['id']:r for r in csv.DictReader(open('../../data/official/practice_puzzles.csv'))}
for k in sys.argv[1:]:
    r=rows[k]; S=json.loads(r['starting_values']); T=json.loads(r['targets'])
    print('==',k,r['family'],r['design_tier'],'S',S,'m',len(T),'L',r['value_limit'], 'L/maxT %.3f'%(int(r['value_limit'])/max(T)))
    for t in T: print('  ',t, '%.1f'%math.log2(t), fac(t))
