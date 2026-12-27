# SPDX-License-Identifier: Apache-2.0
import csv,json,collections as C,math,sys
P={x:[json.loads(s),json.loads(t),int(l),int(rr)] for x,s,t,l,rr in list(csv.reader(open(r"../../data/official/puzzles.csv")))[1:]}
for name in sys.argv[1:]:
 V=[]
 for x,q in list(csv.reader(open(name+'.csv')))[1:]:
  s,t,l,rr=P[x]; R=s+[None]*rr;de={};F=C.Counter();pos=dict.fromkeys(s,-1);last={}
  for k,(op,u,v,z) in enumerate(json.loads(q)):
   i,j=R[u],R[v];V1={"+":i+j,"-":i-j,"*":i*j,"/":i//j}[op];de[V1]=(i,j);R[z]=V1;F.update([i,j]);pos[V1]=k;last[i]=last[j]=k
  def pc(v):
   return [v]+sum((pc(y) for y in de[v] if y not in t and y in de and F[y]==1),[])
  for v in de:
   z=pc(v)
   if len(z)<4:continue
   j=pos[v];u=len([w for w in pos if pos[w]<j and last.get(w,-1)>=j and w not in z])
   bits=math.log2(v)
   est=bits-(len(z)-1)*9.1
   V.append((round(est,2),x,v,len(z),pos[v],len(de),u))
 V.sort()
 with open(name+'_probes.csv','w',newline='')as f:
  a=csv.writer(f);a.writerow(['rank_est','id','value','private','pos','total','resident']);a.writerows(V)
 for row in V[:18]:print(name,row)

