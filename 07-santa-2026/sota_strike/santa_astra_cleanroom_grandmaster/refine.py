from admit import *
def stage_inputs(label,inputs,mode):
    best=merge(inputs,label)
    priority=sorted(best,key=lambda i:(target[i]-len(best[i]),-gap[i],i))
    if mode=='mid':
        ids=[i for i in priority if 70<=len(best[i])<=188 and len(best[i])>target[i]]
        ids=ids[:270]
        writeblocks(label+'.jobs',ids,best,'j',661981)
    elif mode=='large':
        # Re-order the original and new top rows, including the first 36 for a new pass only when their graphs changed.
        ids=[i for i in priority if i not in set(list(gap)[:36]) and len(best[i])>=190]
        writeblocks(label+'.cases',ids,best,'c')
    elif mode=='reg':
        ids=[i for i in priority if len(best[i])>=170 and seed[i]!=best[i]]
        ids.extend(i for i in priority if len(best[i])>=170 and seed[i]==best[i])
        writeblocks(label+'.pfmt',ids,best,'p')
    elif mode=='chain':
        ids=[i for i in priority if 55<=len(best[i])<=174 and len(best[i])>target[i]]
        writeblocks(label+'.jobs',ids,best,'j',7127713)
    print(label,'jobs',len(ids))
if __name__=='__main__':stage_inputs(sys.argv[1],sys.argv[3:],sys.argv[2])