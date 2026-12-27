from admit import *
if __name__=='__main__':
    pr=merge([Path(t+'.raw') for t in ('deep0','deep1','hyper','tri')],initial=True)
    blocks('warm.cases',top[:22]+top[96:106]+top[195:200],pr,gpu=True)
    blocks('long.cases',top[22:28],pr,gpu=True)
    writejobs('other1.jobs',[i for i in rank if i not in top and gap[i]>1 and 75<=len(pr[i])<=207][:240],pr,927320)
    writejobs('other2.jobs',[i for i in rank if i not in top and gap[i]>1 and 75<=len(pr[i])<=207][240:],pr,127331)
