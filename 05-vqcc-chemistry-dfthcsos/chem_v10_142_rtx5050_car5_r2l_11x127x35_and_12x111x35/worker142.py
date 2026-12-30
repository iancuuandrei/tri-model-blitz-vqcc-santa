# SPDX-License-Identifier: Apache-2.0
from solve142 import *
def main():
    monitor_thread=monitor()
    try:
        guard142.start135()
        p=Problem()
        if 'pilot' in sys.argv:
            for name in ['11_127_35','12_111_35']:
                src=prep(p,name)
                specs=[('coset',16,L) for L in (13,14,12)]+[('trellis',m,15) for m in (16,20)]
                for spec in specs:
                    x,info=scan(p,src,{},14,[spec])[0]
                    file='runs/'+name+'_b14_'+str(spec[1])+'_'+str(spec[2])
                    np.save(file+'.npy',x)
                    save(file+'.json',info)
            wait_until=clock()+180
            while clock()<wait_until and not Path('campaign142.py').is_file():time.sleep(1)
        if Path('campaign142.py').is_file():
            from campaign142 import run
            run(p)
        del p
    finally:
        try:guard142.release135('142')
        finally:stop_evt.set();monitor_thread.join()
if __name__=='__main__':main()

