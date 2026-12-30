# SPDX-License-Identifier: Apache-2.0
"""Build a two-worker portfolio from an immutable audited snapshot."""
import sys, subprocess, os, hashlib, pathlib, psutil
P=pathlib.Path
root=P(__file__).resolve().parents[1]
src=root/'src/meta_flip_forge.cpp'
s=src.read_bytes()
assert hashlib.sha256(s).hexdigest()=='0b984abceb43d44f0ab071d097711689995ba07317bb236d0d4e0becac037856'
s=s.decode().replace('\r\n','\n')
i=s.index('    std::vector<std::thread> threads;')
j=s.index('    double elapsed = ',i)
s=s[:i]+r'''    if(n_threads != 2 || seconds<=0) return 3;
    // At most two workers, retain the shared archive and RNG diversity between slices.
    const auto deadline = coord.t_start + std::chrono::duration<double>(seconds);
    const int portfolio[][2]={{2,7},{4,6},{0,7},{5,3},{1,6},{2,4},{5,7},{3,0}};
    int slice=0;
    while(std::chrono::steady_clock::now()<deadline) {
        const auto start=std::chrono::steady_clock::now();
        const int* roles=portfolio[slice%8];
        std::cout << "[SLICE] " << slice << " roles=" << roles[0] << "," << roles[1]
                  << " best=" << coord.best_rank.load() << " pool=" << coord.total_pool_size()
                  << " rssMB=" << get_peak_rss_mb() << std::endl;
        coord.stop_flag.store(false);
        std::vector<std::thread> threads;
        for(int t=0;t<2;++t) threads.emplace_back([&,t](){
            run_worker<TU,TV,TW,R_MAX>(roles[t],coord,splitmix64(rng_seed+slice),stats[(size_t)t]);
        });
        auto slice_end=start+std::chrono::duration<double>(std::min(25.,seconds/8.));
        while(std::chrono::steady_clock::now()<slice_end && std::chrono::steady_clock::now()<deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        coord.stop_flag.store(true);
        for(auto& th:threads) th.join();
        ++slice;
    }
''' +s[j:]
tag='portfolio'
if len(sys.argv)>1 and not sys.argv[1].startswith('--'):
    tag=sys.argv[1]
    assert tag.isidentifier()
    import runpy
    s=runpy.run_path(str(root/'chair'/(tag+'.py')))['edit'](s)
cpp=root/(tag+'.cpp')
exe=root/(tag+'.exe')
assert not exe.exists()
cpp.write_text(s,encoding='utf-8',newline='\n')
os.environ['TMP']=os.environ['TEMP']=os.environ['TMPDIR']=str(root/'tmp')
flags=['g++','-std=c++20','-march=native','-O3','--param=ggc-min-expand=12','--param=ggc-min-heapsize=8192','-Wall','-Wextra','-pthread','-Wl,--no-insert-timestamp','-o',str(exe),str(cpp),'-lpsapi']
print(flags,flush=True)
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
subprocess.run(flags,check=True)
print('binary sha256',hashlib.sha256(exe.read_bytes()).hexdigest())
subprocess.run([str(exe),'--self-test'],check=True)
