#pragma once
#include <dlfcn.h>
#include "dictionary.hpp"
#include "beam.hpp"
namespace cuda {
using Handle=void*;
struct Args { U x,inv,bound,shift,mul; };
struct Outer { U a,y; };
struct Hit { U a,b,c,y,z,s,kind; auto operator<=>(const Hit&)const=default; };
struct Context {
    U leaf,pairs,outer,small,bloom,deep,blocks,hits,count;
    U target,limit,mask,blockMask;
    I nl,np,ny,cap;
};
static_assert(sizeof(Context)==120&&sizeof(Hit)==56);
struct Driver {
    Handle driver=nullptr,ctx=nullptr,module=nullptr,rtc=nullptr;
    vector<U> buffers;
    unordered_map<string,Handle> kernels;
    template<class... Ts> void call(const char *name,Ts... args){
        using Fn=int(*)(Ts...);
        auto fn=(Fn)dlsym(driver,name);if(!fn)throw runtime_error(name);
        int rc=fn(args...);
        if(rc){
            const char *why=nullptr;
            ((int(*)(int,const char**))dlsym(driver,"cuGetErrorString"))(rc,&why);
            throw runtime_error(string(name)+" "+to_string(rc)+" "+(why?why:""));
        }
    }
    template<class... Ts> int nr(const char *name,Ts... args){
        using Fn=int(*)(Ts...);
        auto fn=(Fn)dlsym(rtc,name);if(!fn)throw runtime_error(name);
        return fn(args...);
    }
    vector<char> compile(const string& arch){
        string filename="kernels_"+arch+".cubin";
        if(filesystem::exists(filename)&&filesystem::last_write_time(filename)>filesystem::last_write_time("kernels.cu")){
            ifstream f(filename,ios::binary);return {istreambuf_iterator<char>(f),{}};
        }
        rtc=dlopen("./nvrtc/nvidia/cuda_nvrtc/lib/libnvrtc.so.12",RTLD_NOW|RTLD_LOCAL);
        if(!rtc)rtc=dlopen("libnvrtc.so.12",RTLD_NOW|RTLD_LOCAL);
        if(!rtc)throw runtime_error(dlerror());
        ifstream f("kernels.cu");
        string source((istreambuf_iterator<char>(f)),{});Handle pg=nullptr;
        if(!source.size()||nr("nvrtcCreateProgram",&pg,source.c_str(),"kernels.cu",0,(const char**)nullptr,(const char**)nullptr))throw runtime_error("nvrtcCreateProgram");
        string target="--gpu-architecture="+arch;
        const char* opts[]={target.c_str(),"--std=c++17","--use_fast_math","--split-compile=1"};
        int e=nr("nvrtcCompileProgram",pg,4,opts);
        size_t len=0;nr("nvrtcGetProgramLogSize",pg,&len);
        if(len>1){string log(len,0);nr("nvrtcGetProgramLog",pg,log.data());cerr<<log.c_str()<<endl;}
        if(e)throw runtime_error("NVRTC compilation "+to_string(e));
        if(nr("nvrtcGetCUBINSize",pg,&len))throw runtime_error("nvrtcGetCUBINSize");
        vector<char> code(len);if(nr("nvrtcGetCUBIN",pg,code.data()))throw runtime_error("nvrtcGetCUBIN");
        nr("nvrtcDestroyProgram",&pg);
        ofstream o(filename+".part",ios::binary);o.write(code.data(),code.size());o.close();
        filesystem::rename(filename+".part",filename);return code;
    }
    Driver(){
        driver=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);if(!driver)throw runtime_error(dlerror());
        call("cuInit",0u);int dev=0,maj=0,minr=0;char name[128]={};
        call("cuDeviceGet",&dev,0);call("cuDeviceGetName",name,128,dev);
        call("cuDeviceGetAttribute",&maj,75,dev);call("cuDeviceGetAttribute",&minr,76,dev);
        string arch="sm_"+to_string(10*maj+minr);
        cout<<"DEVICE "<<name<<" "<<arch<<endl;
        call("cuCtxCreate_v2",&ctx,4u,dev); // yield the host while waiting
        auto code=compile(arch);call("cuModuleLoadData",&module,(const void*)code.data());
    }
    U buffer(size_t n){
        U p=0;call("cuMemAlloc_v2",&p,n);buffers.push_back(p);return p;
    }
    void zero(U p,size_t n){call("cuMemsetD8_v2",p,(unsigned char)0,n);}
    void put(U dst,const void* src,size_t n){if(n)call("cuMemcpyHtoD_v2",dst,src,n);}
    void get(void* dst,U src,size_t n){if(n)call("cuMemcpyDtoH_v2",dst,src,n);}
    void launch(string name,I n,const Context& d,I offset=0,I end=0){
        if(!n)return;
        auto& fn=kernels[name];
        if(!fn)call("cuModuleGetFunction",&fn,module,name.c_str());
        void* args[]={const_cast<Context*>(&d),&offset,&end};
        call("cuLaunchKernel",fn,(n+127)/128,1u,1u,128u,1u,1u,0u,(Handle)nullptr,args,(void**)nullptr);
    }
    ~Driver(){
        auto cleanup=[&](auto&&... args){try{call(args...);}catch(...){}};
        for(auto p:buffers)cleanup("cuMemFree_v2",p);
        if(module)cleanup("cuModuleUnload",module);
        if(ctx)cleanup("cuCtxDestroy_v2",ctx);
    }
};
struct Device {
    Driver drv;
    Context d{};
    static constexpr I cap=1<<18;
    vector<Outer> outer;
    Device(){
        d.leaf=drv.buffer(512*sizeof(Args));d.pairs=drv.buffer(TSIZE*sizeof(Args));d.outer=drv.buffer(4096*sizeof(Outer));
        d.small=drv.buffer(TSIZE*sizeof(U));d.bloom=drv.buffer(sizeof(Bloom));
        d.deep=drv.buffer((1ULL<<26)*sizeof(U));d.blocks=drv.buffer((1ULL<<22)*sizeof(U));
        d.hits=drv.buffer(cap*sizeof(Hit));d.count=drv.buffer(8);d.cap=cap;
    }
    void setup(const Table& tab,const vector<U>& leaf,U T,U L){
        d.nl=leaf.size();d.np=tab.val.size();d.limit=L;d.target=T;
        outer.clear();
        for(U a:leaf)ops(T,a,L,[&](U y){if(y!=T)outer.push_back({a,y});});
        d.ny=outer.size();
        if(d.nl>512||d.np>TSIZE||d.ny>4096)throw runtime_error("context size");
        auto send=[&](U dst,const vector<U>& v){
            vector<Args> m;m.reserve(v.size());
            for(U x:v){Magic a(x);m.push_back({x,a.inv,a.bound,a.shift,L/x});}
            drv.put(dst,m.data(),m.size()*sizeof(Args));
        };
        send(d.leaf,leaf);send(d.pairs,tab.val);drv.put(d.outer,outer.data(),d.ny*sizeof(Outer));
        drv.put(d.small,tab.key,sizeof tab.key);drv.put(d.bloom,&tab.bloom,sizeof(Bloom));
        // Size by raw input pairs and leaves. Check probe exhaustion on every launch.
        int bits=clamp<int>(bit_width(3ULL*d.nl*d.np),16,26);
        d.mask=(1ULL<<bits)-1;
        d.blockMask=(1ULL<<max(15,bits-4))-1;
        drv.zero(d.count,8);
    }
    vector<Hit> run(int steps,int more=0){
        if(steps>=5){
            drv.zero(d.deep,(d.mask+1)*8);drv.zero(d.blocks,(d.blockMask+1)*8);
            drv.launch("build2",d.nl*d.np,d);
            drv.launch("split",d.nl*d.np,d);
        }else drv.launch("shallow",d.nl*d.np,d);
        drv.launch("balanced",d.ny*d.np,d);
        drv.launch(steps>=5?"cascade5":"cascade4",d.ny*d.nl*d.nl,d);
        if(steps>=6){
            I width=more>0?min((I)more,d.np):d.np;
            for(I i=0;i<width;i+=256){
                I end=min(width,i+256);
                drv.launch("triple",d.np*(end-i),d,i,end);
            }
        }
        I n[2];drv.get(n,d.count,8);
        if(n[0]>cap||n[1])throw runtime_error("hit/probe overflow "+to_string(n[0])+" "+to_string(n[1]));
        vector<Hit> result(n[0]);drv.get(result.data(),d.hits,n[0]*sizeof(Hit));return result;
    }
};
Path restore(const Hit& h,const Table& tab,const vector<U>& leaf,U T,U L){
    Path p;
    auto one=[&](U z){
        auto r=tab.find(z);if(!r)throw runtime_error("bad pair on GPU");
        p.push_back(*r);
    };
    auto two=[&](U z){
        for(U a:leaf){
            bool done=false;
            ops(z,a,L,[&](U x){
                if(!done&&tab.find(x)){one(x);p.push_back(derive(z,x,a));done=true;}
            });
            if(done)return;
        }
        throw runtime_error("bad branch on GPU");
    };
    auto [a,b,c,y,z,s,k]=h;
    if(k==4||k==5){
        if(k==4)one(s);else two(s);
        p.push_back(derive(z,s,c));p.push_back(derive(y,z,b));p.push_back(derive(T,y,a));
    }else if(k==21||k==31||k==12){
        if(k==12)one(b);else one(a);
        if(k==31)two(z);else one(z);
        p.push_back(derive(y,z,b));p.push_back(derive(T,y,a));
    }else if(k==22||k==32){
        one(a);if(k==32)one(b);two(z);
        p.push_back(derive(y,a,b));p.push_back(derive(T,y,z));
    }else throw runtime_error("kind");
    for(auto e:p)if(!valid(e,L))throw runtime_error("GPU replay");
    return p;
}
void check(Device& gpu){
    auto tab=make_unique<Table>();
    for(auto [T,L]:vector<pair<U,U>>{{233,13455},{5197,1000000000000000000ULL}}){
        vector<U> a={2,3,7,10,19,43,78,109,227,1009};
        tab->build(a,L);
        gpu.setup(*tab,a,T,L);
        unordered_set<U> d2;
        for(U x:tab->val)for(U y:a)ops(x,y,L,[&](U z){d2.insert(z);});
        vector<Hit> expected;
        for(auto [x,y]:gpu.outer){
            for(U p:tab->val)ops(y,p,L,[&](U z){if(z<=p&&tab->find(z))expected.push_back({x,p,0,y,z,0,12});});
            for(U b:a)ops(y,b,L,[&](U z){
                if(z==T||z==y)return;
                for(U c:a)ops(z,c,L,[&](U s){
                    if(tab->find(s))expected.push_back({x,b,c,y,z,s,4});
                    if(d2.contains(s))expected.push_back({x,b,c,y,z,s,5});
                });
            });
        }
        for(U p:tab->val){
            for(U b:a){
                ops(T,p,L,[&](U y){
                    if(y==T)return;
                    ops(y,b,L,[&](U z){
                        if(tab->find(z))expected.push_back({p,b,0,y,z,0,21});
                        if(d2.contains(z))expected.push_back({p,b,0,y,z,0,31});
                    });
                });
                ops(p,b,L,[&](U y){ops(T,y,L,[&](U z){
                    if(y<=z&&d2.contains(z))expected.push_back({p,b,0,y,z,0,22});
                });});
            }
            for(U r:tab->val)if(p<=r)ops(p,r,L,[&](U y){ops(T,y,L,[&](U z){
                if(d2.contains(z))expected.push_back({p,r,0,y,z,0,32});
            });});
        }
        sort(expected.begin(),expected.end());
        for(int steps:{4,5,6}){
            gpu.setup(*tab,a,T,L);
            auto result=gpu.run(steps);sort(result.begin(),result.end());
            vector<Hit> ref;
            for(auto h:expected){
                int cost=h.kind==32?6:h.kind==5||h.kind==22||h.kind==31?5:4;
                if(cost<=steps)ref.push_back(h);
            }
            if(ref!=result)throw runtime_error("GPU mismatches "+to_string(result.size())+" vs "+to_string(ref.size()));
            for(auto h:result)restore(h,*tab,a,T,L);
            cout<<"CUDA_TEST "<<steps<<" "<<T<<" "<<result.size()<<" matches, zero errors"<<endl;
        }
    }
}
}
void gpu_run(vector<Graph>& a,string mode){
    cuda::Device gpu;
    if(mode=="checkgpu"){cuda::check(gpu);return;}
    auto table=make_unique<Table>();
    int more=getenv("TRIPLE_WIDTH")?atoi(getenv("TRIPLE_WIDTH")):0;
    for(Graph& g:a){
        int init=g.incumbent;double start=secs();U count=0,deep=0,raw=0,inputs=0;
        for(;;){
            bool changed=false;
            for(auto& c:g.cones(mode=="deep"?7:5)){
                U T=g.nodes[c.r].v;
                table->build(c.leaf,g.L);
                gpu.setup(*table,c.leaf,T,g.L);
                int maxstep=mode=="deep"?6:min(5,int(c.cut.size())-1);
                auto& d=gpu.d;
                inputs+=U(d.np)*d.nl+U(d.ny)*(d.np+d.nl*d.nl);
                count++;deep+=maxstep>=5;
                auto result=gpu.run(maxstep,more);raw+=result.size();
                if(!result.empty()){
                    sort(result.begin(),result.end());
                    result.erase(unique(result.begin(),result.end()),result.end());
                    osyncstream(cout)<<"MATCH "<<g.rank<<" "<<g.id<<" "<<c.r<<" "<<c.cut.size()<<" "<<result.size()<<endl;
                }
                for(auto& hit:result){
                    auto p=cuda::restore(hit,*table,c.leaf,T,g.L);
                    string method=hit.kind<10?"H":"split";
                    if(schedule::accept(g,p,"cuda_"+method+to_string(hit.kind),3000)){
                        changed=true;break;
                    }
                }
                if(changed)break;
            }
            if(!changed)break;
        }
        cout<<"GPU "<<g.rank<<" "<<g.id<<" "<<count<<" "<<deep<<" "<<inputs<<" "<<raw<<" "<<init-g.incumbent<<" "<<secs()-start<<endl;
    }
}
