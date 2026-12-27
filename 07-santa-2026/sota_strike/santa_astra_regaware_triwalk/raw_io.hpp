#pragma once
#include "cuts.hpp"
struct RawSolver:CutSolver{
    using CutSolver::CutSolver;
    void putDAG(const string& fn){
        if(!check())throw runtime_error("invalid raw DAG");
        string tmp=fn+".partial";ofstream out(tmp);
        out<<"D "<<P.id<<" "<<p.n<<"\n";
        for(int i=0;i<p.n;++i){int x=p.q[i];auto r=p.r[x];out<<r.op<<" "<<val[r.a]<<" "<<val[r.b]<<" "<<val[x]<<"\n";}
        out.close();if(!out||rename(tmp.c_str(),fn.c_str()))throw runtime_error("DAG write");
    }
    void getDAG(const string& fn){
        ifstream in(fn);string tag,id;int n;in>>tag>>id>>n;
        if(!in||tag!="D"||id!=P.id||n<=0||n>MV-10)throw runtime_error("bad dag id");
        vector<u64> a(n),b(n),v(n);vector<char> op(n);
        for(int i=0;i<n;++i)in>>op[i]>>a[i]>>b[i]>>v[i];
        if(!in)throw runtime_error("short file");
        loadSet(v);p.n=n;
        for(int i=0;i<n;++i){
            int x=look(v[i]);if(x<0||look(a[i])<0||look(b[i])<0)throw runtime_error("DAG operands");
            p.q[i]=x;p.r[x]={(Slot)look(a[i]),(Slot)look(b[i]),op[i]};
        }
        if(!check())throw runtime_error("bad DAG");
    }
};