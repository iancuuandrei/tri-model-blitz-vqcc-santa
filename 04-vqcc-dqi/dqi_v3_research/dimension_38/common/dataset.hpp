// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "profile.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cassert>
namespace r38{
struct Parent{
    std::string id;
    int step=0,fam=0,n=0,base=0;
    std::vector<Term> terms;
};
struct Case {int pid,rep,k;U seed;};
inline std::vector<Parent> read_parents(const std::string& path="common/parents.txt"){
    std::vector<Parent> ps;std::ifstream fp(path);assert(fp);
    for(std::string l;std::getline(fp,l);){
        std::istringstream f(l);Parent p;
        f>>p.id>>p.step>>p.fam>>p.n;
        p.base=p.id=="lift"?166:p.id=="mul12"?42:p.id=="wr12"?62:99;
        assert(p.n>=10&&p.n<=192);p.terms.resize(p.n);
        for(Term& t:p.terms)for(auto&m:t.m){f>>m;assert(f&&m);}
        std::string left;assert(!(f>>left));
        ps.push_back(p);
    }
    return ps;
}
inline std::vector<Case> panel(const std::vector<Parent>& ps,U key,int rounds=1){
    std::vector<Case> a;
    for(int i=0;i<(int)ps.size();++i){
        auto&p=ps[i];
        for(int r=0;r<(p.id=="lift"?23:1)*rounds;++r)
            for(int k=10;k<=14;++k)a.push_back({i,r,k,mix(key^(U(i)<<32)^(U(r)<<8)^U(k))|1ULL});
    }
    return a;
}
inline void pick(const Case& c,const Parent& p,Term* t,int* idx,void(*sel)(const Term*,int,int,int*,U)){
    sel(p.terms.data(),p.n,c.k,idx,c.seed);
    bool seen[192]{};
    for(int i=0;i<c.k;++i){int u=idx[i];assert(u>=0&&u<p.n&&!seen[u]);seen[u]=true;t[i]=p.terms[u];}
}
inline int legacy(const Term*t,int k,Term*out,int& used,int& count,int& skips,int& first){
    for(int j=k;j>=10;--j){
        ++count;windows37::Stats st;
        int n=windows37::reduce(t,j,out,st,30000);
        if(st.skipped){if(j==k)first=-3;++skips;continue;}
        used=j;
        int a=n>=0?n+ k-j:st.proved?PROVED:UNKNOWN;
        if(j==k)first=a;
        if(n>=0){for(int i=j;i<k;++i)out[n+i-j]=t[i];return a;}
        // An exclusion or cap at j<k is not a verdict on this full window.
        return j==k?a:UNKNOWN;
    }
    return UNKNOWN;
}
}
