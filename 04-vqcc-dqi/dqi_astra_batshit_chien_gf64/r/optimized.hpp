// SPDX-License-Identifier: Apache-2.0
// General row elimination in the extension field, followed by binary filter synthesis.
using Six=array<int,6>;
using Table=array<Six,6>;
using Modes=array<vector<int>,N>;
struct Reduction {
    Table prediction{};
    unsigned independent=0;
};
Reduction reduce_rows(const Six& powers,const vector<int>& cols) {
    // All exponents times a fixed shift are taken modulo the field order.
    int n=(int)cols.size();
    assert(n<=36);
    int prior[36][36],rep[36][6],tmp[36];
    bool occupied[36]={};
    Reduction out;
    for(int r=0;r<6;r++){
        Six combination{};combination[r]=1;
        for(int j=0;j<n;j++)tmp[j]=ex[cols[j]*powers[r]%N];
        bool independent=false;
        for(int j=0;j<n;j++)if(tmp[j]){
            if(occupied[j]){
                int v=tmp[j];
                for(int l=j;l<n;l++)tmp[l]^=mul(v,prior[j][l]);
                for(int i=0;i<r;i++)combination[i]^=mul(v,rep[j][i]);
            }else{
                int inv=ex[N-lg[tmp[j]]];occupied[j]=true;
                for(int l=j;l<n;l++)prior[j][l]=mul(tmp[l],inv);
                for(int i=0;i<6;i++)rep[j][i]=mul(combination[i],inv);
                independent=true;
                out.independent|=1u<<r;
                break;
            }
        }
        if(!independent){
            for(int j=0;j<r;j++)out.prediction[r][j]=combination[j];
        }
    }
    return out;
}
bool is_basis(const Six& a){
    int basis[12]={};
    for(int v:a)for(int w:{0,1365}){
        unsigned x=ex[(v+w)%N];
        while(x){
            int i=bit_width(x)-1;
            if(!basis[i]){basis[i]=x;break;}
            x^=basis[i];
        }
        if(!x)return false;
    }
    return true;
}
Six optimize(const Modes& modes) {
    vector<pair<int,int>> orbit;
    bool covered[N]={};
    for(int i=0;i<N;i++)if(!covered[i]){
        int x=i,count=0;
        do{covered[x]=true;count++;x=2*x%N;}while(x!=i);
        orbit.emplace_back(i,count);
    }
    auto score=[&](const Six& candidate){
        int total=0;
        for(auto [k,count]:orbit)total+=count*popcount(reduce_rows(candidate,modes[k]).independent);
        return total;
    };
    Six winner{};int best=6*N+1,probes=0;
    auto test=[&](const Six& cand){
        if(!is_basis(cand))return;
        int cost=score(cand);probes++;
        if(cost<best){best=cost;winner=cand;}
    };
    // All generator orders whose powers have degree six over F4.
    for(int ord=2;ord<=N;ord++)if(N%ord==0){
        Six c{};for(int j=0;j<6;j++)c[j]=j*(N/ord);
        test(c);
    }
    // Projective order 15. Choose two of the five lines in each residue
    // class modulo 3. Test every such selection, including its F4 rank.
    for(int a=0;a<15;a+=3)for(int b=a+3;b<15;b+=3)
    for(int c=1;c<15;c+=3)for(int d=c+3;d<15;d+=3)
    for(int e=2;e<15;e+=3)for(int f=e+3;f<15;f+=3)
        test({91*a,91*b,91*c,91*d,91*e,91*f});
    // A second family places sixth-coordinate powers gamma^33 in a small
    // binary space. Enumerate the normalized choices used in the pilot.
    int cube[N+1];fill(cube,cube+N+1,-1);
    for(int i=0;i<1365;i++)cube[ex[33*i%N]]=i;
    for(int b=2;b<=N;b++)if(cube[b]>=0&&cube[1^b]>=0&&(b^1)>b)
        for(int c=b+1;c<=N;c++)if(cube[c]>=0&&cube[c^1]>=0&&cube[c^b]>=0&&(c^b)>c&&(c^1)>c)
            test({0,cube[b],cube[b^1],cube[c],cube[c^1],cube[c^b]});
    cout<<"valid candidate bases tested "<<probes<<"\nbest exponent list";
    for(int x:winner)cout<<' '<<x;
    cout<<"\nbest pair count "<<best<<'\n';
    return winner;
}
array<Step,6> synth_optimized(){
    Modes modes;
    for(int s=0;s<12;s+=2)for(int t=1;t<12;t+=2){
        bool seen[N]={};
        for(int a=0;a<=35;a++)for(int b=0;b<=35;b++)seen[((a<<s)+(b<<t))%N]=true;
        for(int k=0;k<N;k++)if(seen[k])modes[k].push_back(((1<<s)+(1<<t))%N);
    }
    Six gammas=optimize(modes);
    assert(is_basis(gammas));
    vector<Reduction> plan(N);
    int hist[7]={};
    for(int k=0;k<N;k++){
        plan[k]=reduce_rows(gammas,modes[k]);
        hist[popcount(plan[k].independent)]++;
        for(int r=0;r<6;r++)if(!(plan[k].independent>>r&1))for(int h:modes[k]){
            int got=0;
            for(int j=0;j<r;j++)got^=mul(plan[k].prediction[r][j],ex[gammas[j]*h%N]);
            assert(got==ex[gammas[r]*h%N]);
        }
    }
    for(int k=0;k<N;k++){
        assert(plan[2*k%N].independent==plan[k].independent);
        for(int r=0;r<6;r++)for(int j=0;j<r;j++){
            int u=plan[k].prediction[r][j];
            assert(mul(u,u)==plan[2*k%N].prediction[r][j]);
        }
    }
    array<Step,6> steps{};
    int total=0;
    ofstream out("receipts/optimized_xor_circuit.json");
    out<<"{\"modulus\":4179,\"primitive\":2,\"gamma_exponents\":";
    arr(out,vector<int>(gammas.begin(),gammas.end()));
    out<<",\"steps\":[\n";
    for(int r=0;r<6;r++){
        auto &st=steps[r];
        int gamma=ex[gammas[r]];
        for(int j=0;j<12;j++){
            int u=trace4(mul(gamma,1<<j));
            assert(u==0||u==1||u==ex[1365]||u==(1^ex[1365]));
            if(u==1||u==(1^ex[1365]))st.columns[0]|=1<<j;
            if(u==ex[1365]||u==(1^ex[1365]))st.columns[1]|=1<<j;
        }
        vector<int> rec{1};
        for(int k=0;k<N;k++)if(plan[k].independent>>r&1)rec=insert_root(rec,ex[k]);
        st.samples=(int)rec.size()-1;
        total+=st.samples;assert(rec.back()==1);rec.pop_back();st.taps=support(rec);
        if(r)out<<",\n";
        out<<"{\"forms\":["<<st.columns[0]<<","<<st.columns[1]<<"],\"sample_count\":"<<st.samples<<",\"recurrence\":";
        arr(out,st.taps);out<<",\"cyclic_filters\":[";
        for(int j=0;j<r;j++){
            vector<int> kernel(N);
            for(int k=0;k<N;k++)if(plan[k].prediction[r][j]){
                int z=lg[plan[k].prediction[r][j]];
                for(int s=0;s<N;s++){
                    kernel[s]^=ex[z];
                    z-=k;if(z<0)z+=N;
                }
            }
            st.feedback.push_back(support(kernel));
            if(j)out<<',';
            arr(out,st.feedback.back());
        }
        out<<"]}";
    }
    out<<"\n]}\n";
    cout<<"optimized rank histogram";for(auto i:hist)cout<<' '<<i;
    cout<<"\nsample lengths";for(auto &u:steps)cout<<' '<<u.samples;
    cout<<"\npair ANDs "<<total<<", final ANDs "<<5*N<<", full ANDs "<<total+5*N<<'\n';
    for(int v=0;v<=N;v++){
        bool zero=true;
        for(auto& step:steps)for(int l:step.columns)if(popcount(unsigned(l&v))%2)zero=false;
        assert(zero==(v==0));
    }
    assert(total<=12416);
    return steps;
}
