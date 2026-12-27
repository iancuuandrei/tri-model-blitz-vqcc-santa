#include "beam.hpp"
int main(){
    ios::sync_with_stdio(false);cin.tie(nullptr);
    for(int k=1;;k++){
        Graph g;if(!g.read(cin,k))break;
        int n=(int)g.nodes.size()-g.nstart;
        schedule::Beam b(g);Program out;
        int r=b.solve<true>(128,24,0,out);
        int f=r==n?-1:b.solve<false>(128,24,0,out);
        cerr<<g.id<<" "<<g.incumbent<<" "<<n<<" "<<r<<" "<<f<<endl;
        if(max(r,f)==n&&n<g.incumbent){
            cout<<"R "<<g.id<<" "<<g.incumbent<<" "<<n<<"\n";
            for(auto [o,a,b,d]:out)cout<<o<<" "<<a<<" "<<b<<" "<<d<<"\n";
            cout.flush();
        }
    }
}
