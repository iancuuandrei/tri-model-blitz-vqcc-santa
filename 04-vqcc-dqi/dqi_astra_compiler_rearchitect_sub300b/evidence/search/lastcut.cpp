// SPDX-License-Identifier: Apache-2.0
#define main historical
#include "quotient.cpp"
#undef main
int main(){
 init();
 int h,n;
 while(cin>>h>>n){
    vector<U> in(n);
    for(auto &z:in)cin>>z;
    cout<<"cut "<<h<<" ";
    int r=search(in,{Z[3],Z[4],Z[5]},true);
    cout<<"costUpperBoundOrSix "<<r<<endl;
 }
}
