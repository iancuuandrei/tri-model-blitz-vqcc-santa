// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
extern "C" __declspec(dllexport) void census(int m,const int* d,const int* u, unsigned char* care){
    // axis field, row, observable (sign difference, absolute, exit), input
    for(int i=0;i<3133452;i++){
        int r=(1<<27)+u[i],old=0,v=d[i]&((2<<m)-1);v-=1;
        for(int j=25;j>=18;j--){
            int s=(r<0),p=r-(1-2*s)*(d[i]<<(j-m));
            if(j<24)for(int W=21;W<=24 && W<=j+3;W++){
                auto a=care+(((W-21)*6+23-j)*3)*2048;
                int k=v+((r>>(W-1))&1);
                a[k]|=1<<(s^old);a[k+2048]|=1<<s;
                if(j+3==W)a[4096+v+((p>>(W-1))&1)]|=1<<s;
            }
            r=p;old=s;
        }
    }
}
