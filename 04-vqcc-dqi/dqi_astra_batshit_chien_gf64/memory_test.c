// SPDX-License-Identifier: Apache-2.0
// Check byte preservation across overlapping large allocations, including
// value patterns that are difficult for a compressor, and growth with realloc.
#include <stdlib.h>
#include <stdint.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#define N (144UL*1024*1024/8)
static uint64_t pattern(uint64_t j){
    j+=1234567;
    j^=j>>11;j*=0x5da556a7352978b3ULL;j^=j>>27;
    return j*0xf1ba16cb5a2e9be3ULL;
}
int main(void){
    uint64_t *a=calloc(N,8),*b=malloc(N*8);
    assert(a&&b);
    for(size_t j=0;j<N;j++){
        assert(a[j]==0);a[j]=pattern(j);b[j]=j%17;
    }
    for(size_t j=N;j-->0;){ assert(a[j]==pattern(j));assert(b[j]==j%17); }
    for(size_t j=0;j<N;j+=509)a[j]^=5;
    a=realloc(a,N*12);assert(a);
    for(size_t j=0;j<N;j++)assert(a[j]==(pattern(j)^((j%509)?0:5)));
    for(size_t j=0;j<N;j+=257)assert(b[j]==j%17);
    free(b);free(a);
    puts("PASS independent paging test");
}
