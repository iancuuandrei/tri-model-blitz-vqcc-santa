// #79. Exact iid angular-noise fourth moments. The symmetric quartets are
// visited once at their LCA. Leaves are DFS indices, never FCIDUMP relabels.
#include <algorithm>
#include <array>
#include <memory>
#include <vector>
#include <cmath>
using namespace std;
namespace {
constexpr int N=76,K=75,V=151;
using Vec=array<double,N>;
using Mat=array<Vec,N>;
using M=array<array<double,5>,5>;
struct Work{
   Vec one;
   Mat two;
   array<Mat,N> three;
   double in[V];
   int left[V],right[V],mid[V],child[V][2];
   vector<double> acc;
   void setup(const int *graph){
      for(int a=75;a<V;a++){left[a]=a-75;right[a]=a-74;}
      for(int a=74;a>=0;a--){
        int x=graph[2*a],y=graph[2*a+1];
        child[a][0]=x;child[a][1]=y;left[a]=left[x];mid[a]=left[y];right[a]=right[y];
      }
      acc.assign(N*(N+1)*(N+2)*(N+3)/24,0.);
   }
   void compute(const M *cs,const double*d,const Mat& b,const Mat& u,double* vals){
      double qb=0,qbu=0;
      int offset=0;
      in[0]=1.;
      for(int x=0;x<K;x++){
        in[child[x][0]]=in[x]*cs[x][4][0];
        in[child[x][1]]=in[x]*cs[x][0][4];
      }
      for(int i=0;i<N;i++){
        one[i]=two[i][i]=three[i][i][i]=1.;
        acc[offset++]+=*d*in[K+i];qb+=3*in[K+i]*b[i][i]*b[i][i];qbu+=6*in[K+i]*b[i][i]*u[i][i];
      }
      for(int x=K-1;x>=0;x--){
        const auto &m=cs[x];int lo=left[x],z=mid[x],hi=right[x];
        for(int i=lo;i<z;i++)for(int j=i;j<hi;j++)for(int k=j;k<hi;k++){
          double fac;const double* t;
          if(k<z){fac=m[3][1]*three[i][j][k];t=one.data();}
          else if(j<z){fac=m[2][2]*two[i][j];t=two[k].data();}
          else{fac=m[1][3]*one[i];t=three[j][k].data();}
          fac*=in[x];
          const int mult=(i==k?4:((i==j||j==k)?12:24));
          int start=max(k,z);
          for(int l=start;l<hi;l++){
            double mom=fac*t[l];acc[offset++]+=(*d)*mom;
            const double n=l==k?mult/(j==k?3:2):mult;
            double bb=b[i][j]*b[k][l]+b[i][k]*b[j][l]+b[i][l]*b[j][k];
            double bu=b[i][j]*u[k][l]+b[i][k]*u[j][l]+b[i][l]*u[j][k]
                      +u[i][j]*b[k][l]+u[i][k]*b[j][l]+u[i][l]*b[j][k];
            qb+=mom*n*bb;qbu+=mom*n*bu;
          }
        }
        // Build conditional lower moments for the next ancestor.
        for(int i=lo;i<hi;i++)for(int j=i;j<hi;j++)for(int k=j;k<hi;k++){
          double &a=three[i][j][k];
          if(k<z)a*=m[3][0];else if(i>=z)a*=m[0][3];
          else if(j<z)a=m[2][1]*two[i][j]*one[k];
          else a=m[1][2]*one[i]*two[j][k];
        }
        for(int i=lo;i<hi;i++)for(int j=i;j<hi;j++){
          double &a=two[i][j];
          if(j<z)a*=m[2][0];else if(i>=z)a*=m[0][2];else a=m[1][1]*one[i]*one[j];
        }
        for(int i=lo;i<hi;i++)one[i]*=i<z?m[1][0]:m[0][1];
      }
      vals[0]=qb/3;vals[1]=qbu/6;
   }
   void matrix(double *p){
      int t=0;
      auto assign=[&](int i,int j,int k,int l,double a){
        int r=max(i,j)*(max(i,j)+1)/2+min(i,j),s=max(k,l)*(max(k,l)+1)/2+min(k,l);
        a*=(i==j?1.:sqrt(2.))*(k==l?1.:sqrt(2.));p[r*2926+s]=p[s*2926+r]=a;
      };
      for(int i=0;i<N;i++)assign(i,i,i,i,acc[t++]);
      for(int x=K-1;x>=0;x--)
        for(int i=left[x];i<mid[x];i++)for(int j=i;j<right[x];j++)for(int k=j;k<right[x];k++)
        for(int l=max(k,mid[x]);l<right[x];l++){
            double a=acc[t++];assign(i,j,k,l,a);assign(i,k,j,l,a);assign(i,l,j,k,a);
        }
   }
   // Overlap moments of independent rows i,j. Q=E[(x_i.x_j)^2(x_i.x'_j)^2].
   void overlap(const M* a,const M* b,double &tr,double &q){
      double f[V][5],g[V][3][3];
      for(int y=K;y<V;y++){
        for(auto &x:f[y])x=1.;
        for(auto &r:g[y])for(auto &x:r)x=1.;
      }
      constexpr int choose[5][5]={{1},{1,1},{1,2,1},{1,3,3,1},{1,4,6,4,1}};
      for(int y=K-1;y>=0;y--){
        int x=child[y][0],z=child[y][1];
        auto &u=a[y],&v=b[y];
        for(int k=0;k<=4;k++){
          double s=0;
          for(int i=0;i<=k;i++)s+=choose[k][i]*u[i][k-i]*v[i][k-i]*f[x][i]*f[z][k-i];
          f[y][k]=s;
        }
        for(int k=0;k<=2;k++)g[y][0][k]=g[y][k][0]=f[y][k];
        for(int k=1;k<=2;k++)for(int l=1;l<=k;l++){
          double s=0;
          for(int i=0;i<=k;i++)for(int j=0;j<=l;j++)
            s+=choose[k][i]*choose[l][j]*u[i+j][k+l-i-j]*v[i][k-i]*v[j][l-j]*g[x][i][j]*g[z][k-i][l-j];
          g[y][k][l]=g[y][l][k]=s;
        }
      }
      tr=f[0][4];q=g[0][2][2];
   }
};
}
extern "C" __declspec(dllexport) void exactmom(int n,int width,const int *graph,const M* cm,
  const double*diag,const Mat* B,const Mat* U,double* vals,double* result,double* cross){
  auto w=make_unique<Work>();w->setup(graph);
  for(int i=0;i<n;i++){
    w->compute(cm+i*K,diag+i,B[i],U[i],vals+2*i);
    for(int j=0;j<width;j++){
      int b=(i/width)*width+j;
      w->overlap(cm+i*K,cm+b*K,cross[2*(i*width+j)],cross[2*(i*width+j)+1]);
    }
  }
  w->matrix(result);
}