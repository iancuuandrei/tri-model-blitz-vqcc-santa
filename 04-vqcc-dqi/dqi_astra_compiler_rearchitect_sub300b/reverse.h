// SPDX-License-Identifier: Apache-2.0
struct Rev{
 FILE*f;U base,remaining;int pos=0;unsigned char* buf;
 void init(Col&c){f=c.f;base=_ftelli64(f);remaining=c.todo;buf=c.buf;}
 template<class T>T next(){
   if(!pos){pos=(int)min<U>(1<<18,remaining);remaining-=pos;
     assert(pos&&!_fseeki64(f,base+remaining,SEEK_SET));assert(fread(buf,1,pos,f)==size_t(pos));}
   T v;pos-=sizeof(T);memcpy(&v,buf+pos,sizeof(T));return v;
 }
};
