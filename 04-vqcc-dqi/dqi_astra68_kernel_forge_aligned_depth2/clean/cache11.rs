// SPDX-License-Identifier: Apache-2.0
// Track top-level repeated ANDs on source-emitted data via affine fingerprints.
// The token set represents a polynomial in opaque products. Subsequent host checks are conservative.
use std::collections::{BTreeMap,HashMap};
use std::fs::read;
fn u32at(a:&[u8],p:usize)->usize{u32::from_le_bytes(a[p..p+4].try_into().unwrap()) as usize}
fn u64at(a:&[u8],p:usize)->usize{u64::from_le_bytes(a[p..p+8].try_into().unwrap()) as usize}
fn main(){
 let args:Vec<_>=std::env::args().skip(1).collect();
 let k=read(&args[0]).unwrap();
 let nq=u32at(&k,20);let nr=u32at(&k,28);
 let mut q=vec![0u128;nq];let mut rand=9786943u128;
 // Fingerprinting is only the proposal filter. Exact gate interval certification is done separately.
 let mut token=||{rand^=rand<<23;rand^=rand>>51;rand^=rand<<29;rand&((1u128<<127)-1)};
 let mut pos=104;
 for _ in 0..nr{
    let l=u64at(&k,pos+8);pos+=16;
    let n=u32at(&k,pos);let m=u32at(&k,pos+4);
    for r in 0..m{let id=u32at(&k,pos+8+n+4*r);if id>>31!=0{q[id&0x7fffffff]=token();}}
    pos+=l;
 }
 let mut c=Vec::new();
 for _ in 0..11{let n=u64at(&k,pos+8);pos+=16;c.push(&k[pos..pos+n]);pos+=n;}
 let tags=c[10];let nt=u64at(tags,0);let chars=&tags[8+nt*8..];
 let mut it=0;let mut start=0;
 let mut p=[0usize;3];let mut depth=0;
 let mut pairs=HashMap::new();let mut known=HashMap::new();
 let mut idle=vec![0usize;nq];let mut clean=vec![false;nq];
 let mut nc=vec![0usize;nq];
 let mut stage=String::new();let mut counts=BTreeMap::new();
 for (i,&t) in c[0].iter().enumerate(){
    let mut x=0;let mut y=0;let mut z=0;
    match t&48{
       48=>{x=u32at(c[1],p[0]);y=u32at(c[2],p[0]);z=u32at(c[3],p[0]);p[0]+=4;},
       32=>{x=u32at(c[4],p[1]);y=u32at(c[5],p[1]);p[1]+=4;},
       16=>{x=u32at(c[6],p[2]);p[2]+=4;},_=>{}
    }
    let top=t<128 && depth==0;
    let flag=|a:&str|format!("{} {}",stage,a);
    let touch=match t&48{48=>3,32=>2,16=>1,_=>0};
    for &w in [x,y,z].iter().take(touch){idle[w]=i;}
    match t&127{
       0|64|65|66=>(),1=>if t==129{depth+=1;}else{depth-=1;},
       6=>{let end=u64at(tags,8+it*8);
          let name=std::str::from_utf8(&chars[start..end]).unwrap();start=end;it+=1;
          if name.starts_with("hybrid/"){stage=name[7..].to_string();pairs.clear();known.clear();
             for a in &mut q{*a=token();} clean.fill(false);
          }
       },
       16|32|48=>for &w in [x,y,z].iter().take(touch){nc[w]=i;},
       17=>{q[x]^=if top{1<<127}else{token()};clean[x]=false;},
       18|80=>{q[x]=if top{0}else{token()};nc[x]=i;clean[x]=top;},
       33=>{q[y]^=if top{q[x]}else{token()};nc[x]=i;clean[y]=false;},
       34=>{if top{q.swap(x,y);clean.swap(x,y);}else{q[x]=token();q[y]=token();clean[x]=false;clean[y]=false;}nc[x]=i;nc[y]=i;},
       49=>{
          nc[x]=i;nc[y]=i;
          if top {
           let (u,v)=(q[x].min(q[y]),q[x].max(q[y]));
           if u==0||u==v||u==1<<127||v==1<<127{*counts.entry(flag("linear")).or_insert(0)+=1;}
           let val=*known.entry((u,v)).or_insert_with(&mut token);
           if let Some((j,tx,ty,tz))=pairs.insert((u,v),(i,x,y,z)){
             *counts.entry(flag("duplicates")).or_insert(0)+=1;
             let free1=nc[tz]<=j && z!=tz && x!=tz && y!=tz;
             let free2=nc[z]<=j && z!=tz && tx!=z && ty!=z;
             let cand=(0..nq).filter(|&w|clean[w]&&idle[w]<j).collect::<Vec<_>>();
             if free1||free2{*counts.entry(flag("merge")).or_insert(0)+=1;}
             if !cand.is_empty(){*counts.entry(flag("available")).or_insert(0)+=1;}
             if free1||free2||!cand.is_empty(){
                println!("{} {} {} {} {} {} {} {} {} {} {} {:?}",stage,j,i,tx,ty,tz,x,y,z,free1 as u8,free2 as u8,cand);
             }
           }
           q[z]^=val;
          }else{q[z]=token();}
          clean[z]=false;
       },
       50=>{q[y]=token();q[z]=token();clean[y]=false;clean[z]=false;nc[x]=i;nc[y]=i;nc[z]=i;},
       _=>panic!("op {}",t)
    }
 }
 for (k,v) in counts{eprintln!("{} {}",k,v);}
}

