// SPDX-License-Identifier: Apache-2.0
// Value trace of the annotated, locally emitted circuit. Independent lane replay.
#[path="vendor/rng.rs"] mod sampler;
use std::fs::read;
fn u32at(a:&[u8],p:usize)->usize{u32::from_le_bytes(a[p..p+4].try_into().unwrap()) as usize}
fn u64at(a:&[u8],p:usize)->usize{u64::from_le_bytes(a[p..p+8].try_into().unwrap()) as usize}
fn main(){
 let args:Vec<_>=std::env::args().skip(1).collect();
 let k=read(&args[0]).unwrap();let inp=read(&args[1]).unwrap();
 let nq=u32at(&k,20);let nb=u32at(&k,24);let nr=u32at(&k,28);
 let mut q=vec![0u8;nq];let mut b=vec![0u8;nb];
 let nshots=inp.len()/8364; assert!(nshots<=8 && inp.len()%8364==0);
 let mut rngs=Vec::new();let mut lanes=Vec::new();let mut expected=0u8;
 for (j,a) in inp.chunks_exact(8364).enumerate(){
    lanes.push(a[0] as usize);expected|=a[1]<<j;
    let key:[u32;8]=std::array::from_fn(|i|u32at(a,2+4*i) as u32);
    rngs.push(sampler::ChaCha8::new(sampler::derive_keys(&key,1)[0]));
 }
 let mut pos=104;
 for _ in 0..nr{
    let l=u64at(&k,pos+8);pos+=16;
    let n=u32at(&k,pos);
    let name=std::str::from_utf8(&k[pos+8..pos+8+n]).unwrap();
    let idx=name[1..].parse::<usize>().unwrap()+if name.starts_with('S'){0}else{70};
    for r in 0..12{
       let id=u32at(&k,pos+8+n+4*r);let t=id&0x7fffffff;
       let dst=if t!=id{&mut q[t]}else{&mut b[t]};
       for (j,a) in inp.chunks_exact(8364).enumerate(){*dst |= ((a[34+2*idx+r/8]>>(r%8))&1)<<j;}
    }
    pos+=l;
 }
 let ini=q.clone();let mut c=Vec::new();
 for _ in 0..11{let n=u64at(&k,pos+8);pos+=16;c.push(&k[pos..pos+n]);pos+=n;}
 let tags=c[10];let nt=u64at(tags,0);let chars=&tags[8+nt*8..];
 let mut it=0;let mut start=0;
 let mut p=[0usize;5];let mut stack=Vec::new();let mut live=255u8;let mut phase=0u8;let mut draws=0;
 for (op,&t) in c[0].iter().enumerate(){
    let mut x=0;let mut y=0;let mut z=0;
    match t&48{
       48=>{x=u32at(c[1],p[0]);y=u32at(c[2],p[0]);z=u32at(c[3],p[0]);p[0]+=4;},
       32=>{x=u32at(c[4],p[1]);y=u32at(c[5],p[1]);p[1]+=4;},
       16=>{x=u32at(c[6],p[2]);p[2]+=4;},_=>{}
    }
    let mut bb=0;
    if t&64!=0 {bb=u32at(c[7],p[3]);p[3]+=4;}
    let mut a=live;
    if t&128!=0 {a&=b[u32at(c[8],p[4])];p[4]+=4;}
    let mut r=0u8;
    if t&127==80 || t&127==18{
       for (j,rng) in rngs.iter_mut().enumerate(){
          let lane=lanes[j];r|=(((rng.next()[lane/64]>>(lane%64)) & 1)as u8)<<j;
       }
       if draws<12{println!("rng {} {}",draws,r);}
       draws+=1;
    }
    match t&127{
       0=>phase^=a,1=>if t==129{stack.push(live);live=a;}else{live=stack.pop().unwrap();},
       6=>{let end=u64at(tags,8+it*8);
          let name=std::str::from_utf8(&chars[start..end]).unwrap();start=end;it+=1;
          if name.starts_with("probe/"){
             let mut parts=name.split('/').skip(1);
             let stage=parts.next().unwrap();let role=parts.next().unwrap();
             print!("{} {} {}",op,stage,role);
             for seq in parts{
                let bits:Vec<_>=seq.split(',').map(|s|q[s.parse::<usize>().unwrap()]).collect();
                print!(" ");
                for j in 0..nshots{
                  if j>0{print!(",");}
                  for ch in bits.chunks(4).rev(){let v=ch.iter().enumerate().fold(0,|v,(i,x)|v|(((x>>j)&1)<<i));print!("{:x}",v);}
                }
             }
             println!();
          }
       },
       16=>phase^=q[x]&a,17=>q[x]^=a,18=>q[x]&=!a,32=>phase^=q[x]&q[y]&a,33=>q[y]^=q[x]&a,
       34=>{let d=(q[x]^q[y])&a;q[x]^=d;q[y]^=d;},
       48=>phase^=q[x]&q[y]&q[z]&a,49=>q[z]^=q[x]&q[y]&a,
       50=>{let d=(q[y]^q[z])&q[x]&a;q[y]^=d;q[z]^=d;},
       64=>b[bb]&=!a,65=>b[bb]|=a,66=>b[bb]^=a,
       80=>{phase^=q[x]&r&a;b[bb]=(b[bb]&!a)|(r&a);q[x]&=!a;},
       _=>panic!("op {}",t)
    }
 }
 for j in 0..nshots{let n=q.iter().zip(&ini).filter(|(x,y)|((**x^**y)>>j)&1!=0).count();println!("out {} {} {}",j,n,((phase^expected)>>j)&1);}
}

