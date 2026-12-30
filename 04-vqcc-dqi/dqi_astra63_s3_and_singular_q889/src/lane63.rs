// SPDX-License-Identifier: Apache-2.0
#[path="vendor/rng.rs"]mod sampler;
fn main(){
 let arg:Vec<u32>=std::env::args().skip(1).map(|a|a.parse().unwrap()).collect();
 let seq:[u32;8]=arg.try_into().unwrap();
 let mut rng=sampler::ChaCha8::new(sampler::derive_keys(&seq,1)[0]);
 let mut rv=[1u16;256];
 for k in 0..12{let r=rng.next();for j in 0..256{rv[j]+=(((r[j/64]>>(j%64))&1)as u16)<<k;}}
 for x in rv{print!("{} ",x);}
}
