# SPDX-License-Identifier: Apache-2.0
"""Generate a small one-thread specialization with recomputed traceback and identical tie policy."""
from pathlib import Path
p=Path('trellis.cpp')
s=p.read_text()
s=s.replace('std::vector<uint8_t> hist(m*S);','''std::vector<double> prefix(m*S), cost(m*64);
  std::vector<uint8_t> words(m*64);
  std::vector<int> cnts(m);''')
i=s.index('      std::fill(f.begin()')
j=s.index('      std::swap(d,f);',i)
s=s[:i]+'''      if(goals){
        cnts[j]=cnt;
        std::copy_n(d.data(),S,prefix.data()+j*S);
      }
      std::fill(f.begin(),f.end(),1.e100);
      for(int t=0;t<cnt;t++){
        int b=seen[t]; double w=best[b];
        if(goals){words[j*64+t]=vals[b];cost[j*64+t]=w;}
        for(int i=0;i<S;i++)f[i]=std::min(f[i],d[i^b]+w);
      }
'''+s[j:]
s=s.replace('uint8_t word=hist[j*S+t];output[row*m+j]=word;', '''double bestVal=1.e100;uint8_t word=0;
        for(int p=0;p<cnts[j];p++){
          uint8_t cand=words[64*j+p];
          int z=t^lut[j*64+(cand&63)];
          double v=prefix[j*S+z]+cost[j*64+p];
          if(v<bestVal){bestVal=v;word=cand;}
        }
        output[row*m+j]=word;''')
Path('speed83.cpp').write_text('// Modified 2026 V7-APEX: recompute the 64 edge costs during traceback.\n'+s)
