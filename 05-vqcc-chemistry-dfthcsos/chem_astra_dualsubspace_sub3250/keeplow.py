from pathlib import Path
src=Path('widecache.cc').read_text()
a=src.index('            int m=-1;')
b=src.index('            phi=Vec::single(m);')
src=src[:a]+'''            // Drop only a pure high pivot. Keep a single low quadratic
            // available to clear the cubic at the end of the schedule.
            S.add(Vec::single(153));
            int m=-1;
            Vec lead[4]{};
            for(int i=9;i<live;i++){
                Vec x=H[i];
                int l=0;
                while((l=x.lead())>=153){
                    if(lead[l-153].lead()<0){lead[l-153]=x;break;}
                    x=x^lead[l-153];
                }
                if(l<153)m=std::max(m,S.reduce(x).lead());
            }
            if(m<0)return 9000+j;
''' + src[b:]
src=src.replace('if(nh!=86)return 10000;', 'if(nh!=86)return 8800+nh;')
Path('keeper.cc').write_text(src)
s=Path('widecache.py').read_text().replace('widecache.dll','keeper.dll').replace('wide.json','keeper.json').replace('75 if p==4 else 6','36 if p==4 else 3')
Path('keeper.py').write_text(s)