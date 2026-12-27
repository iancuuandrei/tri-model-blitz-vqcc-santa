source env.sh
g++ -std=c++20 -O3 -march=native -pthread -idirafter "$src" -idirafter "$sniper" segments.cpp -o segments.next 2>segments.build.log && mv -- segments.next segments
