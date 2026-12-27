source env.sh
g++ -std=c++20 -O3 -march=native -pthread -idirafter "$src" -idirafter "$sniper" wave.cpp -o wave.next 2>build.log && mv -- wave.next wave
