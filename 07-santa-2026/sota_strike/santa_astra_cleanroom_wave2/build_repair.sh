source env.sh
g++ -std=c++20 -O3 -march=native -pthread -idirafter "$src" -idirafter "$sniper" repair_wave.cpp -o repair_wave.next 2>repair_wave.build.log && mv -- repair_wave.next repair_wave
