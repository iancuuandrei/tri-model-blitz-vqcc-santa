#!/bin/bash
# cxb.sh <exe> <jobs> <secs> <tag> options... : run and print best per puzzle and the mean
exe=$1; jobs=$2; secs=$3; tag=$4; shift 4
timeout $((secs*4+60)) ./bin/$exe --puzzles work/puzzles.csv --jobs $jobs --secs $secs --threads 6 --prog work/cxb_$tag.prog "$@" > logs/cxb_$tag.log 2>&1
grep -E "^CX|^BAD" logs/cxb_$tag.log | awk -v t="$tag" '/^BAD/{print} /^CX/{s[$2]=s[$2]" "$8; m+=$8; k++; split($15,v,"k"); vis+=v[1]; split($17,w,"k"); acc+=w[1]} END{o=t": mean "sprintf("%.2f",m/k)" vis "sprintf("%.0f",vis/k)"k/s acc "sprintf("%.1f",acc/k)"k/s |"; for(i in s) o=o" "i":"s[i]; print o}'
