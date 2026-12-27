#!/bin/bash
# run the sibling's check.sh (kickmix KMB roundtrip + vqk on the KMB + qhdl_alloutcome) on a gen2 output folder
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_wave6_opus55_q36_fusion/gen2
setsid nohup bash check.sh "$1" all > "$1/check.log" 2>&1 < /dev/null &
echo started
