#!/usr/bin/env bash
ps -eo pid,etime,args | grep santa_opus55_cleanroom_construct | grep -v grep | grep -E "bin/(cool|cool2|construct|xcone) " | sed -E 's#/mnt/d/tri-model-blitz/03-santa-2026-elf-calc/sota_strike/santa_opus55_cleanroom_construct/##g' | cut -c1-90
