#!/bin/bash

set -e

if [ $# -lt 1 ]; then
  echo "用法: $0 <wav_list.txt>"
  echo "wav_list.txt: 每行一个 wav 路径"
  exit 1
fi

list_file=$1

if [ ! -f "$list_file" ]; then
  echo "Error: $list_file 不存在"
  exit 1
fi

this_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$this_dir"

combos=(
  "1.0 15 8 7000"
  "0.9 18 8 10000"
  "0.8 20 10 12000"
)

echo "组合ID,acwt,beam,lbeam,max_active,utt,文本" > local/sweep_results.csv

combo_id=0
while read -r wav; do
  [ -z "$wav" ] && continue
  combo_id=0
  for c in "${combos[@]}"; do
    combo_id=$((combo_id+1))
    set -- $c
    acwt=$1
    beam=$2
    lbeam=$3
    max_active=$4

    echo "====== 组合 $combo_id: acwt=$acwt beam=$beam lbeam=$lbeam max_active=$max_active, wav=$wav ======"
    DECODE_ACWT=$acwt DECODE_BEAM=$beam DECODE_LBEAM=$lbeam DECODE_MAX_ACTIVE=$max_active \
      ./recognize_noisy.sh "$wav" 2>/dev/null | tail -n 1 | \
      awk -v id=$combo_id -v a=$acwt -v b=$beam -v l=$lbeam -v m=$max_active -v u="$wav" \
        '{print id","a","b","l","m","u","$0}' >> local/sweep_results.csv
  done
done < "$list_file"

echo "结果已写入 local/sweep_results.csv"

