#!/bin/bash

# 准备噪声数据目录
# 用法: local/prepare_noise_data.sh <noise-dir> <output-data-dir>

if [ $# -ne 2 ]; then
  echo "Usage: $0 <noise-dir> <output-data-dir>"
  exit 1
fi

noise_dir=$(readlink -f $1)
data_dir=$2

mkdir -p $data_dir

# 检查噪声目录是否存在
if [ ! -d "$noise_dir" ]; then
  echo "Error: Noise directory $noise_dir not found."
  exit 1
fi

echo "Preparing noise data from $noise_dir..."

# 清空输出文件
> $data_dir/wav.scp
> $data_dir/reco2dur

# 生成 wav.scp 和 reco2dur
# 使用 sox 管道强制转换为 16k/16bit/mono
# 同时使用 sox --i -D 获取时长
find $noise_dir -name "*.wav" | sort | while read wav; do
  id=$(basename $wav .wav)
  # 替换文件名中的空格和特殊字符
  id=$(echo $id | tr ' ' '_' | tr '-' '_')
  
  # 获取时长
  dur=$(sox --i -D "$wav" 2>/dev/null)
  
  # 检查时长是否获取成功
  if [ -z "$dur" ]; then
    echo "Warning: Skipping corrupted file $wav" >&2
    continue
  fi

  # 写入 wav.scp
  echo "noise_$id sox \"$wav\" -r 16000 -c 1 -b 16 -t wav - |" >> $data_dir/wav.scp
  
  # 写入 reco2dur
  echo "noise_$id $dur" >> $data_dir/reco2dur
done

# 生成 utt2spk
cat $data_dir/wav.scp | awk '{print $1 " " $1}' > $data_dir/utt2spk
cp $data_dir/utt2spk $data_dir/spk2utt

# 生成 reco2file_and_channel
cat $data_dir/wav.scp | awk '{print $1 " " $1 " A"}' > $data_dir/reco2file_and_channel

# 验证数据目录
utils/validate_data_dir.sh --no-text --no-feats $data_dir

echo "Noise data prepared in $data_dir"