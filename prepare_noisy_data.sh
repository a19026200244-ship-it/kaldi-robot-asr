#!/bin/bash

# 脚本功能：将指定目录下的噪声文件混合到 AISHELL 训练集中
# 用法：./prepare_noisy_data.sh <噪声文件目录>

if [ $# -ne 1 ]; then
  echo "Usage: $0 <path-to-noise-dir>"
  echo "Example: $0 /home/jing/kaldi/noise_data"
  exit 1
fi

noise_src_dir=$(readlink -f $1)
set -e
. ./cmd.sh
. ./path.sh

# 1. 准备噪声数据目录 data/noises
echo "--------------------------------------------------"
echo "Step 1: Preparing noise data directory..."
echo "--------------------------------------------------"

rm -rf data/noises
mkdir -p data/noises

# 遍历噪声目录，重采样为 16k mono，并生成 wav.scp
# 注意：这里假设所有 .wav 文件都是噪声
> data/noises/wav.scp

count=0
for wav in $noise_src_dir/*.wav; do
  [ -e "$wav" ] || continue
  count=$((count+1))
  noise_id="noise_${count}"
  # 使用 sox 转换为 16k, mono，并输出到管道命令
  echo "$noise_id sox \"$wav\" -r 16000 -c 1 -b 16 -t wav - |" >> data/noises/wav.scp
done

if [ $count -eq 0 ]; then
  echo "Error: No .wav files found in $noise_src_dir"
  exit 1
fi

# 生成 utt2spk (噪声不需要区分说话人，统一用 noise_spk)
awk '{print $1 " noise_spk"}' data/noises/wav.scp > data/noises/utt2spk
utils/utt2spk_to_spk2utt.pl data/noises/utt2spk > data/noises/spk2utt

# 获取噪声时长 (数据增强脚本需要)
utils/data/get_reco2dur.sh data/noises

echo "Prepared $count noise files in data/noises"

# 2. 执行数据增强
# 我们将对 data/train (或者 data/train_sp) 进行增强
# 假设我们使用 data/train_sp (经过速度扰动的，效果更好)
src_data=data/train_sp
aug_data=data/train_sp_noisy

if [ ! -d "$src_data" ]; then
  echo "Warning: $src_data not found, falling back to data/train"
  src_data=data/train
fi

echo "--------------------------------------------------"
echo "Step 2: Augmenting data from $src_data to $aug_data..."
echo "--------------------------------------------------"

# 使用 steps/data/augment_data_dir.py
# --bg-snrs: 背景噪声信噪比，这里设置 5, 10, 15, 20 dB
# --num-times: 每个原始语音生成几个增强版本 (这里设为 1，即 1:1 复制一份噪声版)
# --bg-noise-dir: 噪声目录

python3 steps/data/augment_data_dir.py \
  --utt-suffix "noise" \
  --bg-snrs "20:15:10:5" \
  --num-times 1 \
  --bg-noise-dir "data/noises" \
  $src_data $aug_data


# 3. 合并数据
# 我们保留原始干净数据，并加入噪声数据
final_data=data/train_aug

echo "--------------------------------------------------"
echo "Step 3: Combining clean and noisy data into $final_data..."
echo "--------------------------------------------------"

utils/combine_data.sh $final_data $src_data $aug_data

echo "--------------------------------------------------"
echo "Data preparation complete!"
echo "New training data is in: $final_data"
echo "Next steps:"
echo "1. Extract features: steps/make_mfcc_pitch.sh ... $final_data ..."
echo "2. Compute CMVN: steps/compute_cmvn_stats.sh $final_data ..."
echo "3. Align data: steps/align_fmllr.sh ... $final_data ..."
echo "4. Train Chain model using new data and alignments."
echo "--------------------------------------------------"
