#!/bin/bash
# =========================================================
# 脚本功能：使用 Kaldi 进行抗噪识别 + 标点恢复
# =========================================================
# 使用噪声增强模型识别音频文件
# 用法: ./recognize_noisy.sh <wav_file>

set -e

if [ $# -ne 1 ]; then
  echo "用法: $0 <wav_file>"
  echo "示例: $0 /home/jing/kaldi/voice_with_hum.wav"
  exit 1
fi

wav_file=$1

if [ ! -f "$wav_file" ]; then
  echo "Error: 文件 $wav_file 不存在"
  exit 1
fi

# 加载统一配置文件
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "${PROJECT_ROOT}/config.sh"

# 加载 Kaldi 环境
cd "$PROJECT_ROOT"
. ./cmd.sh
. ./path.sh

# 使用配置文件中的模型路径
model_dir="$MODEL_DIR"
graph_dir="$GRAPH_DIR"
lang_dir="$LANG_DIR"

# 检查模型是否存在
if [ ! -f "$model_dir/final.mdl" ]; then
  echo "Error: 模型 $model_dir/final.mdl 不存在"
  exit 1
fi

# 构建解码图（如果不存在）
if [ ! -d "$graph_dir" ]; then
  echo "正在构建解码图..."
  utils/mkgraph.sh --self-loop-scale 1.0 $lang_dir $model_dir $graph_dir
fi

# 创建临时目录
tmp_dir=$(mktemp -d)
echo "临时目录: $tmp_dir"

# 转换音频格式（16kHz, 单声道）
echo "正在转换音频格式..."
converted_wav=$tmp_dir/input.wav
sox "$wav_file" -r 16000 -c 1 -b 16 "$converted_wav"

# 准备数据目录
mkdir -p $tmp_dir/data
utt_id="test_utt"
spk_id="test_spk"

echo "$utt_id $converted_wav" > $tmp_dir/data/wav.scp
echo "$utt_id $spk_id" > $tmp_dir/data/utt2spk
echo "$spk_id $utt_id" > $tmp_dir/data/spk2utt

# 提取 MFCC+Pitch 特征（与训练时使用的配置一致，43维）
echo "正在提取 MFCC+Pitch 特征..."
steps/make_mfcc_pitch.sh --nj 1 --mfcc-config conf/mfcc_hires.conf --pitch-config conf/pitch.conf \
  --cmd "run.pl" $tmp_dir/data $tmp_dir/log $tmp_dir/mfcc
steps/compute_cmvn_stats.sh $tmp_dir/data $tmp_dir/log $tmp_dir/mfcc

# 解码
echo "正在解码..."
decode_dir=$tmp_dir/decode
mkdir -p $decode_dir

# 使用 nnet3-latgen-faster 进行解码
nnet3-latgen-faster \
  --frame-subsampling-factor=3 \
  --frames-per-chunk=50 \
  --acoustic-scale=1.0 \
  --beam=15.0 \
  --lattice-beam=8.0 \
  --max-active=7000 \
  --word-symbol-table=$graph_dir/words.txt \
  $model_dir/final.mdl \
  $graph_dir/HCLG.fst \
  "ark,s,cs:apply-cmvn --norm-means=false --norm-vars=false --utt2spk=ark:$tmp_dir/data/utt2spk scp:$tmp_dir/data/cmvn.scp scp:$tmp_dir/data/feats.scp ark:- |" \
  "ark:|lattice-scale --acoustic-scale=10.0 ark:- ark:- | gzip -c > $decode_dir/lat.1.gz" \
  2>$decode_dir/decode.log

# 获取最佳路径
echo ""
echo "================ 识别结果报告 ================"

# 步骤 A: 获取 Kaldi 的原始文字结果
# 使用变量 raw_text 存起来，而不是直接打印
raw_text=$(lattice-best-path \
  --word-symbol-table=$graph_dir/words.txt \
  "ark:gunzip -c $decode_dir/lat.1.gz |" \
  ark,t:- 2>/dev/null | \
  utils/int2sym.pl -f 2- $graph_dir/words.txt | \
  awk '{$1=""; print $0}' | sed 's/^ //')

# 打印原始结果
echo "[阶段1] Kaldi 原始识别:"
echo "$raw_text"
echo "----------------------------------------------"

# 步骤 B: 调用标点恢复脚本
# 可选模式: "funasr" (精确但需要PyTorch) 或 "lite" (轻量规则引擎)
PUNCTUATE_MODE="${PUNCTUATE_MODE:-lite}"  # 默认使用轻量模式

echo "[阶段2] 标点恢复 (模式: $PUNCTUATE_MODE):"

  # 轻量规则引擎模式 (无需 ML 依赖，适合嵌入式部署)
  if [ -f "operation/add_punctuate_lite.py" ]; then
      punctuated_text=$(echo "$raw_text" | python3 operation/add_punctuate_lite.py)
      echo "$punctuated_text"
  else
      echo "警告: 找不到 operation/add_punctuate_lite.py"
      punctuated_text="$raw_text"
  fi

# 步骤 C: 存入数据库并提取关键词
if [ -f "operation/save_and_extract.py" ]; then
    python3 operation/save_and_extract.py "$raw_text" "$punctuated_text"
fi

echo "=============================================="

# 清理临时文件
rm -rf $tmp_dir