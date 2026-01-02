#!/bin/bash

# ============================================================================
# 功能: 音频降噪 + 语音识别流水线
# 流程: 输入音频 -> ffmpeg重采样(48k) -> RNNoise降噪 -> ffmpeg重采样(16k) -> Kaldi识别
# ============================================================================

set -e

# 加载统一配置文件
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
source "${PROJECT_ROOT}/config.sh"

# 使用配置文件中的路径
# RNNOISE_BIN 和 RECOGNIZE_SCRIPT 已在 config.sh 中定义

# 检查参数
if [ $# -ne 1 ]; then
  echo "用法: $0 <输入音频文件>"
  echo "示例: $0 test_audio.wav"
  exit 1
fi

INPUT_WAV=$1
FILENAME=$(basename "$INPUT_WAV" .wav)
DIRname=$(dirname "$INPUT_WAV")

# 临时文件
CLEAN_DIR="${DIRname}/clean"
if [ ! -d "$CLEAN_DIR" ]; then
  mkdir -p "$CLEAN_DIR"
fi

TMP_48K_PCM="${DIRname}/${FILENAME}_48k.pcm"
TMP_DENOISED_PCM="${DIRname}/${FILENAME}_denoised.pcm"
OUTPUT_WAV="${CLEAN_DIR}/${FILENAME}_clean.wav"

# 检查工具是否存在
if [ ! -f "$RNNOISE_BIN" ]; then
  echo "错误: 找不到 RNNoise 可执行文件: $RNNOISE_BIN"
  echo "请先编译 RNNoise。"
  exit 1
fi

echo "==============================================================="
echo "开始处理: $INPUT_WAV"
echo "==============================================================="

# 2. 预处理: 转换为 RNNoise 需要的格式 (48kHz, 16bit, 单声道, 无头PCM)
echo "[1/3] 正在进行音频格式转换 (-> 48k PCM)..."
# 使用 sox 替代 ffmpeg
# -r 48000: 采样率 48k
# -c 1: 单声道
# -b 16: 16位深度
# -e signed-integer: 有符号整数
# -t raw: 原始 PCM 格式
sox "$INPUT_WAV" -r 48000 -c 1 -b 16 -e signed-integer -t raw "$TMP_48K_PCM"

# 3. 降噪: 使用 RNNoise
echo "[2/3] 正在使用 RNNoise 进行背景降噪..."
# RNNoise 接受 PCM 输入，第一个参数是输入，第二个是输出
"$RNNOISE_BIN" "$TMP_48K_PCM" "$TMP_DENOISED_PCM"

# 4. 后处理: 转换回 Kaldi 需要的格式 (16kHz, 16bit, 单声道, WAV)
echo "[3/3] 正在转换回 WAV 格式并重采样 (-> 16k WAV)..."
# 输入参数: -r 48000 -c 1 -b 16 -e signed-integer -t raw
# 输出参数: -r 16000 (自动推断为 wav 格式)
sox -r 48000 -c 1 -b 16 -e signed-integer -t raw "$TMP_DENOISED_PCM" -r 16000 "$OUTPUT_WAV"

# 5. 调用 Kaldi 识别
echo "==============================================================="
echo "降噪完成! 输出文件: $OUTPUT_WAV"
echo "正在调用 Kaldi 进行识别..."
echo "==============================================================="

# 调用识别脚本识别结果
raw_text=$("$RECOGNIZE_SCRIPT" "$OUTPUT_WAV" )

# 输出识别结果
echo "识别结果:"
echo "$raw_text"

# 清理临时文件
rm -f "$TMP_48K_PCM" "$TMP_DENOISED_PCM"

echo "处理完成。"