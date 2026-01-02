#!/bin/bash
# ============================================================================
# 统一配置文件 - 集中管理所有路径和参数
# ============================================================================
# 用法: 在其他脚本中通过 source 引入
#       . ./config.sh  或  source ./config.sh
# ============================================================================

# 自动检测项目根目录 (s5 目录)
# 如果 PROJECT_ROOT 已经设置，则使用已有值；否则自动检测
if [ -z "$PROJECT_ROOT" ]; then
    # 尝试从当前脚本位置推断
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [[ "$SCRIPT_DIR" == */operation ]]; then
        PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
    elif [[ "$SCRIPT_DIR" == */egs/aishell/s5 ]]; then
        PROJECT_ROOT="$SCRIPT_DIR"
    else
        # 默认使用当前目录
        PROJECT_ROOT="$(pwd)"
    fi
fi

# ============================================================================
# 1. Kaldi 相关路径
# ============================================================================
# Kaldi 根目录
export KALDI_ROOT="${KALDI_ROOT:-/home/jing/kaldi}"

# 声学模型目录
export MODEL_DIR="${PROJECT_ROOT}/exp/chain/tdnn_1a_noisy"

# 解码图目录 (使用机器狗专用扩展语言模型)
# 如需使用原始模型，改为: export GRAPH_DIR="${MODEL_DIR}/graph"
export GRAPH_DIR="${MODEL_DIR}/graph_extended"

# 语言模型目录
export LANG_DIR="${PROJECT_ROOT}/data/lang_extended"

# MFCC 配置文件
export MFCC_CONFIG="${PROJECT_ROOT}/conf/mfcc_hires.conf"
export PITCH_CONFIG="${PROJECT_ROOT}/conf/pitch.conf"

# ============================================================================
# 2. RNNoise 降噪相关路径
# ============================================================================
# RNNoise 可执行文件
export RNNOISE_BIN="${KALDI_ROOT}/rnnoise/examples/rnnoise_demo"

# ============================================================================
# 3. 自定义脚本路径 (operation 目录)
# ============================================================================
# 识别脚本
export RECOGNIZE_SCRIPT="${PROJECT_ROOT}/operation/recognize_noisy_voice.sh"

# 降噪+识别脚本
export DENOISE_SCRIPT="${PROJECT_ROOT}/operation/denoise_RNNoise.sh"

# 标点恢复脚本 (轻量版)
export PUNCTUATE_SCRIPT="${PROJECT_ROOT}/operation/add_punctuate_lite.py"

# 数据库存储脚本
export SAVE_EXTRACT_SCRIPT="${PROJECT_ROOT}/operation/save_and_extract.py"

# 数据库查看脚本
export VIEW_DB_SCRIPT="${PROJECT_ROOT}/operation/view_db.py"

# ============================================================================
# 4. 数据存储路径
# ============================================================================
# SQLite 数据库文件
export DATABASE_PATH="${PROJECT_ROOT}/database/recognition_results.db"

# 关键词文件
export KEYWORDS_FILE="${PROJECT_ROOT}/operation/keywords.txt"

# 日志目录 (如果需要)
export LOG_DIR="${PROJECT_ROOT}/logs"

# ============================================================================
# 5. 运行参数配置
# ============================================================================
# 标点恢复模式: "lite" (轻量规则引擎) 或 "funasr" (ML模型)
export PUNCTUATE_MODE="${PUNCTUATE_MODE:-lite}"

# 音频采样率
export SAMPLE_RATE=16000

# 解码参数
export BEAM=15.0
export LATTICE_BEAM=8.0
export MAX_ACTIVE=7000
export ACOUSTIC_SCALE=1.0

# ============================================================================
# 6. ROS 相关配置 (如果使用 ROS)
# ============================================================================
export ROS_AUDIO_TOPIC="/audio/raw"
export ROS_TEXT_TOPIC="/speech/text"
export AUDIO_BUFFER_DURATION=5  # 缓冲时长(秒)

# ============================================================================
# 辅助函数
# ============================================================================

# 检查必要文件是否存在
check_model_exists() {
    if [ ! -f "${MODEL_DIR}/final.mdl" ]; then
        echo "错误: 模型文件不存在: ${MODEL_DIR}/final.mdl"
        return 1
    fi
    return 0
}

check_rnnoise_exists() {
    if [ ! -f "$RNNOISE_BIN" ]; then
        echo "错误: RNNoise 可执行文件不存在: $RNNOISE_BIN"
        return 1
    fi
    return 0
}

# 打印当前配置 (调试用)
print_config() {
    echo "============== 当前配置 =============="
    echo "PROJECT_ROOT:     $PROJECT_ROOT"
    echo "KALDI_ROOT:       $KALDI_ROOT"
    echo "MODEL_DIR:        $MODEL_DIR"
    echo "GRAPH_DIR:        $GRAPH_DIR"
    echo "RNNOISE_BIN:      $RNNOISE_BIN"
    echo "DATABASE_PATH:    $DATABASE_PATH"
    echo "PUNCTUATE_MODE:   $PUNCTUATE_MODE"
    echo "======================================"
}

# 如果直接运行此脚本，打印配置信息
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    print_config
fi
