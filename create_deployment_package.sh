#!/bin/bash
# ============================================================================
# 创建Kaldi语音识别系统部署包
# 用法: ./create_deployment_package.sh [输出目录]
# ============================================================================

set -e

OUTPUT_DIR=${1:-./deployment_package}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PACKAGE_NAME="kaldi_asr_deploy_${TIMESTAMP}.tar.gz"

echo "=============================================="
echo "创建 Kaldi ASR 部署包"
echo "=============================================="
echo "输出目录: $OUTPUT_DIR"
echo "包名称: $PACKAGE_NAME"
echo "=============================================="

# 创建临时目录
TEMP_DIR=$(mktemp -d)
echo "临时目录: $TEMP_DIR"

# 创建目录结构
mkdir -p $TEMP_DIR/{models,scripts,config,utils,steps}

echo ""
echo "[1/6] 复制模型文件..."

# 检查模型文件是否存在
if [ ! -f "exp/chain/tdnn_1a_noisy/final.mdl" ]; then
    echo "错误: 找不到模型文件 exp/chain/tdnn_1a_noisy/final.mdl"
    exit 1
fi

# 复制Kaldi模型
echo "  复制声学模型..."
cp -r exp/chain/tdnn_1a_noisy/* $TEMP_DIR/models/tdnn_1a_noisy/ 2>/dev/null || {
    mkdir -p $TEMP_DIR/models/tdnn_1a_noisy
    cp exp/chain/tdnn_1a_noisy/final.mdl $TEMP_DIR/models/tdnn_1a_noisy/
    cp exp/chain/tdnn_1a_noisy/tree $TEMP_DIR/models/tdnn_1a_noisy/
    [ -d exp/chain/tdnn_1a_noisy/graph ] && cp -r exp/chain/tdnn_1a_noisy/graph $TEMP_DIR/models/tdnn_1a_noisy/
}

# 复制语言模型
echo "  复制语言模型..."
if [ -d "data/lang_test" ]; then
    cp -r data/lang_test $TEMP_DIR/models/
else
    echo "  警告: data/lang_test 不存在"
fi

# 复制标点模型
echo "  复制标点恢复模型..."
if [ -d "models/punc_ct" ]; then
    cp -r models/punc_ct $TEMP_DIR/models/
else
    echo "  警告: models/punc_ct 不存在"
fi

echo ""
echo "[2/6] 复制脚本文件..."

# 复制应用脚本
[ -f recognize_noisy_voice.sh ] && cp recognize_noisy_voice.sh $TEMP_DIR/scripts/
[ -f denoise_RNNoise.sh ] && cp denoise_RNNoise.sh $TEMP_DIR/scripts/
[ -f add_punctuate.py ] && cp add_punctuate.py $TEMP_DIR/scripts/
[ -f local/ros_audio_node.py ] && cp local/ros_audio_node.py $TEMP_DIR/scripts/

# 设置脚本权限
chmod +x $TEMP_DIR/scripts/*.sh 2>/dev/null || true
chmod +x $TEMP_DIR/scripts/*.py 2>/dev/null || true

echo ""
echo "[3/6] 复制配置文件..."

# 复制配置文件
cp path.sh $TEMP_DIR/config/
cp cmd.sh $TEMP_DIR/config/
[ -d conf ] && cp -r conf $TEMP_DIR/config/

echo ""
echo "[4/6] 复制工具脚本..."

# 复制必需的utils脚本
REQUIRED_UTILS="int2sym.pl sym2int.pl filter_scp.pl parse_options.sh"
for util in $REQUIRED_UTILS; do
    if [ -f "utils/$util" ]; then
        cp utils/$util $TEMP_DIR/utils/
    fi
done

# 复制必需的steps脚本
[ -f steps/make_mfcc_pitch.sh ] && cp steps/make_mfcc_pitch.sh $TEMP_DIR/steps/
[ -f steps/compute_cmvn_stats.sh ] && cp steps/compute_cmvn_stats.sh $TEMP_DIR/steps/

echo ""
echo "[5/6] 创建部署说明文件..."

# 创建README
cat > $TEMP_DIR/README_DEPLOY.md << 'EOF'
# Kaldi ASR 部署包

## 目录结构
- models/ : 模型文件
  - tdnn_1a_noisy/ : 声学模型
  - lang_test/ : 语言模型
  - punc_ct/ : 标点恢复模型
- scripts/ : 应用脚本
- config/ : 配置文件
- utils/ : 工具脚本
- steps/ : 处理脚本

## 部署步骤
1. 解压到目标目录: tar xzf kaldi_asr_deploy_*.tar.gz -C /opt/kaldi_asr
2. 修改 config/path.sh 中的 KALDI_ROOT 路径
3. 安装系统依赖 (sox, python3, funasr等)
4. 运行测试: scripts/recognize_noisy_voice.sh test.wav

详细说明请参考 DEPLOYMENT_GUIDE.md
EOF

echo ""
echo "[6/6] 打包..."

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 打包
cd $TEMP_DIR
tar czf "$OUTPUT_DIR/$PACKAGE_NAME" *
cd - > /dev/null

# 计算包大小
PACKAGE_SIZE=$(du -h "$OUTPUT_DIR/$PACKAGE_NAME" | cut -f1)

echo ""
echo "=============================================="
echo "部署包创建完成!"
echo "=============================================="
echo "包路径: $OUTPUT_DIR/$PACKAGE_NAME"
echo "包大小: $PACKAGE_SIZE"
echo ""
echo "包含内容:"
echo "  - 声学模型: exp/chain/tdnn_1a_noisy/"
echo "  - 语言模型: data/lang_test/"
echo "  - 标点模型: models/punc_ct/"
echo "  - 应用脚本: scripts/"
echo "  - 配置文件: config/"
echo ""
echo "下一步:"
echo "  1. 将包传输到机器狗: scp $OUTPUT_DIR/$PACKAGE_NAME user@robot:/tmp/"
echo "  2. 在机器狗上解压: tar xzf /tmp/kaldi_asr_deploy_*.tar.gz -C /opt/kaldi_asr"
echo "  3. 参考 DEPLOYMENT_GUIDE.md 完成部署"
echo "=============================================="

# 清理临时目录
rm -rf $TEMP_DIR

