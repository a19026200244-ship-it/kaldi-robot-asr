# Kaldi 语音识别系统 - 机器狗部署指南

## 目录
1. [部署概述](#部署概述)
2. [必需文件清单](#必需文件清单)
3. [机器狗环境配置](#机器狗环境配置)
4. [部署步骤](#部署步骤)
5. [性能优化建议](#性能优化建议)
6. [测试验证](#测试验证)
7. [故障排查](#故障排查)

---

## 部署概述

### 系统架构
```
机器狗音频采集
    ↓
ROS 节点 (ros_audio_node.py)
    ↓
降噪脚本 (denoise_RNNoise.sh)
    ↓
Kaldi 识别 (recognize_noisy_voice.sh)
    ↓
标点恢复 (add_punctuate.py)
    ↓
ROS Topic (/speech/text) → 机器狗控制模块
```

### 部署目标
- **实时性**: 端到端延迟 < 2秒
- **准确性**: CER < 10% (噪声环境)
- **资源占用**: CPU使用率 < 80%，内存占用 < 4GB
- **稳定性**: 7x24小时连续运行

---

## 必需文件清单

### 1. 核心模型文件 (必须)

```bash
# Kaldi 声学模型
exp/chain/tdnn_1a_noisy/
├── final.mdl                    # ✅ 最终声学模型 (必需)
├── tree                        # ✅ 决策树 (必需)
├── graph/
│   ├── HCLG.fst                # ✅ 解码图 (必需)
│   └── words.txt               # ✅ 词汇表 (必需)
└── cmvn_opts                   # ✅ CMVN选项 (必需)

# 语言模型
data/lang_test/
├── L.fst                       # ✅ 词典FST (必需)
├── G.fst                       # ✅ 语言模型FST (必需)
├── phones/                     # ✅ 音素集 (必需)
│   ├── disambig.int
│   ├── silence.csl
│   └── nonsilence.csl
└── words.txt                   # ✅ 词汇表 (必需)

# 标点恢复模型
models/punc_ct/                 # ✅ funASR标点模型目录 (必需)
├── config.yaml
├── model.pb
├── tokens.json
└── [其他模型文件]
```

### 2. Kaldi 工具链 (必须)

```bash
# Kaldi 根目录结构 (最小化)
kaldi/
├── src/
│   ├── nnet3bin/               # ✅ nnet3工具
│   │   ├── nnet3-latgen-faster
│   │   └── nnet3-compute
│   ├── featbin/                # ✅ 特征提取工具
│   │   ├── compute-mfcc-feats
│   │   ├── compute-pitch-feats
│   │   ├── apply-cmvn
│   │   └── paste-feats
│   ├── latbin/                 # ✅ 词图工具
│   │   ├── lattice-best-path
│   │   └── lattice-scale
│   ├── gmmbin/                 # (可选，如果使用GMM)
│   └── fstbin/                 # ✅ FST操作工具
│       ├── fstcompile
│       └── fsttablecompose
├── tools/
│   ├── openfst/                # ✅ OpenFST库 (必需)
│   │   └── bin/
│   │       ├── fstcompile
│   │       ├── fstdeterminize
│   │       └── [其他FST工具]
│   └── config/
│       └── common_path.sh      # ✅ 路径配置 (必需)
└── egs/aishell/s5/
    ├── utils/                  # ✅ Kaldi工具脚本 (必需)
    │   ├── int2sym.pl
    │   ├── sym2int.pl
    │   └── [其他perl脚本]
    ├── steps/                  # ✅ 处理脚本 (必需)
    │   ├── make_mfcc_pitch.sh
    │   └── compute_cmvn_stats.sh
    ├── conf/                   # ✅ 配置文件 (必需)
    │   ├── mfcc_hires.conf
    │   └── pitch.conf
    ├── path.sh                 # ✅ 环境配置 (必需)
    └── cmd.sh                  # ✅ 命令配置 (必需)
```

### 3. 应用脚本 (必须)

```bash
egs/aishell/s5/
├── recognize_noisy_voice.sh    # ✅ 识别脚本 (必需)
├── denoise_RNNoise.sh          # ✅ 降噪脚本 (必需，如果使用RNNoise)
├── add_punctuate.py            # ✅ 标点恢复脚本 (必需)
└── local/
    └── ros_audio_node.py       # ✅ ROS节点 (必需)
```

### 4. 外部依赖工具 (必须)

```bash
# RNNoise (如果使用降噪)
rnnoise/
└── examples/
    └── rnnoise_demo            # ✅ RNNoise可执行文件 (必需)

# SoX (音频处理)
/usr/bin/sox                    # ✅ 系统安装 (必需)

# Python 依赖
python3                         # ✅ Python 3.8+ (必需)
├── funasr                      # ✅ funASR库 (必需)
└── torch                       # ✅ PyTorch (必需，用于funASR)
```

### 5. 配置文件 (必须)

```bash
egs/aishell/s5/
├── path.sh                     # ✅ Kaldi路径配置
├── cmd.sh                      # ✅ 命令执行配置
└── conf/
    ├── mfcc_hires.conf         # ✅ MFCC特征配置
    └── pitch.conf              # ✅ Pitch特征配置
```

---

## 机器狗环境配置

### 1. 系统要求

#### 操作系统
```bash
# 推荐: Ubuntu 20.04 LTS 或 Ubuntu 22.04 LTS
# 架构: x86_64 或 ARM64 (取决于机器狗平台)
# 内核: Linux 5.4+

# 检查系统
uname -a
lsb_release -a
```

#### 硬件要求
- **CPU**: 4核心以上 (推荐 8核心)
- **内存**: 至少 4GB RAM (推荐 8GB)
- **存储**: 至少 10GB 可用空间
- **音频**: 支持 16kHz 采样率的麦克风阵列

### 2. 基础环境安装

#### 2.1 系统依赖
```bash
# 更新系统
sudo apt-get update
sudo apt-get upgrade -y

# 安装基础工具
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    sox \
    libsox-dev \
    python3 \
    python3-pip \
    perl \
    bc \
    gawk \
    libatlas-base-dev \
    liblapack-dev \
    libblas-dev

# 如果机器狗是ARM架构，安装ARM优化库
# sudo apt-get install -y libopenblas-dev
```

#### 2.2 Python 环境
```bash
# 安装 Python 依赖
pip3 install --upgrade pip
pip3 install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip3 install funasr modelscope

# 验证安装
python3 -c "import torch; import funasr; print('OK')"
```

#### 2.3 ROS 环境 (如果使用ROS)
```bash
# 安装 ROS (根据机器狗使用的ROS版本)
# ROS Melodic (Ubuntu 18.04)
sudo sh -c 'echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros-latest.list'
sudo apt-key adv --keyserver 'hkp://keyserver.ubuntu.com:80' --recv-key C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654
sudo apt-get update
sudo apt-get install -y ros-melodic-desktop-full

# 初始化 ROS
source /opt/ros/melodic/setup.bash
echo "source /opt/ros/melodic/setup.bash" >> ~/.bashrc

# ROS Noetic (Ubuntu 20.04) - 类似命令，替换 melodic 为 noetic
```

### 3. Kaldi 编译 (嵌入式平台优化)

#### 3.1 下载 Kaldi
```bash
cd /opt  # 或机器狗的工作目录
git clone https://github.com/kaldi-asr/kaldi.git
cd kaldi
```

#### 3.2 编译工具链 (tools/)
```bash
cd tools
# 安装依赖
sudo apt-get install -y \
    zlib1g-dev \
    libbz2-dev \
    liblzma-dev \
    libicu-dev

# 编译 OpenFST
make -j$(nproc)

# 编译其他工具
extras/install_mkl.sh  # Intel MKL (可选，提升性能)
# 或使用 OpenBLAS (ARM平台推荐)
# extras/install_openblas.sh
```

#### 3.3 编译 Kaldi 核心 (src/)
```bash
cd ../src

# 配置 (CPU版本，无需CUDA)
./configure --shared --mathlib=OPENBLAS --use-cuda=no

# 编译 (多线程加速)
make -j$(nproc) depend
make -j$(nproc)

# 验证编译
echo $?  # 应该返回 0
```

#### 3.4 优化编译选项 (嵌入式平台)
```bash
# 编辑 src/kaldi.mk，添加优化选项
# CXXFLAGS += -O3 -march=native -mtune=native  # 针对当前CPU优化
# 或 ARM平台:
# CXXFLAGS += -O3 -mcpu=cortex-a72 -mtune=cortex-a72
```

### 4. RNNoise 编译 (如果使用)
```bash
cd /opt
git clone https://github.com/xiph/rnnoise.git
cd rnnoise
./autogen.sh
./configure
make -j$(nproc)

# 测试
cd examples
./rnnoise_demo test.pcm output.pcm
```

### 5. 模型文件部署

#### 5.1 创建部署目录结构
```bash
# 在机器狗上创建目录
DEPLOY_DIR=/opt/kaldi_asr
sudo mkdir -p $DEPLOY_DIR/{models,scripts,config}
sudo chown -R $USER:$USER $DEPLOY_DIR

# 复制模型文件
cd $DEPLOY_DIR
# 从训练服务器复制以下目录:
# - exp/chain/tdnn_1a_noisy/
# - data/lang_test/
# - models/punc_ct/
```

#### 5.2 复制脚本文件
```bash
# 复制应用脚本
cp /path/to/training/recognize_noisy_voice.sh $DEPLOY_DIR/scripts/
cp /path/to/training/add_punctuate.py $DEPLOY_DIR/scripts/
cp /path/to/training/local/ros_audio_node.py $DEPLOY_DIR/scripts/

# 复制配置文件
cp /path/to/training/path.sh $DEPLOY_DIR/config/
cp /path/to/training/cmd.sh $DEPLOY_DIR/config/
cp -r /path/to/training/conf/ $DEPLOY_DIR/config/
```

#### 5.3 修改路径配置
```bash
# 编辑 path.sh，修改 KALDI_ROOT
cd $DEPLOY_DIR/config
sed -i "s|KALDI_ROOT=\".*\"|KALDI_ROOT=\"/opt/kaldi\"|g" path.sh

# 编辑脚本中的路径引用
cd $DEPLOY_DIR/scripts
sed -i "s|exp/chain/tdnn_1a_noisy|$DEPLOY_DIR/models/tdnn_1a_noisy|g" recognize_noisy_voice.sh
sed -i "s|data/lang_test|$DEPLOY_DIR/models/lang_test|g" recognize_noisy_voice.sh
sed -i "s|models/punc_ct|$DEPLOY_DIR/models/punc_ct|g" add_punctuate.py
```

---

## 部署步骤

### 步骤1: 准备部署包
```bash
# 在训练服务器上创建部署包
DEPLOY_PKG=kaldi_asr_deploy_$(date +%Y%m%d).tar.gz

tar czf $DEPLOY_PKG \
    exp/chain/tdnn_1a_noisy/final.mdl \
    exp/chain/tdnn_1a_noisy/tree \
    exp/chain/tdnn_1a_noisy/graph/ \
    data/lang_test/ \
    models/punc_ct/ \
    recognize_noisy_voice.sh \
    add_punctuate.py \
    local/ros_audio_node.py \
    path.sh \
    cmd.sh \
    conf/ \
    utils/ \
    steps/make_mfcc_pitch.sh \
    steps/compute_cmvn_stats.sh

# 传输到机器狗
scp $DEPLOY_PKG user@robot_dog:/tmp/
```

### 步骤2: 在机器狗上安装
```bash
# SSH 到机器狗
ssh user@robot_dog

# 解压部署包
cd /opt
sudo tar xzf /tmp/kaldi_asr_deploy_*.tar.gz -C kaldi_asr
cd kaldi_asr

# 设置权限
chmod +x scripts/*.sh scripts/*.py
```

### 步骤3: 配置环境变量
```bash
# 编辑 ~/.bashrc 或创建启动脚本
cat >> ~/.bashrc << EOF

# Kaldi ASR Environment
export KALDI_ROOT=/opt/kaldi
export DEPLOY_DIR=/opt/kaldi_asr
source \$DEPLOY_DIR/config/path.sh
source \$DEPLOY_DIR/config/cmd.sh
export PATH=\$DEPLOY_DIR/scripts:\$PATH
EOF

source ~/.bashrc
```

### 步骤4: 验证安装
```bash
# 测试 Kaldi 工具
which nnet3-latgen-faster
which compute-mfcc-feats

# 测试识别脚本
cd $DEPLOY_DIR/scripts
./recognize_noisy_voice.sh /path/to/test_audio.wav

# 测试 Python 环境
python3 add_punctuate.py "测试文本"
```

### 步骤5: 启动 ROS 节点
```bash
# 启动 ROS 核心 (如果尚未启动)
roscore &

# 启动语音识别节点
cd $DEPLOY_DIR/scripts
python3 ros_audio_node.py
```

---

## 性能优化建议

### 1. 模型优化

#### 1.1 模型量化 (减小体积，提升速度)
```bash
# Kaldi 模型已经是二进制格式，体积较小
# 可以尝试模型裁剪 (需要重新训练)
```

#### 1.2 解码图优化
```bash
# 使用较小的beam宽度
# 在 recognize_noisy_voice.sh 中修改:
# --beam=15.0  # 可以降低到 10.0 或 8.0
# --lattice-beam=8.0  # 可以降低到 5.0
```

### 2. 特征提取优化

#### 2.1 使用并行处理
```bash
# 修改 cmd.sh，使用多线程
export decode_cmd="run.pl --mem 2G --num-threads 2"
```

#### 2.2 缓存CMVN统计
```bash
# 预先计算CMVN统计，避免重复计算
```

### 3. 系统优化

#### 3.1 CPU 绑定
```bash
# 使用 taskset 绑定CPU核心
taskset -c 0-3 python3 ros_audio_node.py
```

#### 3.2 进程优先级
```bash
# 提高进程优先级
nice -n -10 python3 ros_audio_node.py
```

#### 3.3 内存优化
```bash
# 限制内存使用
ulimit -v 4194304  # 4GB限制
```

### 4. 延迟优化

#### 4.1 减少音频缓冲时间
```python
# 在 ros_audio_node.py 中:
BUFFER_DURATION = 3  # 从5秒减少到3秒
```

#### 4.2 流式处理 (高级)
```bash
# 实现流式识别，不需要等待完整音频
# 需要使用 Kaldi 的在线解码器
```

---

## 测试验证

### 1. 功能测试
```bash
# 测试音频识别
./recognize_noisy_voice.sh test_audio.wav

# 测试标点恢复
echo "今天天气真好我们去公园吧" | python3 add_punctuate.py

# 测试ROS节点
rostopic echo /speech/text
```

### 2. 性能测试
```bash
# 测量端到端延迟
time ./recognize_noisy_voice.sh test_audio.wav

# 监控资源使用
top -p $(pgrep -f ros_audio_node)
```

### 3. 准确性测试
```bash
# 使用测试集验证
# 计算WER/CER (需要参考文本)
```

---

## 故障排查

### 问题1: 找不到 Kaldi 工具
```bash
# 检查路径配置
echo $KALDI_ROOT
which nnet3-latgen-faster

# 解决: 确保 path.sh 正确配置
source /opt/kaldi_asr/config/path.sh
```

### 问题2: 内存不足
```bash
# 检查内存使用
free -h
ps aux | grep kaldi

# 解决: 
# - 减少beam宽度
# - 使用较小的模型
# - 增加swap空间
```

### 问题3: 识别延迟过高
```bash
# 检查CPU使用率
top

# 解决:
# - 减少音频缓冲时间
# - 优化解码参数
# - 使用更快的硬件
```

### 问题4: ROS节点无法启动
```bash
# 检查ROS环境
echo $ROS_DISTRO
which rospy

# 解决:
source /opt/ros/melodic/setup.bash  # 根据实际版本
```

### 问题5: funASR标点恢复失败
```bash
# 检查模型文件
ls -la models/punc_ct/

# 检查Python依赖
python3 -c "import funasr; print(funasr.__version__)"

# 解决: 重新安装funASR或检查模型路径
```

---

## 最小部署清单总结

### 必须文件 (约 500MB-1GB)
1. ✅ Kaldi 编译后的二进制工具 (~100MB)
2. ✅ 声学模型 final.mdl (~50-100MB)
3. ✅ 解码图 graph/ (~100-200MB)
4. ✅ 语言模型 lang_test/ (~50-100MB)
5. ✅ funASR标点模型 models/punc_ct/ (~200-500MB)
6. ✅ 脚本和配置文件 (~10MB)

### 可优化项
- ⚠️ funASR模型较大，可以考虑使用更小的模型或量化
- ⚠️ 解码图可以进一步压缩
- ⚠️ 可以移除训练相关的工具和脚本

---

## 快速部署检查清单

- [ ] 系统依赖已安装 (sox, python3, perl等)
- [ ] Kaldi已编译完成
- [ ] 模型文件已复制到机器狗
- [ ] 路径配置已更新 (path.sh)
- [ ] 脚本权限已设置 (chmod +x)
- [ ] 环境变量已配置 (.bashrc)
- [ ] 功能测试通过
- [ ] 性能测试满足要求 (< 2秒延迟)
- [ ] ROS节点启动正常
- [ ] 日志记录已配置

---

**最后更新**: 2025-01-XX  
**版本**: v1.0

