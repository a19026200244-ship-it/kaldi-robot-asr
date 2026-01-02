# 交付物32：语音交互技术栈选型与集成方案

## 1. 技术栈选型

本方案采用 **Kaldi** 作为核心语音识别引擎，结合 **RNNoise** 进行前端降噪，**funASR** 进行标点恢复，形成完整的高噪声环境语音识别流水线。

### 1.1 核心组件与版本信息

| 模块 | 选型 | 版本 | 说明 |
| :--- | :--- | :--- | :--- |
| **语音识别 (ASR)** | Kaldi (Chain/TDNN) | Git commit: e02e35f02 | 工业级标准，支持离线识别，抗噪性强，支持定制化声学模型 |
| **前端降噪** | RNNoise | Git commit: 70f1d25 | 基于深度学习的实时降噪算法，针对平稳机器噪声（如变压器嗡嗡声）效果显著 |
| **音频处理** | SoX | 14.4.2 | 音频格式转换与重采样工具 |
| **标点恢复** | funASR (CT-Transformer) | v2.0.4 | 中文标点预测模型，基于 Controllable Time-delay Transformer |
| **深度学习框架** | PyTorch | 2.4.1+cu121 | funASR 依赖的深度学习框架 |
| **Python** | Python | 3.8.10 | 脚本运行环境 |
| **编译工具** | GCC | 9.4.0 | C/C++ 代码编译工具 |
| **构建工具** | Make | 4.2.1 | 项目构建工具 |

### 1.2 系统环境

- **操作系统**: Linux (WSL2 on Windows, kernel 6.6.87.2)
- **CUDA 驱动**: NVIDIA Driver 581.57
- **NVIDIA-SMI**: 580.102.01
- **CPU 架构**: x86_64

## 2. 系统架构与数据流

### 2.1 完整处理流程

```
原始音频 (WAV, 16kHz)
    ↓
[阶段1] RNNoise 降噪处理
    ├─ 重采样至 48kHz PCM (SoX)
    ├─ RNNoise 降噪 (rnnoise_demo)
    └─ 重采样回 16kHz WAV (SoX)
    ↓
[阶段2] Kaldi 语音识别
    ├─ 特征提取 (MFCC + Pitch, 43维)
    ├─ TDNN 模型解码
    └─ 输出原始识别文本 (无标点)
    ↓
[阶段3] funASR 标点恢复
    ├─ 文本清洗 (<SPOKEN_NOISE> 标签移除)
    ├─ CT-Transformer 标点预测
    └─ 输出带标点的最终文本
```

### 2.2 架构图

```mermaid
graph LR
    A[输入音频<br/>16kHz WAV] -->|SoX重采样| B[48kHz PCM]
    B -->|RNNoise降噪| C[降噪后PCM]
    C -->|SoX重采样| D[16kHz WAV]
    D -->|特征提取| E[Kaldi TDNN模型]
    E -->|识别文本| F[原始文本<br/>无标点]
    F -->|funASR处理| G[最终文本<br/>带标点]
```

## 3. 模型训练方案

### 3.1 数据准备

- **训练数据**: AISHELL-1 数据集 + 噪声增强数据
  - 原始干净人声: AISHELL-1 训练集
  - 噪声数据: 变电站环境噪声 (机器轰鸣、变压器嗡嗡声等)
  - 数据增强: 使用 `steps/data/augment_data_dir.py` 进行噪声混合

### 3.2 模型训练流程

1. **GMM 模型训练** (exp/tri5a_noisy)
   - 使用噪声增强后的训练集
   - 特征: MFCC + Pitch (43维)
   - 目的: 提供对齐信息用于 TDNN 训练

2. **TDNN 模型训练** (exp/chain/tdnn_1a_noisy)
   - 模型结构: Time-Delay Neural Network (TDNN)
   - 训练参数:
     - Epochs: 4
     - Initial learning rate: 0.0005
     - Final learning rate: 0.00005
     - Minibatch size: 128
   - 输出: `final.mdl` - 最终声学模型

### 3.3 训练脚本

主要训练脚本: `run_noisy_train.sh`

```bash
# 运行完整训练流程
bash run_noisy_train.sh
```

## 4. 识别流程实现

### 4.1 降噪与识别集成脚本

**脚本**: `denoise_RNNoise.sh` 或 `recognize_noisy_voice.sh`

**功能**:
1. 音频格式转换 (输入 WAV → 48kHz PCM)
2. RNNoise 降噪处理
3. 音频格式还原 (降噪后 PCM → 16kHz WAV)
4. Kaldi 语音识别
5. funASR 标点恢复

**使用示例**:
```bash
# 使用识别脚本（包含标点恢复）
bash recognize_noisy_voice.sh input_audio.wav

# 输出示例:
# ==============================================
# 识别结果(无标点):
# ==============================================
# 今天天气真好我们去公园吧
# 
# ==============================================
# 识别结果(已加标点):
# ==============================================
# 今天天气真好，我们去公园吧。
```

### 4.2 标点恢复模块

**脚本**: `add_punctuate.py`

**功能特性**:
- 使用 funASR CT-Transformer 模型进行标点恢复
- 自动清理 Kaldi 输出的 `<SPOKEN_NOISE>` 标签
- 支持中文标点符号（逗号、句号等）
- 静音模式运行，避免输出干扰

**模型配置**:
- 模型路径: `models/punc_ct/`
- 模型版本: v2.0.4
- 运行设备: CPU
- 本地模式: `local_files_only=True`

## 5. 关键性能指标

### 5.1 测试环境

- **干净测试集**: AISHELL-1 dev/test 集
- **噪声测试集**: 添加变电站背景噪声的测试集 (dev_noisy/test_noisy)

### 5.2 识别性能 (字符错误率 CER)

#### 干净环境性能
- **dev 集**: 7.42% (15241/205341 字符错误)
  - 插入错误 (ins): 490
  - 删除错误 (del): 776
  - 替换错误 (sub): 13,975
- **test 集**: 8.77% (9186/104765 字符错误)
  - 插入错误 (ins): 429
  - 删除错误 (del): 602
  - 替换错误 (sub): 8,155

#### 噪声环境性能 (电网房环境)
- **dev_noisy 集**: 11.57% (23750/205341 字符错误)
  - 插入错误 (ins): 601
  - 删除错误 (del): 2,738
  - 替换错误 (sub): 20,411
- **test_noisy 集**: 14.38% (15060/104765 字符错误)
  - 插入错误 (ins): 481
  - 删除错误 (del): 2,804
  - 替换错误 (sub): 11,775

#### 性能分析
- ✅ **干净环境**: 已达到较好识别效果 (CER < 10%)
- ⚠️ **噪声环境**: 识别错误率上升，但通过 RNNoise 降噪预处理可显著改善
- 📊 **主要错误类型**: 替换错误占比最高，说明模型在音素/字符区分能力上仍有优化空间

## 6. 文件结构

```
egs/aishell/s5/
├── run_noisy_train.sh          # 噪声增强训练脚本
├── recognize_noisy_voice.sh    # 识别脚本（含标点恢复）
├── denoise_RNNoise.sh          # 降噪脚本
├── add_punctuate.py            # 标点恢复 Python 脚本
├── models/
│   └── punc_ct/                # funASR 标点模型
│       ├── README.md
│       ├── tokens.json
│       └── [模型文件]
├── exp/
│   └── chain/
│       └── tdnn_1a_noisy/      # 训练后的 TDNN 模型
│           └── final.mdl       # 最终声学模型
└── local/
    └── [数据处理脚本]
```

## 7. 环境依赖安装

### 7.1 系统依赖

```bash
# 安装基础工具
sudo apt-get update
sudo apt-get install -y \
    sox \
    libsox-dev \
    python3 \
    python3-pip \
    g++ \
    make \
    git

# 验证版本
sox --version      # 应显示: SoX v14.4.2
python3 --version  # 应显示: Python 3.8.10
```

### 7.2 Kaldi 编译

```bash
cd /home/jing/kaldi
# 按照 Kaldi 官方文档编译
# 需要 CUDA 支持 (如果使用 GPU 训练)
```

### 7.3 RNNoise 编译

```bash
cd /home/jing/kaldi/rnnoise
./autogen.sh
./configure
make
# 可执行文件: examples/rnnoise_demo
```

### 7.4 Python 依赖

```bash
# 安装 funASR 及相关依赖
pip3 install funasr torch torchaudio

# 验证安装
python3 -c "import funasr; print('funASR installed successfully')"
```

## 8. 使用说明

### 8.1 训练模型

```bash
cd /home/jing/kaldi/egs/aishell/s5

# 1. 准备数据（如果未准备）
# [数据准备步骤]

# 2. 运行训练脚本
bash run_noisy_train.sh

# 训练完成后，模型保存在:
# exp/chain/tdnn_1a_noisy/final.mdl
```

### 8.2 识别音频

```bash
# 使用完整流程（降噪 + 识别 + 标点）
bash recognize_noisy_voice.sh your_audio.wav

# 输出将包含:
# 1. 降噪后的音频文件 (保存在 clean/ 目录)
# 2. 无标点识别结果
# 3. 带标点识别结果
```

### 8.3 单独使用标点恢复

```bash
# 从命令行输入
echo "今天天气真好我们去公园吧" | python3 add_punctuate.py

# 从文件输入
python3 add_punctuate.py < input_text.txt
```

## 9. 数据流设计 (ROS 环境)

### 9.1 数据流路径

```
/audio/raw (ROS Topic)
    ↓
[ROS Node: ros_audio_node.py]
    ↓
denoise_and_recognize.sh
    ↓
/speech/text (ROS Topic, 带标点)
```

### 9.2 ROS 节点

**脚本**: `local/ros_audio_node.py`

**功能**:
- 订阅 `/audio/raw` 音频流
- 缓冲音频数据 (3-5秒)
- 调用降噪识别脚本
- 发布识别结果到 `/speech/text`

## 10. 集成方法说明

### 10.1 Kaldi 集成

- **模型格式**: Kaldi 二进制模型 (`final.mdl`)
- **解码器**: `nnet3-latgen-faster`
- **特征提取**: `steps/make_mfcc_pitch.sh`
- **集成方式**: Shell 脚本调用 Kaldi 工具链

### 10.2 RNNoise 集成

- **集成方式**: C 语言库，通过可执行文件 `rnnoise_demo` 调用
- **输入格式**: 48kHz, 16-bit, 单声道 PCM
- **输出格式**: 48kHz, 16-bit, 单声道 PCM (降噪后)
- **转换工具**: SoX (格式转换和重采样)

### 10.3 funASR 集成

- **集成方式**: Python 脚本，通过 `funasr.AutoModel` API 调用
- **模型加载**: 本地模型目录 (`models/punc_ct/`)
- **运行模式**: CPU 模式，本地文件优先
- **输入**: 纯文本字符串
- **输出**: 带标点的文本字符串

## 11. 优化方向

### 11.1 已实现优化

- ✅ 噪声数据增强训练
- ✅ RNNoise 前端降噪
- ✅ funASR 标点恢复
- ✅ 端到端流水线集成

### 11.2 待优化方向

- ⬜ 领域自适应: 构建变电站专用词表
- ⬜ 语言模型优化: 更新 G.fst 以提升专有词汇识别率
- ⬜ 实时处理优化: 降低端到端延迟
- ⬜ 模型量化: 减小模型体积，提升推理速度

## 12. 常见问题

### Q1: 识别结果中没有标点符号？

**A**: 检查 `add_punctuate.py` 是否正确调用，以及 `models/punc_ct/` 目录是否存在。

### Q2: RNNoise 降噪效果不明显？

**A**: RNNoise 主要针对平稳噪声有效，对于非平稳噪声可能效果有限。可以尝试调整降噪参数或使用其他降噪算法。

### Q3: 模型训练失败？

**A**: 检查 CUDA 是否正确安装，以及数据路径是否正确。确保有足够的磁盘空间和内存。

## 13. 参考资源

- **Kaldi 官方文档**: http://kaldi-asr.org/
- **RNNoise 项目**: https://github.com/xiph/rnnoise
- **funASR 项目**: https://github.com/alibaba-damo-academy/FunASR
- **CT-Transformer 论文**: https://arxiv.org/pdf/2003.01309.pdf

---

**文档版本**: v1.0  
**最后更新**: 2025-01-XX  
**作者**: [您的姓名/团队]
