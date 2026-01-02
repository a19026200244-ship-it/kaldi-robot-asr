# Kaldi AISHELL run.sh 详细执行流程与原理深度解析

## 📋 目录
1. [整体架构概览](#1-整体架构概览)
2. [数据准备阶段](#2-数据准备阶段)
3. [语言模型构建](#3-语言模型构建)
4. [特征提取](#4-特征提取)
5. [GMM训练流程](#5-gmm训练流程)
6. [神经网络训练](#6-神经网络训练)
7. [关键目录结构](#7-关键目录结构)

---

## 1. 整体架构概览

### 1.1 Kaldi 语音识别系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        语音识别系统整体流程                              │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────────────┐
│ 音频输入  │───→│ 特征提取     │───→│ 声学模型     │───→│  解码器(搜索)    │
│  (.wav)  │    │ (MFCC+Pitch)│    │ (GMM/DNN)   │    │  (WFST组合)      │
└──────────┘    └─────────────┘    └─────────────┘    └────────┬─────────┘
                                                               │
┌──────────┐    ┌─────────────┐    ┌─────────────┐            │
│ 文本输出  │←───│  语言模型    │←───│   词典(L)   │←───────────┘
│  识别结果 │    │    (G)      │    │  发音字典   │
└──────────┘    └─────────────┘    └─────────────┘
```

### 1.2 WFST 解码图组成

```
HCLG = H ∘ C ∘ L ∘ G

H: HMM 结构 (状态 → 转移概率)
C: Context (上下文依赖，三音素)
L: Lexicon (词典，发音 → 词)
G: Grammar (语言模型，词序列概率)
```

---

## 2. 数据准备阶段

### 2.1 下载数据 (local/download_and_untar.sh)

```bash
local/download_and_untar.sh $data $data_url data_aishell
local/download_and_untar.sh $data $data_url resource_aishell
```

**下载内容：**
- `data_aishell`: 音频文件 (约 141,925 条)
- `resource_aishell`: 语言资源 (词典、词表等)

### 2.2 词典准备 (local/aishell_prepare_dict.sh)

**输入文件:** `$data/resource_aishell/lexicon.txt`

**输出文件位置:** `data/local/dict/`

| 文件名 | 内容 | 示例 |
|--------|------|------|
| `lexicon.txt` | 词 → 音素序列 | `机器狗 j i1 q i4 g ou3` |
| `silence_phones.txt` | 静音音素 | `sil` |
| `nonsilence_phones.txt` | 非静音音素 | `aa a1 a2 a3 a4 a5 ...` |
| `optional_silence.txt` | 可选静音 | `sil` |
| `extra_questions.txt` | 决策树问题 | 音调分组等 |

**词典格式示例 (lexicon.txt):**
```
SIL sil
<SPOKEN_NOISE> sil
啊 aa a1
机器 j i1 q i4
机器狗 j i1 q i4 g ou3   # ← 如果没有这行，"机器狗"就是OOV
```

**⚠️ 重要：** 这就是您识别"机器狗"失败的根本原因 - 词典中没有这个词的发音！

### 2.3 数据准备 (local/aishell_data_prep.sh)

**处理流程：**

```
├── 原始数据 (wav文件 + 文本转录)
│
├── 扫描所有 .wav 文件
│   └── find $aishell_audio_dir -iname "*.wav"
│
├── 按目录分割为 train/dev/test
│   ├── train: 约 120,098 条
│   ├── dev: 约 14,326 条
│   └── test: 约 7,176 条
│
└── 生成 Kaldi 标准数据文件 (data/train/, data/dev/, data/test/)
    ├── wav.scp    # 录音ID → 音频路径
    ├── text       # 录音ID → 文本转录
    ├── utt2spk    # 录音ID → 说话人ID
    └── spk2utt    # 说话人ID → 录音ID列表
```

**wav.scp 格式：**
```
BAC009S0764W0121 /path/to/BAC009S0764W0121.wav
BAC009S0764W0122 /path/to/BAC009S0764W0122.wav
```

**text 格式：**
```
BAC009S0764W0121 广州 市 房地产 中介 服务 管理 条例
BAC009S0764W0122 我们 的 祖国 是 花园
```

---

## 3. 语言模型构建

### 3.1 准备语言文件 (utils/prepare_lang.sh)

**核心功能：** 将词典转换为 FST (有限状态转换器) 格式

**输入：** `data/local/dict/`
**输出：** `data/lang/`

```
data/lang/
├── L.fst              # 词典 FST (发音 → 词)
├── L_disambig.fst     # 带消歧符号的词典 FST
├── phones.txt         # 音素符号表 (音素 → 整数ID)
├── words.txt          # 词符号表 (词 → 整数ID)
├── oov.txt            # OOV 标记 (<SPOKEN_NOISE>)
├── topo               # HMM 拓扑结构
└── phones/
    ├── silence.txt    # 静音音素列表
    ├── nonsilence.txt # 非静音音素列表
    ├── sets.txt       # 音素聚类集合
    └── roots.txt      # 决策树根节点
```

**L.fst 的作用：**
```
输入序列 (音素):  j i1 q i4 g ou3
        ↓
      L.fst
        ↓
输出 (词):        机器狗
```

### 3.2 训练语言模型 (local/aishell_train_lms.sh)

**原理：** 统计训练文本中词语的共现频率，训练 n-gram 模型

```bash
# 统计词频
cat $text | awk '{for(n=2;n<=NF;n++) print $n; }' | sort | uniq -c

# 训练 3-gram 语言模型
train_lm.sh --arpa --lmtype 3gram-mincount $dir
```

**输出：** `data/local/lm/3gram-mincount/lm_unpruned.gz` (ARPA格式)

**ARPA 格式示例：**
```
\data\
ngram 1=54000
ngram 2=372000
ngram 3=894000

\1-grams:
-3.4567  机器  -0.2345
-3.2341  狗    -0.1234
...

\2-grams:
-2.3456  机器 狗  -0.1234
...

\3-grams:
-1.2345  我 是 机器狗
...
```

### 3.3 编译 G.fst (utils/format_lm.sh)

```bash
utils/format_lm.sh data/lang data/local/lm/3gram-mincount/lm_unpruned.gz \
    data/local/dict/lexicon.txt data/lang_test
```

**输出：** `data/lang_test/G.fst` (语言模型 FST)

---

## 4. 特征提取

### 4.1 MFCC + Pitch 特征 (steps/make_mfcc_pitch.sh)

**处理流程：**

```
音频波形 (.wav, 16kHz)
    │
    ▼
┌───────────────────────────┐
│ 1. 分帧 (25ms窗口, 10ms步长)│
└───────────────────────────┘
    │
    ▼
┌───────────────────────────┐
│ 2. 预加重 + 加窗 (Hamming) │
└───────────────────────────┘
    │
    ▼
┌───────────────────────────┐
│ 3. FFT → 功率谱            │
└───────────────────────────┘
    │
    ▼
┌───────────────────────────┐
│ 4. Mel 滤波器组 (40个)     │
└───────────────────────────┘
    │
    ▼
┌───────────────────────────┐
│ 5. 对数 + DCT → MFCC (13维)│
└───────────────────────────┘
    │
    ▼
┌───────────────────────────┐
│ 6. + Pitch 特征 (3维)      │  ← 音高特征，对中文声调很重要
└───────────────────────────┘
    │
    ▼
最终特征: 16维/帧 (或40维高分辨率)
```

**关键配置文件：**
- `conf/mfcc.conf`: MFCC 配置
- `conf/mfcc_hires.conf`: 高分辨率 MFCC 配置 (用于神经网络)
- `conf/pitch.conf`: 音高特征配置

### 4.2 CMVN (steps/compute_cmvn_stats.sh)

**倒谱均值方差归一化 (Cepstral Mean and Variance Normalization)**

```
目的: 消除说话人和信道差异

原始特征 x → 归一化后 x' = (x - μ) / σ

μ: 均值 (按说话人统计)
σ: 标准差
```

---

## 5. GMM 训练流程

### 5.1 训练流程图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         GMM 训练渐进流程                                 │
└─────────────────────────────────────────────────────────────────────────┘

┌────────┐   对齐   ┌────────┐   对齐   ┌─────────┐   对齐   ┌─────────┐
│ mono   │ ───────→ │ tri1   │ ───────→ │  tri2   │ ───────→ │  tri3a  │
│单音素  │         │三音素  │          │ +delta  │          │LDA+MLLT │
│        │         │delta   │          │delta    │          │         │
└────────┘         └────────┘          └─────────┘          └────┬────┘
                                                                  │
                                                                  │ 对齐
                                                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            tri4a (LDA+MLLT+SAT)                         │
│                        说话人自适应训练 (fMLLR)                          │
└─────────────────────────────────────────────────────────────────────────┘
                                       │
                                       │ 对齐
                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            tri5a (更大的 SAT)                           │
│                     3500 叶子节点, 100000 高斯                           │
└─────────────────────────────────────────────────────────────────────────┘
```

### 5.2 单音素模型 (steps/train_mono.sh)

**原理：** 每个音素用一个独立的 HMM 建模

```
HMM 拓扑 (3状态左右结构):

     a_11        a_22        a_33
    ┌───┐       ┌───┐       ┌───┐
    │   ▼       │   ▼       │   ▼
  ──→ [S1] ────→ [S2] ────→ [S3] ──→
       │         │         │
     b1(o)     b2(o)     b3(o)    ← 发射概率 (GMM)

S1, S2, S3: HMM 状态
a_ij: 转移概率
b_i(o): 发射概率 (每帧特征的似然)
```

**训练过程 (Baum-Welch / EM 算法)：**
1. **初始化**: 用均匀分布初始化 HMM 参数
2. **对齐**: 将特征帧对齐到 HMM 状态
3. **累积统计量**: 计算每个状态的高斯统计量
4. **更新参数**: 更新均值、方差、转移概率
5. **迭代**: 重复步骤 2-4 约 40 次

**关键命令：**
```bash
# 初始化模型
gmm-init-mono ... $dir/0.mdl $dir/tree

# 编译训练图 (每个句子一个 FST)
compile-train-graphs $dir/tree $dir/0.mdl $lang/L.fst ...

# 对齐
gmm-align-compiled ... $dir/$x.mdl "ark:gunzip -c $dir/fsts.JOB.gz|" "$feats" ...

# 累积统计量
gmm-acc-stats-ali $dir/$x.mdl "$feats" "ark:gunzip -c $dir/ali.JOB.gz|" ...

# 更新模型
gmm-est ... $dir/$x.mdl "gmm-sum-accs - $dir/$x.*.acc|" $dir/$[$x+1].mdl
```

### 5.3 三音素模型 (steps/train_deltas.sh)

**原理：** 考虑上下文，每个音素根据左右邻居有不同版本

```
单音素: /a/ → 一个模型

三音素: /a/ 变成多个版本:
  - b-a+n (左边是b, 右边是n)
  - k-a+t (左边是k, 右边是t)
  ...
```

**决策树聚类：**
由于三音素组合太多 (N³)，使用决策树聚类：
```
问题示例:
- 左边音素是元音吗？
- 右边音素是塞音吗？
- 当前音素是 /a/ 吗？

叶子节点 = 共享相同 GMM 的上下文
```

**Delta 特征：**
```
静态特征: x_t
Delta (一阶差分): Δx_t = (x_{t+2} + x_{t+1} - x_{t-1} - x_{t-2}) / 10
Delta-Delta (二阶): Δ²x_t

最终特征: [x_t, Δx_t, Δ²x_t] = 39维 (13*3)
```

### 5.4 LDA+MLLT 模型 (steps/train_lda_mllt.sh)

**LDA (线性判别分析)：**
- 目的: 降维 + 增强区分性
- 将 spliced 特征 (多帧拼接) 投影到低维空间

```
输入: 拼接特征 [x_{t-4}, ..., x_t, ..., x_{t+4}] = 117维 (9帧 × 13维)
LDA 投影: W * x = 40维
```

**MLLT (最大似然线性变换)：**
- 也称为 STC (Semi-tied Covariance)
- 学习一个变换矩阵使高斯分布更接近对角协方差

### 5.5 SAT 模型 (steps/train_sat.sh)

**SAT (说话人自适应训练)：**

```
标准训练: P(O|λ) → 最大化

SAT训练: P(W_s * O|λ) → 最大化
         其中 W_s 是说话人 s 的 fMLLR 变换
```

**fMLLR (特征空间最大似然线性回归)：**
```
x' = A * x + b

A: 变换矩阵
b: 偏置向量
```

这使得模型能更好地处理说话人差异。

### 5.6 解码 (steps/decode.sh, mkgraph.sh)

**构建解码图 (mkgraph.sh)：**

```bash
utils/mkgraph.sh data/lang_test exp/tri5a exp/tri5a/graph
```

**HCLG 图的构建：**
```
1. 准备 G.fst (语言模型)
2. 组合 L ∘ G
3. 确定化和最小化
4. 组合 C ∘ L ∘ G
5. 组合 H ∘ C ∘ L ∘ G
6. 优化 → HCLG.fst
```

**Viterbi 解码：**
```python
# 伪代码
for each frame t:
    for each state s in HCLG:
        # 计算到达状态 s 的最佳路径
        score[t][s] = max(score[t-1][prev_s] + trans[prev_s→s] + emit[s](x_t))
        
# 回溯找最佳路径
best_path = backtrace(score)
```

---

## 6. 神经网络训练

### 6.1 TDNN 训练 (local/nnet3/run_tdnn.sh)

**TDNN (Time Delay Neural Network) 架构：**

```
输入: 高分辨率 MFCC (40维)
      ↓
   ┌─────────────────────────────────────────┐
   │ TDNN Layer 1: 时间上下文 [-1, 0, 1]      │
   │ 输入: 40*3=120维 → 输出: 625维           │
   └─────────────────────────────────────────┘
      ↓
   ┌─────────────────────────────────────────┐
   │ TDNN Layer 2: 时间上下文 [-1, 0, 1]      │
   │ 625*3 → 625维                           │
   └─────────────────────────────────────────┘
      ↓
   ... (更多层)
      ↓
   ┌─────────────────────────────────────────┐
   │ 输出层: softmax                          │
   │ → P(state | features)                   │
   └─────────────────────────────────────────┘
```

### 6.2 Chain 模型 (local/chain/run_tdnn.sh)

**Chain 模型的特点：**
1. **端到端训练**: 直接优化序列级别目标
2. **帧下采样**: 每3帧输出一个状态 (更高效)
3. **LF-MMI 训练**: 最大化正确序列似然

```
传统方法: 交叉熵 (CE) 训练 → 帧级别

Chain 方法: LF-MMI (Lattice-Free MMI) → 序列级别
            优化: max P(正确词序列) / P(所有可能序列)
```

---

## 7. 关键目录结构

```
egs/aishell/s5/
├── cmd.sh                 # 并行命令配置
├── path.sh                # 环境变量
├── run.sh                 # 主训练脚本
│
├── conf/                  # 配置文件
│   ├── mfcc.conf         # MFCC 配置
│   ├── mfcc_hires.conf   # 高分辨率 MFCC
│   ├── pitch.conf        # 音高特征配置
│   └── decode.config     # 解码配置
│
├── local/                 # AISHELL 专用脚本
│   ├── aishell_prepare_dict.sh  # 词典准备
│   ├── aishell_data_prep.sh     # 数据准备
│   ├── aishell_train_lms.sh     # 语言模型训练
│   ├── nnet3/run_tdnn.sh        # TDNN 训练
│   └── chain/run_tdnn.sh        # Chain 模型训练
│
├── steps/                 # 通用训练步骤 (链接到 ../../wsj/s5/steps)
│   ├── train_mono.sh     # 单音素训练
│   ├── train_deltas.sh   # delta 三音素
│   ├── train_lda_mllt.sh # LDA+MLLT
│   ├── train_sat.sh      # SAT
│   ├── align_si.sh       # 说话人无关对齐
│   ├── align_fmllr.sh    # fMLLR 对齐
│   ├── decode.sh         # 解码
│   └── decode_fmllr.sh   # fMLLR 解码
│
├── utils/                 # 通用工具 (链接到 ../../wsj/s5/utils)
│   ├── prepare_lang.sh   # 语言目录准备
│   ├── mkgraph.sh        # 构建解码图
│   └── format_lm.sh      # 格式化语言模型
│
├── data/                  # 数据目录
│   ├── train/            # 训练集
│   ├── dev/              # 开发集
│   ├── test/             # 测试集
│   ├── lang/             # 语言模型目录
│   ├── lang_test/        # 测试用语言模型
│   └── local/
│       ├── dict/         # 词典文件
│       └── lm/           # 语言模型文件
│
└── exp/                   # 实验输出
    ├── mono/             # 单音素模型
    ├── tri1/             # 第一个三音素
    ├── tri2/             # 第二个三音素
    ├── tri3a/            # LDA+MLLT
    ├── tri4a/            # SAT
    ├── tri5a/            # 更大的 SAT
    ├── nnet3/            # 神经网络模型
    └── chain/            # Chain 模型
```

---

## 8. 总结：如何改进您的识别系统

根据以上分析，您的识别问题主要出在：

### 问题1: 词汇表缺失 (OOV)

**解决方案:**
1. 将"机器狗"、"巡检"等词添加到 `data/local/dict/lexicon.txt`
2. 重新运行 `utils/prepare_lang.sh`
3. 重新训练语言模型或至少重建 G.fst

### 问题2: 语言模型偏向

**解决方案:**
1. 创建包含您命令的文本语料
2. 训练专门的语言模型
3. 或使用命令模板匹配后处理

### 问题3: 噪声环境

**解决方案:**
1. 使用更多噪声数据增强训练
2. 使用更强的降噪前处理
3. 考虑使用端到端模型 (如 Whisper)

---

*文档生成时间: 2025-12-28*
*作者: Antigravity AI Assistant*