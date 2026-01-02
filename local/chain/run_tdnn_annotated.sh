#!/usr/bin/env bash

# ============================================================================
# Chain 模型 (LF-MMI) TDNN 训练脚本 - 带详细中文注释
# ============================================================================
# 基于 Switchboard run_tdnn_7h.sh 改编，用于 AISHELL 中文语音识别
#
# Chain 模型是什么：
#   Chain 是一种基于序列判别训练的端到端声学模型训练方法，核心是
#   LF-MMI (Lattice-Free Maximum Mutual Information) 准则。
#
# 与传统 nnet3 TDNN 的区别：
#   1. 损失函数不同：
#      - nnet3: 帧级交叉熵（每帧独立优化）
#      - chain: 序列级 MMI（整个句子联合优化，直接最大化正确序列概率）
#
#   2. 训练效率：
#      - nnet3: 需要生成大量候选词图（lattice），慢
#      - chain: 无需词图生成（lattice-free），快 10+ 倍
#
#   3. 性能表现：
#      - nnet3: CER ~8.6%
#      - chain: CER ~7.4%（提升约 14%）
#
# 为什么叫"Chain"：
#   因为使用了特殊的"链式"HMM 拓扑结构（允许状态跳跃，更灵活）
# ============================================================================

set -e  # 遇到错误立即退出

# ----------------------------------------------------------------------------
# 配置参数部分
# ----------------------------------------------------------------------------

# 实验配置
affix=                # 实验后缀（用于区分不同实验）
stage=0               # 从哪个阶段开始运行（用于断点续跑）
train_stage=-10       # 神经网络训练的起始阶段
get_egs_stage=-10     # 训练样本准备的起始阶段
dir=exp/chain/tdnn_1a # 输出目录（注意：_sp 会自动添加）
decode_iter=          # 指定解码用的模型迭代次数（默认用 final）

# ----------------------------------------------------------------------------
# 神经网络训练超参数
# ----------------------------------------------------------------------------

# 训练轮数和学习率
num_epochs=4                    # 训练 4 个 epoch（遍历数据 4 次）
initial_effective_lrate=0.001   # 初始学习率（较大，快速收敛）
final_effective_lrate=0.0001    # 最终学习率（较小，精细调优）
                                # 学习率会在训练过程中线性衰减

# 梯度和参数约束
max_param_change=2.0            # 每次更新的最大参数变化量
                                # 防止梯度爆炸，保证训练稳定性

final_layer_normalize_target=0.5 # 最终层归一化目标（控制输出层的规模）

# 并行和批处理
num_jobs_initial=2              # 初始并行任务数（少，内存占用小）
num_jobs_final=12               # 最终并行任务数（多，充分利用 GPU）
                                # 训练过程中会逐步增加并行度

minibatch_size=128              # 每个 minibatch 的 chunk 数量
                                # 越大训练越快，但需要更多 GPU 显存

frames_per_eg=150,110,90        # 每个训练样本的帧数（多尺度训练）
                                # 使用不同长度的样本增强模型鲁棒性

# 数据管理
remove_egs=true                 # 训练完成后删除训练样本（节省空间）
common_egs_dir=                 # 共享训练样本目录（多实验共用，节省空间）

# ----------------------------------------------------------------------------
# Chain 模型特有参数
# ----------------------------------------------------------------------------

xent_regularize=0.1             # 交叉熵正则化系数
                                # Chain 模型会同时优化两个目标：
                                #   1. 主目标：LF-MMI 损失（序列级）
                                #   2. 辅助目标：交叉熵损失（帧级，权重 0.1）
                                # 辅助目标防止过拟合，稳定训练

# End configuration section.
echo "$0 $@"  # 打印命令行（方便日志追踪）

# 加载配置
. ./cmd.sh                      # 定义任务运行方式（train_cmd, decode_cmd）
. ./path.sh                     # 设置 Kaldi 路径
. ./utils/parse_options.sh      # 解析命令行参数（可覆盖上面的默认值）

# ============================================================================
# 步骤 0：检查 CUDA 是否可用
# ============================================================================
# Chain 模型训练必须使用 GPU，否则会非常慢（几天到几周）
# ============================================================================
if ! cuda-compiled; then
  cat <<EOF && exit 1
错误：此脚本需要 GPU 支持，但你的 Kaldi 没有编译 CUDA 支持！

解决方法：
  1. 确保你的机器有 NVIDIA GPU
  2. 安装 CUDA Toolkit（版本 11.x 或 12.x）
  3. 重新编译 Kaldi：
     cd /home/jing/kaldi/src
     ./configure --use-cuda=yes
     make clean -j
     make -j 4

提示：可以运行 'nvidia-smi' 检查 GPU 是否可用
EOF
fi

# ============================================================================
# 变量初始化
# ============================================================================

dir=${dir}${affix:+_$affix}_sp  # 添加后缀 _sp（speed perturbed）
train_set=train_sp               # 使用速度扰动后的训练集
ali_dir=exp/tri5a_sp_ali        # GMM 对齐目录（提供训练标签）
treedir=exp/chain/tri6_7d_tree_sp # 决策树目录
lang=data/lang_chain            # Chain 专用的 lang 目录

# ============================================================================
# 步骤 1-6：i-vector 提取和特征准备
# ============================================================================
# 调用 local/nnet3/run_ivector_common.sh 完成：
#   1. 数据速度扰动（0.9x, 1.0x, 1.1x，数据增强）
#   2. 提取低分辨率 MFCC（用于 GMM 对齐）
#   3. GMM 对齐（tri5a_sp_ali，提供训练标签）
#   4. 提取高分辨率 MFCC（40 维，给神经网络用）
#   5. 训练 i-vector 提取器（建模说话人特征）
#   6. 提取 i-vectors（每句话一个 100 维向量）
#
# 为什么需要 i-vector：
#   i-vector 捕捉说话人特征（音色、口音等），作为额外输入给神经网络，
#   帮助模型适应不同说话人，提升泛化能力。
#
# 如果已经运行过，可以用 --stage 8 跳过此步骤
# ============================================================================
local/nnet3/run_ivector_common.sh --stage $stage || exit 1;

# ============================================================================
# 步骤 7：生成词图对齐（Lattice Alignment）
# ============================================================================
# 目的：为 LF-MMI 训练准备灵活的对齐标签
#
# 传统对齐 vs 词图对齐：
#   - 传统对齐：每帧只有一个"硬"标签（强制对齐）
#   - 词图对齐：每帧有多个候选标签（软对齐，更灵活）
#
# 为什么 Chain 需要词图：
#   LF-MMI 训练允许模型在多个合理的对齐方案中选择，这提高了
#   训练的灵活性和鲁棒性。词图提供了这些候选对齐方案。
#
# 输出：exp/tri5a_sp_lats/lat.*.gz（压缩的词图文件）
# ============================================================================
if [ $stage -le 7 ]; then
  echo "步骤 7: 生成 lattice 对齐（给 LF-MMI 训练更多自由度）"
  
  # 获取对齐任务数（与 GMM 对齐保持一致）
  nj=$(cat $ali_dir/num_jobs) || exit 1;
  
  # 生成词图对齐
  steps/align_fmllr_lats.sh --nj $nj --cmd "$train_cmd" data/$train_set \
    data/lang exp/tri5a exp/tri5a_sp_lats
  
  # 删除 fsts 文件节省空间（只需要 lattice）
  rm exp/tri5a_sp_lats/fsts.*.gz
fi

# ============================================================================
# 步骤 8：创建 Chain 专用的拓扑结构
# ============================================================================
# 目的：定义 HMM 的状态转移规则
#
# 传统 HMM vs Chain HMM：
#   - 传统：每个音素 3 个状态，只能顺序转移（s1→s2→s3）
#   - Chain：每个音素 2 个状态，允许跳跃（s1→s2 或 s1→s1→s2）
#
# 为什么这样设计：
#   1. 更灵活：允许不同长度的音素（有些音素发音快，有些慢）
#   2. 更简单：状态数减少，模型更紧凑
#   3. 更稳定：leaky HMM 允许小概率的"非法"转移，训练更稳健
#
# 输出：data/lang_chain/topo（拓扑文件）
# ============================================================================
if [ $stage -le 8 ]; then
  echo "步骤 8: 创建 Chain 模型的拓扑结构（每个音素 2 个状态）"
  
  # 删除旧的 lang_chain 目录
  rm -rf $lang
  # 复制 lang 目录作为基础
  cp -r data/lang $lang
  
  # 获取静音和非静音音素列表
  silphonelist=$(cat $lang/phones/silence.csl) || exit 1;
  nonsilphonelist=$(cat $lang/phones/nonsilence.csl) || exit 1;
  
  # 生成 Chain 专用的拓扑文件
  # 这个 Python 脚本会生成允许状态跳跃的 HMM 拓扑
  steps/nnet3/chain/gen_topo.py $nonsilphonelist $silphonelist >$lang/topo
fi

# ============================================================================
# 步骤 9：构建决策树（聚类音素状态）
# ============================================================================
# 目的：将相似的三音素绑定到同一个 HMM，减少参数数量
#
# 参数说明：
#   --frame-subsampling-factor 3: 帧率下采样因子
#      神经网络每 3 帧输出一次（降低计算量，也符合语音特性）
#
#   --context-width=2: 上下文宽度
#      考虑左边 1 个音素 + 当前音素 + 右边 1 个音素
#
#   --central-position=1: 中心位置
#      当前音素在上下文窗口的位置（0-indexed，所以 1 表示中间）
#
#   5000: 决策树叶子节点数
#      即聚类后的状态数（三音素 --> 5000 个簇）
#
# 输出：
#   exp/chain/tri6_7d_tree_sp/tree: 决策树
#   exp/chain/tri6_7d_tree_sp/0.trans_mdl: 转移模型
# ============================================================================
if [ $stage -le 9 ]; then
  echo "步骤 9: 构建决策树（将相似的三音素绑定）"
  
  steps/nnet3/chain/build_tree.sh --frame-subsampling-factor 3 \
      --context-opts "--context-width=2 --central-position=1" \
      --cmd "$train_cmd" 5000 data/$train_set $lang $ali_dir $treedir
fi

# ============================================================================
# 步骤 10：定义神经网络结构
# ============================================================================
# 目的：使用 xconfig 语法定义 TDNN 网络结构
#
# 网络架构详解：
#
# 输入层（2 个）：
#   1. input (43 维): MFCC 特征（40 维）+ Pitch（3 维）
#   2. ivector (100 维): i-vector 说话人特征
#
# 特征处理层：
#   - fixed-affine-layer (LDA): 线性判别分析
#     输入：当前帧 + 前后各 1 帧 + i-vector
#     作用：降维 + 特征解相关
#
# 隐藏层（6 层 TDNN）：
#   每层结构：ReLU 激活 + Batch Normalization
#   维度：625（经验值，平衡性能和速度）
#   时间上下文：
#     - tdnn1: 当前帧
#     - tdnn2-3: 当前帧 ± 1 帧（捕捉短期依赖）
#     - tdnn4-6: 当前帧 ± 3 帧（捕捉长期依赖）
#
# 输出层（2 个分支）：
#   1. 主分支（chain）：
#      - LF-MMI 损失（序列级优化）
#      - 输出维度 = num_targets（决策树叶子节点数）
#
#   2. 辅助分支（xent）：
#      - 交叉熵损失（帧级正则化，权重 0.1）
#      - 防止过拟合，稳定训练
#
# 为什么用 TDNN 而非 LSTM：
#   - TDNN 更快（无循环结构，易并行）
#   - TDNN 更稳定（无梯度消失/爆炸问题）
#   - TDNN 性能相当（对于 ASR 任务）
# ============================================================================
if [ $stage -le 10 ]; then
  echo "步骤 10: 定义神经网络结构（6层 TDNN + 双输出分支）"
  
  # 获取决策树叶子节点数（即神经网络的输出维度）
  num_targets=$(tree-info $treedir/tree |grep num-pdfs|awk '{print $2}')
  
  # 计算辅助分支的学习率因子
  # 使其学习率与正则化系数无关，保持训练平衡
  learning_rate_factor=$(echo "print (0.5/$xent_regularize)" | python)
  
  mkdir -p $dir/configs
  
  # 生成网络配置文件（xconfig 格式）
  cat <<EOF > $dir/configs/network.xconfig
  # 输入层 1: i-vector（说话人特征）
  input dim=100 name=ivector
  
  # 输入层 2: MFCC+Pitch 特征
  input dim=43 name=input
  
  # 注意：必须有名为 'input' 的层紧邻 fixed-affine-layer
  # 这样才能使用简化的 xconfig 语法
  
  # LDA 层：拼接当前帧 ± 1 帧 + i-vector，然后做线性变换
  # Append(-1,0,1): 拼接 t-1, t, t+1 三帧
  # ReplaceIndex(ivector, t, 0): 所有帧共用同一个 i-vector
  fixed-affine-layer name=lda input=Append(-1,0,1,ReplaceIndex(ivector, t, 0)) affine-transform-file=$dir/configs/lda.mat
  
  # 第一个 TDNN 层（上下文已在 LDA 层处理，这里不再拼接）
  relu-batchnorm-layer name=tdnn1 dim=625
  
  # 第二、三层 TDNN：拼接 ± 1 帧
  relu-batchnorm-layer name=tdnn2 input=Append(-1,0,1) dim=625
  relu-batchnorm-layer name=tdnn3 input=Append(-1,0,1) dim=625
  
  # 第四、五、六层 TDNN：拼接 ± 3 帧（捕捉更长时间依赖）
  relu-batchnorm-layer name=tdnn4 input=Append(-3,0,3) dim=625
  relu-batchnorm-layer name=tdnn5 input=Append(-3,0,3) dim=625
  relu-batchnorm-layer name=tdnn6 input=Append(-3,0,3) dim=625
  
  # ========== 主输出分支：Chain（LF-MMI 损失）==========
  # 预输出层：归一化目标 RMS 为 0.5（控制激活值规模）
  relu-batchnorm-layer name=prefinal-chain input=tdnn6 dim=625 target-rms=0.5
  
  # 输出层：不包含 log-softmax（Chain 训练不需要）
  output-layer name=output include-log-softmax=false dim=$num_targets max-change=1.5
  
  # ========== 辅助输出分支：交叉熵正则化 ==========
  # 这个分支的作用：
  #   1. 提供帧级监督信号（防止隐藏层学到奇怪的表示）
  #   2. 加速训练早期的收敛
  #   3. 提高模型泛化能力
  #
  # 学习率因子设置：
  #   使得辅助分支的学习速度与正则化系数独立，保持平衡
  relu-batchnorm-layer name=prefinal-xent input=tdnn6 dim=625 target-rms=0.5
  output-layer name=output-xent dim=$num_targets learning-rate-factor=$learning_rate_factor max-change=1.5

EOF
  
  # 将 xconfig 转换为实际的 nnet3 配置文件
  steps/nnet3/xconfig_to_configs.py --xconfig-file $dir/configs/network.xconfig --config-dir $dir/configs/
fi

# ============================================================================
# 步骤 11：训练 Chain 模型（核心步骤，使用 GPU）
# ============================================================================
# 这是整个脚本的核心，会启动 GPU 训练
#
# 训练流程：
#   1. 准备训练样本（egs）：
#      - 从音频中提取固定长度的片段
#      - 附加对应的 i-vector 和对齐标签
#      - 存储为高效的二进制格式
#
#   2. 训练循环：
#      - 每个 epoch 遍历所有训练样本
#      - 每个 minibatch 更新一次模型参数
#      - 学习率逐渐衰减（initial_lrate → final_lrate）
#      - 并行度逐渐增加（num_jobs_initial → num_jobs_final）
#
#   3. 验证和检查点：
#      - 定期在验证集上评估（监控过拟合）
#      - 保存模型检查点（用于断点续跑）
#
# 关键参数解释：
#
# 特征相关：
#   --feat.online-ivector-dir: i-vector 目录
#   --feat.cmvn-opts: CMVN 参数（Chain 通常不用 CMVN）
#
# Chain 损失相关：
#   --chain.xent-regularize: 辅助损失权重（0.1）
#   --chain.leaky-hmm-coefficient: leaky HMM 系数
#      允许小概率的"非法"状态转移，训练更稳定
#   --chain.l2-regularize: L2 正则化（防止过拟合）
#   --chain.apply-deriv-weights: 是否使用样本权重（这里关闭）
#   --chain.lm-opts: 音素语言模型参数
#      用于生成分母词图（MMI 训练需要）
#
# 训练样本相关：
#   --egs.chunk-width: 样本长度（150/110/90 帧，多尺度）
#   --trainer.num-chunk-per-minibatch: minibatch 大小（128）
#   --trainer.frames-per-iter: 每次迭代的总帧数（150 万）
#
# 优化器相关：
#   --trainer.num-epochs: epoch 数（4）
#   --trainer.optimization.{initial,final}-effective-lrate: 学习率
#   --trainer.max-param-change: 参数更新上限（防止梯度爆炸）
#
# 预期运行时间：
#   - 单卡 RTX 3090：约 4-6 小时
#   - 多卡并行：可更快
# ============================================================================
if [ $stage -le 11 ]; then
  echo "步骤 11: 开始 Chain 模型训练（GPU 密集型，需要数小时）"
  
  # JHU 集群特定配置（一般用户可忽略）
  if [[ $(hostname -f) == *.clsp.jhu.edu ]] && [ ! -d $dir/egs/storage ]; then
    utils/create_split_dir.pl \
     /export/b0{5,6,7,8}/$USER/kaldi-data/egs/aishell-$(date +'%m_%d_%H_%M')/s5c/$dir/egs/storage $dir/egs/storage
  fi
  
  # 启动训练
  steps/nnet3/chain/train.py --stage $train_stage \
    --cmd "$decode_cmd" \
    --feat.online-ivector-dir exp/nnet3/ivectors_${train_set} \
    --feat.cmvn-opts "--norm-means=false --norm-vars=false" \
    --chain.xent-regularize $xent_regularize \
    --chain.leaky-hmm-coefficient 0.1 \
    --chain.l2-regularize 0.00005 \
    --chain.apply-deriv-weights false \
    --chain.lm-opts="--num-extra-lm-states=2000" \
    --egs.dir "$common_egs_dir" \
    --egs.stage $get_egs_stage \
    --egs.opts "--frames-overlap-per-eg 0" \
    --egs.chunk-width $frames_per_eg \
    --trainer.num-chunk-per-minibatch $minibatch_size \
    --trainer.frames-per-iter 1500000 \
    --trainer.num-epochs $num_epochs \
    --trainer.optimization.num-jobs-initial $num_jobs_initial \
    --trainer.optimization.num-jobs-final $num_jobs_final \
    --trainer.optimization.initial-effective-lrate $initial_effective_lrate \
    --trainer.optimization.final-effective-lrate $final_effective_lrate \
    --trainer.max-param-change $max_param_change \
    --cleanup.remove-egs $remove_egs \
    --feat-dir data/${train_set}_hires \
    --tree-dir $treedir \
    --lat-dir exp/tri5a_sp_lats \
    --dir $dir  || exit 1;
fi

# ============================================================================
# 步骤 12：构建解码图（HCLG.fst）
# ============================================================================
# 目的：将声学模型、词典、语言模型组合成一个搜索图
#
# HCLG 结构：
#   H: HMM 结构（音素状态转移）
#   C: 上下文依赖（三音素）
#   L: 词典（音素→词）
#   G: 语法（词→词的概率，即语言模型）
#
# --self-loop-scale 1.0: 自环权重
#   Chain 模型使用 1.0（不同于传统 GMM 的 0.1）
#   原因：Chain 的帧率已经下采样过，不需要额外惩罚停留
#
# 输出：exp/chain/tdnn_1a_sp/graph/HCLG.fst
# ============================================================================
if [ $stage -le 12 ]; then
  echo "步骤 12: 构建解码图（组合声学模型、词典、语言模型）"
  
  utils/mkgraph.sh --self-loop-scale 1.0 data/lang_test $dir $dir/graph
fi

# ============================================================================
# 步骤 13：解码并评估（测试识别效果）
# ============================================================================
# 目的：在开发集和测试集上运行识别，计算 CER
#
# 解码参数：
#   --acwt 1.0: 声学权重（acoustic weight）
#      Chain 模型使用 1.0（传统 GMM 用 0.1）
#
#   --post-decode-acwt 10.0: 解码后重打分权重
#      解码完成后，重新平衡声学分数和语言模型分数
#
#   --nj 10: 并行 10 个任务
#
#   --online-ivector-dir: 测试集的 i-vector 目录
#
# 输出：
#   exp/chain/tdnn_1a_sp/decode_dev/
#   exp/chain/tdnn_1a_sp/decode_test/
#     - lat.*.gz: 词图
#     - scoring/: 打分结果
#     - cer_*: 字错误率统计
#
# 预期结果：
#   开发集 CER: ~7.5%
#   测试集 CER: ~7.4%
# ============================================================================
graph_dir=$dir/graph
if [ $stage -le 13 ]; then
  echo "步骤 13: 解码并计算 CER（测试模型性能）"
  
  for test_set in dev test; do
    steps/nnet3/decode.sh --acwt 1.0 --post-decode-acwt 10.0 \
      --nj 10 --cmd "$decode_cmd" \
      --online-ivector-dir exp/nnet3/ivectors_$test_set \
      $graph_dir data/${test_set}_hires $dir/decode_${test_set} || exit 1;
  done
fi

exit;

# ============================================================================
# 脚本总结
# ============================================================================
#
# 执行流程：
#   1. 数据准备（i-vector、高分辨率特征） - 步骤 1-6
#   2. 词图对齐                            - 步骤 7
#   3. 拓扑和决策树                        - 步骤 8-9
#   4. 定义网络结构                        - 步骤 10
#   5. 训练模型（GPU，最耗时）             - 步骤 11
#   6. 解码评估                            - 步骤 12-13
#
# 关键创新：
#   1. LF-MMI 损失：序列级优化，直达最终目标
#   2. Lattice-free：无需生成词图，训练快 10+ 倍
#   3. Leaky HMM：允许状态跳跃，更灵活
#   4. 双输出分支：主损失 + 正则化损失，性能与稳定性兼顾
#
# 性能表现：
#   - 相比 GMM（tri5a，12% CER）：提升 38%
#   - 相比 nnet3 TDNN（8.6% CER）：提升 14%
#   - 最终 CER: ~7.4%（接近商用级别）
#
# 计算资源：
#   - GPU 训练：RTX 3090 约 4-6 小时
#   - 硬盘占用：约 20-30 GB（含训练样本和模型）
#   - 显存占用：约 6-8 GB
#
# ============================================================================
