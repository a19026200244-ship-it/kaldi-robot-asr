#!/bin/bash

# ============================================================================
# 噪声增强训练脚本 - 完全独立版本
# 针对电网房机器噪声环境进行优化
# 包含完整的 GMM 和 TDNN 训练流程，不依赖任何预训练模型
# ============================================================================

set -e

# ============================================================================
# 配置参数
# ============================================================================
stage=0
train_stage=-10
get_egs_stage=-10
noise_src_dir=/home/jing/kaldi/noise_data  # 噪声文件目录
affix=_noisy                               # 实验目录后缀

# 数据量控制
subset_ratio=1

# GMM 训练参数
gmm_train_nj=6   # GMM 训练的并行 job 数

# TDNN 训练参数 (针对小数据集优化)
num_epochs=4
initial_effective_lrate=0.0005
final_effective_lrate=0.00005
num_jobs_initial=1
num_jobs_final=2
minibatch_size=128
frames_per_eg=150,110,90
remove_egs=true
common_egs_dir=
xent_regularize=0.1

# 进度条函数
show_progress() {
  local current=$1
  local total=$2
  local task=$3
  local percent=$((current * 100 / total))
  local bar_len=50
  local filled_len=$((percent * bar_len / 100))
  local empty_len=$((bar_len - filled_len))
  
  local bar=$(printf "%${filled_len}s" | tr ' ' '#')
  local empty=$(printf "%${empty_len}s" | tr ' ' '-')
  
  echo -e "\n\033[1;32m[进度: ${percent}%] [${bar}${empty}] ${task}\033[0m\n"
}

# 总共 14 个阶段
TOTAL_STAGES=14

. ./cmd.sh
. ./path.sh
. ./utils/parse_options.sh

# 检查 CUDA
if ! cuda-compiled; then
  echo "错误: Kaldi 未编译 CUDA 支持。"
  exit 1
fi

# 目录设置
mfccdir=mfcc 
train_set=train_aug
lang=data/lang_chain
gmm_dir=exp/tri5a${affix}
treedir=exp/chain/tri6_7d_tree${affix}
dir=exp/chain/tdnn_1a${affix}
lat_dir=exp/tri5a${affix}_lats_${train_set}
ali_dir=exp/tri5a${affix}_ali_${train_set}

echo "=============================================="
echo "噪声增强语音识别训练脚本"
echo "=============================================="
echo "噪声目录: $noise_src_dir"
echo "数据比例: ${subset_ratio} ($(echo "$subset_ratio * 100" | bc)%)"
echo "输出模型: $dir"
echo "=============================================="

# ============================================================================
# Stage 0: 准备噪声数据
# ============================================================================
if [ $stage -le 0 ]; then
  show_progress 1 $TOTAL_STAGES "第0阶段: 准备噪声数据..."
  chmod +x local/prepare_noise_data.sh
  local/prepare_noise_data.sh $noise_src_dir data/noise
fi

# ============================================================================
# Stage 1: 数据子采样与噪声增强
# ============================================================================
#这一步的核心目的是构建训练数据集。它通过“取子集”、“加噪声”和“合并”三个步骤，生成一个既包含原始干净语音，又包含加噪语音的混合数据集。
if [ $stage -le 1 ]; then
  show_progress 2 $TOTAL_STAGES "第1阶段: 数据子采样与噪声增强..."
  
  if [ ! -d "data/train" ]; then
    echo "错误: data/train 不存在。请先运行 run.sh 的数据准备阶段。"
    exit 1
  fi

  # 子采样数据集
  if [ "$subset_ratio" != "1" ]; then
    echo "使用 ${subset_ratio} ($(echo "$subset_ratio * 100" | bc)%) 的数据进行训练..."
    total_utts=$(wc -l < data/train/wav.scp)
    subset_size=$(echo "$total_utts * $subset_ratio" | bc | cut -d. -f1)
    echo "原始数据: $total_utts 条, 子采样后: $subset_size 条"
    utils/subset_data_dir.sh data/train $subset_size data/train_subset
    train_src=data/train_subset
  else
    train_src=data/train
  fi

  # 数据增强 (添加噪声)
  echo "正在对数据添加噪声..."
  rm -rf data/train_noise_only
  python3 steps/data/augment_data_dir.py --utt-suffix "noise" --fg-interval 1 --fg-snrs "15:10:5:0" \
    --fg-noise-dir "data/noise" \
    $train_src data/train_noise_only

  utils/fix_data_dir.sh data/train_noise_only

  # 合并干净数据和噪声数据
  echo "正在合并干净数据和噪声数据..."
  utils/combine_data.sh data/${train_set} $train_src data/train_noise_only
  utils/fix_data_dir.sh data/${train_set}
  
  echo "数据增强完成。新训练集: data/${train_set} (共 $(wc -l < data/${train_set}/wav.scp) 条)"
fi 

# ============================================================================
# Stage 2: 提取 MFCC+Pitch 特征 (用于 GMM 训练)
# ============================================================================
if [ $stage -le 2 ]; then
  show_progress 3 $TOTAL_STAGES "第2阶段: 提取 MFCC+Pitch 特征..."
  
  for x in ${train_set}; do
    echo "正在为 $x 提取 MFCC+Pitch 特征..."
    steps/make_mfcc_pitch.sh --cmd "$train_cmd" --nj $gmm_train_nj \
      data/$x exp/make_mfcc/$x $mfccdir || exit 1;
    steps/compute_cmvn_stats.sh data/$x exp/make_mfcc/$x $mfccdir || exit 1;
    utils/fix_data_dir.sh data/$x || exit 1;
  done
fi

# ============================================================================
# Stage 3: 训练单音素模型 (Monophone)
# ============================================================================
if [ $stage -le 3 ]; then
  show_progress 4 $TOTAL_STAGES "第3阶段: 训练单音素模型..."
  
  steps/train_mono.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang exp/mono${affix} || exit 1;
  
  # 对齐
  steps/align_si.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang exp/mono${affix} exp/mono${affix}_ali || exit 1;
fi

# ============================================================================
# Stage 4: 训练 tri1 模型 (delta+delta-delta 特征)
# ============================================================================
if [ $stage -le 4 ]; then
  show_progress 5 $TOTAL_STAGES "第4阶段: 训练 tri1 三音素模型..."
  
  steps/train_deltas.sh --cmd "$train_cmd" \
    2500 20000 data/${train_set} data/lang exp/mono${affix}_ali exp/tri1${affix} || exit 1;
  
  # 对齐
  steps/align_si.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang exp/tri1${affix} exp/tri1${affix}_ali || exit 1;
fi

# ============================================================================
# Stage 5: 训练 tri2 模型
# ============================================================================
if [ $stage -le 5 ]; then
  show_progress 6 $TOTAL_STAGES "第5阶段: 训练 tri2 三音素模型..."
  
  steps/train_deltas.sh --cmd "$train_cmd" \
    2500 20000 data/${train_set} data/lang exp/tri1${affix}_ali exp/tri2${affix} || exit 1;
  
  # 对齐
  steps/align_si.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang exp/tri2${affix} exp/tri2${affix}_ali || exit 1;
fi

# ============================================================================
# Stage 6: 训练 tri3a 模型 (LDA+MLLT 特征)
# ============================================================================
if [ $stage -le 6 ]; then
  show_progress 7 $TOTAL_STAGES "第6阶段: 训练 tri3a 模型 (LDA+MLLT)..."
  
  steps/train_lda_mllt.sh --cmd "$train_cmd" \
    2500 20000 data/${train_set} data/lang exp/tri2${affix}_ali exp/tri3a${affix} || exit 1;
  
  # 对齐 (使用 fMLLR)
  steps/align_fmllr.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang exp/tri3a${affix} exp/tri3a${affix}_ali || exit 1;
fi

# ============================================================================
# Stage 7: 训练 tri4a 模型 (LDA+MLLT+SAT 说话人自适应)
# ============================================================================
if [ $stage -le 7 ]; then
  show_progress 8 $TOTAL_STAGES "第7阶段: 训练 tri4a 模型 (说话人自适应)..."
  
  steps/train_sat.sh --cmd "$train_cmd" \
    2500 20000 data/${train_set} data/lang exp/tri3a${affix}_ali exp/tri4a${affix} || exit 1;
  
  # 对齐
  steps/align_fmllr.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang exp/tri4a${affix} exp/tri4a${affix}_ali || exit 1;
fi

# ============================================================================
# Stage 8: 训练 tri5a 模型 (更大的 SAT 模型)
# ============================================================================
if [ $stage -le 8 ]; then
  show_progress 9 $TOTAL_STAGES "第8阶段: 训练 tri5a 模型 (最终 GMM)..."
  
  steps/train_sat.sh --cmd "$train_cmd" \
    3500 100000 data/${train_set} data/lang exp/tri4a${affix}_ali $gmm_dir || exit 1;
  
  # 解码验证
  echo "正在构建 GMM 解码图并解码..."
  utils/mkgraph.sh data/lang_test $gmm_dir $gmm_dir/graph || exit 1;
  
  # 对齐 (用于后续 TDNN)
  steps/align_fmllr.sh --cmd "$train_cmd" --nj $gmm_train_nj \
    data/${train_set} data/lang $gmm_dir $ali_dir || exit 1;
    
  echo "GMM 训练完成! 模型保存在: $gmm_dir"
fi

# ============================================================================
# Stage 9: 提取高分辨率特征 (用于 TDNN)
# ============================================================================
if [ $stage -le 9 ]; then
  show_progress 10 $TOTAL_STAGES "第9阶段: 提取高分辨率特征..."
  
  echo "正在提取高分辨率 MFCC+Pitch 特征 (43维)..."
  utils/copy_data_dir.sh data/${train_set} data/${train_set}_hires
  steps/make_mfcc_pitch.sh --nj 10 --mfcc-config conf/mfcc_hires.conf --pitch-config conf/pitch.conf \
    --cmd "$train_cmd" data/${train_set}_hires
  steps/compute_cmvn_stats.sh data/${train_set}_hires
  utils/fix_data_dir.sh data/${train_set}_hires
fi

# ============================================================================
# Stage 10: 生成词图 (Lattice)
# ============================================================================
if [ $stage -le 10 ]; then
  show_progress 11 $TOTAL_STAGES "第10阶段: 生成词图 (Lattice)..."
  
  nj=$(cat $ali_dir/num_jobs) || exit 1;
  steps/align_fmllr_lats.sh --nj $nj --cmd "$train_cmd" \
    data/${train_set} data/lang $gmm_dir $lat_dir
  rm -f $lat_dir/fsts.*.gz 2>/dev/null || true
fi

# ============================================================================
# Stage 11: 构建 Chain 拓扑和决策树
# ============================================================================
if [ $stage -le 11 ]; then
  show_progress 12 $TOTAL_STAGES "第11阶段: 构建 Chain 拓扑和决策树..."
  
  rm -rf $lang
  cp -r data/lang $lang
  silphonelist=$(cat $lang/phones/silence.csl) || exit 1;
  nonsilphonelist=$(cat $lang/phones/nonsilence.csl) || exit 1;
  steps/nnet3/chain/gen_topo.py $nonsilphonelist $silphonelist >$lang/topo
  
  steps/nnet3/chain/build_tree.sh --frame-subsampling-factor 3 \
      --context-opts "--context-width=2 --central-position=1" \
      --cmd "$train_cmd" 5000 data/${train_set} $lang $ali_dir $treedir
fi

# ============================================================================
# Stage 12: 训练 TDNN 模型
# ============================================================================
if [ $stage -le 12 ]; then
  show_progress 13 $TOTAL_STAGES "第12阶段: 训练 TDNN 模型..."
  
  mkdir -p $dir
  echo "$0: 正在使用 xconfig 解析器创建神经网络配置";

  num_targets=$(tree-info $treedir/tree |grep num-pdfs|awk '{print $2}')
  learning_rate_factor=$(echo "print (0.5/$xent_regularize)" | python)

  mkdir -p $dir/configs
  cat <<EOF > $dir/configs/network.xconfig
  input dim=43 name=input

  fixed-affine-layer name=lda input=Append(-1,0,1) affine-transform-file=$dir/configs/lda.mat

  relu-batchnorm-layer name=tdnn1 dim=625
  relu-batchnorm-layer name=tdnn2 input=Append(-1,0,1) dim=625
  relu-batchnorm-layer name=tdnn3 input=Append(-1,0,1) dim=625
  relu-batchnorm-layer name=tdnn4 input=Append(-3,0,3) dim=625
  relu-batchnorm-layer name=tdnn5 input=Append(-3,0,3) dim=625
  relu-batchnorm-layer name=tdnn6 input=Append(-3,0,3) dim=625

  relu-batchnorm-layer name=prefinal-chain input=tdnn6 dim=625 target-rms=0.5
  output-layer name=output include-log-softmax=false dim=$num_targets max-change=1.5

  relu-batchnorm-layer name=prefinal-xent input=tdnn6 dim=625 target-rms=0.5
  output-layer name=output-xent dim=$num_targets learning-rate-factor=$learning_rate_factor max-change=1.5

EOF
  steps/nnet3/xconfig_to_configs.py --xconfig-file $dir/configs/network.xconfig --config-dir $dir/configs/
  
  steps/nnet3/chain/train.py --stage $train_stage \
    --cmd "$decode_cmd" \
    --feat.cmvn-opts "--norm-means=false --norm-vars=false" \
    --chain.xent-regularize $xent_regularize \
    --chain.leaky-hmm-coefficient 0.1 \
    --chain.l2-regularize 0.00005 \
    --chain.apply-deriv-weights false \
    --chain.lm-opts="--num-extra-lm-states=2000" \
    --egs.dir "$common_egs_dir" \
    --egs.stage $get_egs_stage \
    --egs.opts "--frames-overlap-per-eg 0 --num-utts-subset 300" \
    --egs.chunk-width $frames_per_eg \
    --egs.nj 2 \
    --trainer.num-chunk-per-minibatch $minibatch_size \
    --trainer.frames-per-iter 1500000 \
    --trainer.num-epochs $num_epochs \
    --trainer.optimization.num-jobs-initial $num_jobs_initial \
    --trainer.optimization.num-jobs-final $num_jobs_final \
    --trainer.optimization.initial-effective-lrate $initial_effective_lrate \
    --trainer.optimization.final-effective-lrate $final_effective_lrate \
    --trainer.max-param-change 2.0 \
    --cleanup.remove-egs $remove_egs \
    --feat-dir data/${train_set}_hires \
    --tree-dir $treedir \
    --lat-dir $lat_dir \
    --dir $dir  || exit 1;
fi

# ============================================================================
# Stage 13: 构建解码图并解码
# ============================================================================
if [ $stage -le 13 ]; then
  show_progress 14 $TOTAL_STAGES "第13阶段: 构建解码图并计算 WER..."
  
  # 构建解码图
  utils/mkgraph.sh --self-loop-scale 1.0 data/lang_test $dir $dir/graph
  
  # 创建噪声版测试集
  for test_set in dev test; do
    noisy_set=${test_set}_noisy
    if [ ! -d "data/$noisy_set" ]; then
      echo "正在为 $test_set 创建噪声版本..."
      
      # 确保 reco2dur 存在
      if [ ! -f "data/$test_set/reco2dur" ]; then
        echo "生成 data/$test_set/reco2dur..."
        utils/data/get_reco2dur.sh data/$test_set
      fi
      
      python3 steps/data/augment_data_dir.py --utt-suffix "noise" --fg-interval 1 --fg-snrs "10:5:0" \
        --fg-noise-dir "data/noise" \
        data/$test_set data/${noisy_set}
      utils/fix_data_dir.sh data/${noisy_set}
    fi
  done
  
  # 准备测试集特征
  for test_set in dev test dev_noisy test_noisy; do
    if [ ! -f "data/${test_set}_hires/feats.scp" ]; then
      echo "正在为 $test_set 准备高分辨率 MFCC+Pitch 特征..."
      utils/copy_data_dir.sh data/$test_set data/${test_set}_hires
      steps/make_mfcc_pitch.sh --nj 10 --mfcc-config conf/mfcc_hires.conf --pitch-config conf/pitch.conf \
        --cmd "$train_cmd" data/${test_set}_hires
      steps/compute_cmvn_stats.sh data/${test_set}_hires
      utils/fix_data_dir.sh data/${test_set}_hires
    fi
  done
  
  # 解码
  for test_set in dev test dev_noisy test_noisy; do
    echo "正在解码 $test_set..."
    steps/nnet3/decode.sh --acwt 1.0 --post-decode-acwt 10.0 \
      --nj 10 --cmd "$decode_cmd" \
      $dir/graph data/${test_set}_hires $dir/decode_${test_set} || exit 1;
  done
fi

# ============================================================================
# 完成 - 显示结果
# ============================================================================
echo ""
echo "=============================================="
echo "训练完成!"
echo "=============================================="
echo "GMM 模型: $gmm_dir"
echo "TDNN 模型: $dir"
echo "=============================================="
echo ""

# 显示 WER 结果
echo "=============================================="
echo "WER 结果 (字符错误率):"
echo "=============================================="
echo ""
echo "【干净测试集】(与标准 AISHELL 结果对比)"
for test_set in dev test; do
  if [ -d "$dir/decode_${test_set}" ]; then
    echo "  [$test_set 集]:"
    grep WER $dir/decode_${test_set}/cer_* 2>/dev/null | utils/best_wer.sh | sed 's/^/    /' || true
  fi
done
echo ""
echo "【噪声测试集】(电网房环境性能)"
for test_set in dev_noisy test_noisy; do
  if [ -d "$dir/decode_${test_set}" ]; then
    echo "  [$test_set 集]:"
    grep WER $dir/decode_${test_set}/cer_* 2>/dev/null | utils/best_wer.sh | sed 's/^/    /' || true
  fi
done
echo "=============================================="
echo ""
echo "要识别单个音频文件，请运行:"
echo "  ./recognize_noisy.sh <音频文件>"
echo ""
echo "要对音频进行降噪处理，请运行:"
echo "  python3 local/denoise_audio.py <输入音频> <输出音频>"