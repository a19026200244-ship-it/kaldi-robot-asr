#!/bin/bash
# ============================================================================
# 方案C：扩展词典 + 音素 (完整版)
# 功能：向词典添加全新词汇（如"机器狗"），并确保与声学模型完全兼容
# ============================================================================
# 核心原理：
# 1. 在 lexicon.txt 中添加新词及其发音
# 2. 使用 --phone-symbol-table 强制保持音素编号与原始模型一致
# 3. 重新编译 HCLG.fst
# ============================================================================

set -e

# 加载环境
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

. ./cmd.sh
. ./path.sh

# 添加 kaldi_lm 工具到 PATH
export PATH=$KALDI_ROOT/tools/kaldi_lm:$PATH

echo "=============================================="
echo "  方案C：扩展词典 + 音素 (完整版)"
echo "=============================================="

# ============================================================================
# 配置参数
# ============================================================================
ROBOT_COMMANDS="$SCRIPT_DIR/robot_commands.txt"

# 原始数据目录
ORIG_DICT_DIR="data/local/dict"
ORIG_LM_DIR="data/local/lm"
ORIG_LANG_DIR="data/lang_test"

# 新的数据目录
NEW_DICT_DIR="data/local/dict_extended"
NEW_LM_DIR="data/local/lm_extended"
NEW_LANG_DIR="data/lang_extended"

# 模型目录
MODEL_DIR="exp/chain/tdnn_1a_noisy"
NEW_GRAPH_DIR="$MODEL_DIR/graph_extended"

# ============================================================================
# 第1步：准备扩展词典
# ============================================================================
echo ""
echo "[步骤 1/5] 准备扩展词典..."

rm -rf "$NEW_DICT_DIR"
cp -r "$ORIG_DICT_DIR" "$NEW_DICT_DIR"

# 移除旧的编译文件
rm -f "$NEW_DICT_DIR/lexiconp.txt"

# 添加新词到 lexicon.txt
cat >> "$NEW_DICT_DIR/lexicon.txt" << 'EOF'
机器狗 j i1 q i4 g ou3
巡检 x vn2 j ian3
巡检任务 x vn2 j ian3 r en4 uu u4
巡检点 x vn2 j ian3 d ian3
充电桩 ch ong1 d ian4 zh uang1
变电站 b ian4 d ian4 zh an4
传感器 ch uan2 g an3 q i4
控制中心 k ong4 zh ix4 zh ong1 x in1
障碍物 zh ang4 aa ai4 uu u4
向左转 x iang4 z uo3 zh uan3
向右转 x iang4 ii iu4 zh uan3
九十度 j iu3 sh ix2 d u4 
电缆沟 d ian4 l an3 g ou1
变压器 b ian4 ii ia1 q i4
摄像头 sh e4 x iang4 t ou2
防滑模式 f ang2 h ua2 m o2 sh ix4
避障 b i4 zh ang4
信号弱 x in4 h ao4 r uo4
自主导航 z iy4 zh u3 d ao3 h ang2
红外热成像 h ong2 uu uai4 r e4 ch eng2 x iang4
主变压器 zh u3 b ian4 ii ia1 q i4
避雷器 b i4 l ei2 q i4
动作计数器 d ong4 z uo4 j i4 sh u4 q i4
四驱 s iy4 q v1
防滑步态 f ang2 h ua2 b u4 t ai4
防火门 f ang2 h uo3 m en2
补电 b u3 d ian4
六氟化硫 l iu4 f u2 h ua4 l iu2
撤离 ch e4 l i2
躯干 q v1 g an4
避让 b i4 r ang4
侧翻 c e4 f an1
跌倒自复位 d ie1 d ao3 z iy4 f u4 uu ui4
夜间巡视 ii ie4 j ian1 x vn2 sh ix4
爆闪 b ao4 sh an3
警示灯 j ing3 sh ix4 d eng1
隔离开关 g e2 l i2 k ai1 g uan1
触头 ch u4 t ou2
紧急停止 j in3 j i2 t ing2 zh ix3
频谱分析 p in2 p u3 f en1 x i1
局部放电 j v2 b u4 f ang4 d ian4
视觉定位 sh ix4 j ve2 d ing4 uu ui4
驱离 q v1 l i2
抓拍 zh ua1 p ai1
继保室 j i4 b ao3 sh ix4
排风扇 p ai2 f eng1 sh an4
特巡 t e4 x vn2
归位 g ui1 uu ui4
EOF

# 排序并去重
sort -u "$NEW_DICT_DIR/lexicon.txt" > "$NEW_DICT_DIR/lexicon_tmp.txt"
mv "$NEW_DICT_DIR/lexicon_tmp.txt" "$NEW_DICT_DIR/lexicon.txt"

echo "  - 已更新词典: $NEW_DICT_DIR/lexicon.txt"

# ============================================================================
# 第2步：重新生成语言目录 (关键步骤！)
# ============================================================================
echo ""
echo "[步骤 2/5] 重新生成语言目录..."

rm -rf "$NEW_LANG_DIR"

# 关键：使用 --phone-symbol-table 确保音素 ID 与原始模型一致
# 关键：使用 --position-dependent-phones false 匹配 AISHELL 原始配置
utils/prepare_lang.sh --phone-symbol-table "$ORIG_LANG_DIR/phones.txt" \
    --position-dependent-phones false \
    "$NEW_DICT_DIR" "<SPOKEN_NOISE>" "$NEW_DICT_DIR/tmp" "$NEW_LANG_DIR"

echo "  - 已创建语言目录: $NEW_LANG_DIR"

# ============================================================================
# 第3步：训练新的语言模型
# ============================================================================
echo ""
echo "[步骤 3/5] 训练新的语言模型..."

rm -rf "$NEW_LM_DIR"
mkdir -p "$NEW_LM_DIR"

# 准备语料 (使用完整词汇，不再拆分)
cat > "$NEW_LM_DIR/robot_text.txt" << 'EOF'
你好 机器狗 启动 电源 自检 各项 传感器 状态
开始 执行 变电站 日常 巡 检 任务 前往 一号 巡检点
当前 位置 信号弱 切换 至 自主导航 模式 注意 避障
任务 暂停 原地 待命 等待 控制中心 下一步 指令
巡检任务 已 完成 生成 日志 立即 返回 充电桩 充电
前方 有 障碍物 向左转 九十度 保持 低速 前进
前方 有 障碍物 向右转 九十度 保持 低速 前进
降低 身体 重心 穿过 前面 的 电缆沟 注意 保持 平衡
前方 地面 湿滑 开启 防滑模式 缓慢 爬坡 至 变压器 平台
停止 前进 向后退 三米 调整 摄像头 拍摄 角度
原地 向右旋转 扫描 周围 环境 确认 无 人员 闯入
开启 红外热成像 模式 扫描 二号 主变压器 套管 检测 是否 有 过热点
识别 避雷器 动作计数器 读数 确认 数值 清晰 自动 上传 巡检 记录
检测 到 前方 路面 有 积水 降低 行走 速度 开启 四驱 防滑步态 模式
前方 遇到 关闭 的 防火门 无法 通行 请求 人工 协助 或 重新 规划 路径
电池 电量 低于 百分之 二十 终止 当前 任务 自动 寻找 最近 充电桩 补电
信号 丢失 切换 至 内部 局域网 通信 暂时 缓存 当前 高清 视频 数据
气体 传感器 报警 检测 到 六氟化硫 浓度 异常 迅速 撤离 至 安全 区域
降低 躯干 高度 穿过 低矮 管道 区域 注意 避让 顶部 障碍物
机身 发生 侧翻 倾斜 启动 跌倒自复位 程序 调整 重心 尝试 重新 站立
进入 夜间巡视 模式 开启 双侧 爆闪 警示灯 扫描 围墙 周边 是否 有 入侵
靠近 一号 隔离开关 调整 云台 角度 放大 拍摄 触头 接触 情况
收到 紧急停止 指令 立即 锁定 四肢 关节 原地 待命 等待 人工 复位
采集 变压器 运行 噪音 进行 频谱分析 判断 是否 存在 内部 局部放电
视觉定位 丢失 停止 移动 重新 扫描 周围 环境 特征 校准 当前 地图 坐标
发现 不明 人员 闯入 警戒 区域 播放 语音 驱离 警报 并 连续 抓拍 人脸 照片
前方 是 高压 危险 区域 触发 电子 围栏 警告 禁止 进入 立即 向后 掉头
检查 继保室 排风扇 运行 状态 确认 无 异响 同步 记录 环境 温度 和 湿度
退出 自动 巡航 模式 接受 远程 控制中心 接管 准备 执行 手动 精细 操作
本次 特巡 任务 结束 未 发现 明显 设备 缺陷 正在 生成 分析 报告 并 归位
任务 指令 已 全部 执行 完成
EOF

# 合并原始语料
if [ -f "$ORIG_LM_DIR/text.no_oov" ]; then
    cp "$ORIG_LM_DIR/text.no_oov" "$NEW_LM_DIR/text_combined.txt"
else
    touch "$NEW_LM_DIR/text_combined.txt"
fi

# 增加机器人命令权重
for i in $(seq 1 1000); do
    cat "$NEW_LM_DIR/robot_text.txt" >> "$NEW_LM_DIR/text_combined.txt"
done

# 训练 LM
cat "$NEW_LM_DIR/text_combined.txt" | awk '{for(n=1;n<=NF;n++) print $n; }' | \
    sort | uniq -c | sort -nr > "$NEW_LM_DIR/word.counts"

cat "$NEW_LM_DIR/word.counts" | awk '{print $2}' | \
    get_word_map.pl "<s>" "</s>" "<SPOKEN_NOISE>" > "$NEW_LM_DIR/word_map"

cat "$NEW_LM_DIR/text_combined.txt" | awk -v wmap="$NEW_LM_DIR/word_map" \
    'BEGIN{while((getline<wmap)>0)map[$1]=$2;}
    { for(n=1;n<=NF;n++) { 
        if($n in map) { printf map[$n]; } 
        else { printf "<SPOKEN_NOISE>"; }
        if(n<NF){ printf " "; } else { print ""; }
    }}' | gzip -c > "$NEW_LM_DIR/train.gz"

train_lm.sh --arpa --lmtype 3gram-mincount "$NEW_LM_DIR"

# 生成 G.fst
gunzip -c "$NEW_LM_DIR/3gram-mincount/lm_unpruned.gz" | \
    arpa2fst --disambig-symbol=#0 --read-symbol-table="$NEW_LANG_DIR/words.txt" \
    - "$NEW_LANG_DIR/G.fst"

echo "  - 语言模型训练完成"

# ============================================================================
# 第4步：编译解码图
# ============================================================================
echo ""
echo "[步骤 4/5] 编译解码图..."

rm -rf "$NEW_GRAPH_DIR"
utils/mkgraph.sh --self-loop-scale 1.0 "$NEW_LANG_DIR" "$MODEL_DIR" "$NEW_GRAPH_DIR"

echo "  - 已创建新的解码图: $NEW_GRAPH_DIR"

# ============================================================================
# 第5步：更新配置并测试
# ============================================================================
echo ""
echo "=============================================="
echo "  方案C 执行完成!"
echo "=============================================="
echo ""
echo "要启用此模型，请修改 config.sh:"
echo "  export GRAPH_DIR=\"\${MODEL_DIR}/graph_extended\""
echo "  export LANG_DIR=\"\${PROJECT_ROOT}/data/lang_extended\""
echo ""
