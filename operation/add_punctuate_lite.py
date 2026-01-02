#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量级中文标点恢复脚本 (规则引擎版本)
适用于嵌入式设备部署，无需 PyTorch 或任何 ML 依赖

原理：基于中文语法规则和常见句式模式添加标点符号

"""

import sys
import re

# ============================================================
# 规则定义
# ============================================================

# 疑问词列表 - 如果句子包含这些词，结尾用问号
QUESTION_WORDS = [
    '吗', '呢', '么', '什么', '怎么', '为什么', '为啥', '哪里', '哪儿', 
    '哪个', '哪些', '几', '多少', '谁', '何时', '何地', '是否', '是不是',
    '能不能', '会不会', '可不可以', '行不行', '好不好', '对不对',
    '有没有', '要不要', '想不想', '去不去', '来不来'
]

# 感叹词列表 - 如果句子以这些词结尾，用感叹号
EXCLAMATION_ENDINGS = ['啊', '呀', '哇', '哦', '噢', '嘛', '喔', '耶', '呐']

# 句子结束标志词 - 这些词后面通常是句子边界
SENTENCE_END_MARKERS = [
    '了', '的', '吧', '啦', '喽', '咯', '着呢', '完了', '好了', '行了',
    '结束', '完成', '完毕', '如此', '而已', '罢了'
]

# 需要在前面加逗号的连接词/转折词
COMMA_BEFORE_WORDS = [
    '但是', '但', '然而', '不过', '可是', '只是', '只不过',
    '所以', '因此', '故而', '于是', '因而',
    '如果', '假如', '要是', '倘若', '若是',
    '虽然', '尽管', '即使', '哪怕', '纵然',
    '而且', '并且', '而', '且', '同时',
    '或者', '还是', '要么', '或是',
    '另外', '此外', '除此之外', '不仅如此',
    '首先', '其次', '再次', '最后', '然后', '接着', '接下来'
]

# 需要在后面加逗号的词
COMMA_AFTER_WORDS = [
    '总之', '总的来说', '综上所述', '换句话说', '也就是说',
    '比如', '例如', '譬如', '像是',
    '事实上', '实际上', '其实', '说实话', '坦白说',
    '当然', '显然', '确实', '的确', '毫无疑问',
    '首先', '第一', '第二', '第三'
]

# ============================================================
# 核心函数
# ============================================================

def clean_text(text):
    """清洗 Kaldi 输出的噪声标签"""
    text = re.sub(r'<.*?>', '', text)  # 移除 <SPOKEN_NOISE> 等标签
    text = re.sub(r'\[.*?\]', '', text)  # 移除 [noise] 等标签
    text = re.sub(r'\s+', '', text)  # 移除所有空格（中文不需要空格）
    return text.strip()

def is_question(sentence):
    """判断句子是否是疑问句"""
    for word in QUESTION_WORDS:
        if word in sentence:
            return True
    return False

def is_exclamation(sentence):
    """判断句子是否是感叹句"""
    for word in EXCLAMATION_ENDINGS:
        if sentence.endswith(word):
            return True
    return False

def get_end_punctuation(sentence):
    """根据句子内容确定结尾标点"""
    if is_question(sentence):
        return '？'
    elif is_exclamation(sentence):
        return '！'
    else:
        return '。'

def split_into_sentences(text, max_len=25):
    """
    将长文本切分成句子
    使用多种策略：连接词、语义边界、长度限制
    """
    if not text or len(text) <= max_len:
        return [text] if text else []
    
    sentences = []
    current = ""
    
    i = 0
    while i < len(text):
        char = text[i]
        current += char
        
        # 检查是否遇到句子边界
        should_break = False
        break_type = 'comma'  # 'comma' 或 'period'
        
        # 检查连接词（在连接词前断开）
        for word in COMMA_BEFORE_WORDS:
            if text[i:].startswith(word) and len(current) > 3:
                # 在连接词前断开，但连接词留给下一句
                sentences.append(current[:-1])  # 不包含连接词的第一个字
                current = char
                should_break = True
                break
        
        if should_break:
            i += 1
            continue
        
        # 检查句子结束标志（在这些词后断开）
        for marker in SENTENCE_END_MARKERS:
            if current.endswith(marker) and len(current) >= 5:
                # 检查后面是否还有足够内容构成新句子
                remaining = len(text) - i - 1
                if remaining >= 5:
                    sentences.append(current)
                    current = ""
                    break_type = 'period'
                    should_break = True
                    break
        
        if should_break:
            i += 1
            continue
        
        # 长度限制：如果当前段落过长，在合适位置断开
        if len(current) >= max_len:
            # 寻找合适的断点（常见虚词后）
            break_chars = '的了是在有和与或给被把让叫'
            for j in range(len(current) - 1, max(0, len(current) - 8), -1):
                if current[j] in break_chars:
                    sentences.append(current[:j+1])
                    current = current[j+1:]
                    break
            else:
                # 找不到合适断点，强制断开
                sentences.append(current)
                current = ""
        
        i += 1
    
    # 添加剩余部分
    if current:
        sentences.append(current)
    
    return sentences

def add_punctuation(text):
    """
    为中文文本添加标点符号
    """
    if not text:
        return ""
    
    # 1. 清洗文本
    clean = clean_text(text)
    if not clean:
        return ""
    
    # 2. 切分成句子/子句
    sentences = split_into_sentences(clean)
    
    if not sentences:
        return clean + '。'
    
    # 3. 为每个句子/子句添加标点
    result_parts = []
    
    for i, sent in enumerate(sentences):
        if not sent:
            continue
            
        result_parts.append(sent)
        
        # 确定标点
        if i < len(sentences) - 1:
            # 不是最后一句
            # 检查这一句和下一句的关系
            next_sent = sentences[i + 1] if i + 1 < len(sentences) else ""
            
            # 如果当前句有句子结束标志，或者下一句以大转折开头
            is_sentence_end = any(sent.endswith(m) for m in SENTENCE_END_MARKERS)
            next_is_new_topic = any(next_sent.startswith(w) for w in ['但是', '然而', '不过', '所以', '因此', '首先', '另外'])
            
            if is_sentence_end or next_is_new_topic:
                result_parts.append(get_end_punctuation(sent))
            else:
                result_parts.append('，')
        else:
            # 最后一句，加句终标点
            result_parts.append(get_end_punctuation(sent))
    
    return ''.join(result_parts)

def process_long_text(text, max_clause_len=25):
    """
    处理文本的入口函数
    """
    return add_punctuation(text)

# ============================================================
# 主程序
# ============================================================

def main():
    # 获取输入
    if len(sys.argv) > 1:
        text_in = " ".join(sys.argv[1:])
    else:
        text_in = sys.stdin.read().strip()
    
    if not text_in:
        return
    
    # 处理并输出
    result = process_long_text(text_in)
    print(result)

if __name__ == "__main__":
    main()
