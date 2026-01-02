#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据库存储和关键词提取脚本
功能：
1. 将识别结果存入 SQLite 数据库
2. 从关键词文件中提取匹配的关键词
3. 自动维护数据库大小（超过1000条时删除最旧记录）
"""

import sqlite3
import sys
import os

# 数据库最大记录数
MAX_RECORDS = 1000

def init_db(db_path):
    """初始化数据库和表结构"""
    # 确保目录存在
    db_dir = os.path.dirname(db_path)
    if db_dir and not os.path.exists(db_dir):
        os.makedirs(db_dir)
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # 创建表：存储标点文本、提取的关键词和时间戳（已移除 raw_text）
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS recognition_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            punctuated_text TEXT,
            extracted_keywords TEXT
        )
    ''')
    conn.commit()
    return conn

def check_and_cleanup(conn, max_records=MAX_RECORDS):
    """检查记录数量，如果超过限制则删除最旧的记录"""
    cursor = conn.cursor()
    
    # 获取当前记录数
    cursor.execute("SELECT COUNT(*) FROM recognition_results")
    count = cursor.fetchone()[0]
    
    # 如果达到或超过最大记录数，删除最旧的记录
    if count >= max_records:
        # 计算需要删除的记录数（删除最旧的，为新记录腾出空间）
        to_delete = count - max_records + 1
        cursor.execute('''
            DELETE FROM recognition_results 
            WHERE id IN (
                SELECT id FROM recognition_results 
                ORDER BY timestamp ASC 
                LIMIT ?
            )
        ''', (to_delete,))
        conn.commit()
        print(f"[数据库] 已删除 {to_delete} 条最旧记录，保持记录数在 {max_records} 条以内")

def load_keywords(keyword_file):
    """从文件中加载关键词列表"""
    if not os.path.exists(keyword_file):
        print(f"警告: 关键词文件 {keyword_file} 不存在。")
        return []
    with open(keyword_file, 'r', encoding='utf-8') as f:
        # 过滤空行并去除首尾空格
        keywords = [line.strip() for line in f if line.strip()]
    return keywords

def extract_keywords(text, keyword_list):
    """在文本中查找并提取匹配的关键词"""
    if not text:
        return ""
    found = []
    for kw in keyword_list:
        if kw in text:
            found.append(kw)
    # 返回以逗号分隔的关键词字符串
    return ",".join(found)

def main():
    # 获取配置路径
    # 优先使用环境变量或配置文件
    db_path = os.environ.get('DATABASE_PATH', 'database/recognition_results.db')
    keyword_file = os.environ.get('KEYWORDS_FILE', 'operation/keywords.txt')
    
    # 获取输入参数
    if len(sys.argv) < 2:
        # 如果没有通过参数传递，尝试从 stdin 读取
        if not sys.stdin.isatty():
            punctuated_text = sys.stdin.read().strip()
        else:
            print("用法: python3 save_and_extract.py <punctuated_text>")
            print("  或: python3 save_and_extract.py <raw_text> <punctuated_text>")
            return
    elif len(sys.argv) == 2:
        # 只有一个参数，作为 punctuated_text
        punctuated_text = sys.argv[1]
    else:
        # 兼容旧版本：两个参数时，第二个是 punctuated_text
        punctuated_text = sys.argv[2]

    if not punctuated_text:
        print("错误: 识别结果为空，跳过存库。")
        return

    # 1. 加载关键词
    keywords = load_keywords(keyword_file)
    
    # 2. 提取关键词
    extracted = extract_keywords(punctuated_text, keywords)
    
    # 3. 存入数据库
    try:
        conn = init_db(db_path)
        
        # 检查并清理旧记录
        check_and_cleanup(conn, MAX_RECORDS)
        
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO recognition_results (punctuated_text, extracted_keywords)
            VALUES (?, ?)
        ''', (punctuated_text, extracted))
        conn.commit()
        conn.close()
        
        print(f"\n[数据库] 结果已成功存入 {db_path}")
        print(f"[关键词] 提取到 {len(extracted.split(',')) if extracted else 0} 个关键词: {extracted if extracted else '无'}")
    except Exception as e:
        print(f"错误: 数据库操作失败 - {e}")

if __name__ == "__main__":
    main()
