#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sqlite3
import os

def view_database(db_path):
    if not os.path.exists(db_path):
        print(f"错误: 数据库文件 {db_path} 不存在。")
        return

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 获取记录总数
        cursor.execute("SELECT COUNT(*) FROM recognition_results")
        total = cursor.fetchone()[0]
        print(f"数据库共有 {total} 条记录\n")
        
        # 获取最近的数据
        cursor.execute("SELECT * FROM recognition_results ORDER BY timestamp DESC LIMIT 20")
        rows = cursor.fetchall()
        
        if not rows:
            print("数据库中尚无记录。")
            return

        # 打印表头
        print(f"{'ID':<4} | {'时间戳':<20} | {'关键词':<30} | {'识别文本'}")
        print("-" * 100)
        
        for row in rows:
            # row 结构: (id, timestamp, punctuated_text, extracted_keywords)
            db_id, ts, punc, keywords = row
            # 截断过长的文本以便显示
            display_text = punc if len(punc) < 50 else punc[:47] + "..."
            keywords_display = keywords if keywords else "无"
            print(f"{db_id:<4} | {ts:<20} | {keywords_display:<30} | {display_text}")
            
        conn.close()
    except Exception as e:
        print(f"读取数据库时出错: {e}")

if __name__ == "__main__":
    # 尝试导入配置
    try:
        from config import DATABASE_PATH
        db_file = DATABASE_PATH
    except ImportError:
        db_file = "database/recognition_results.db"
    
    view_database(db_file)
