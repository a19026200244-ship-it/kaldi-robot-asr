#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ROS 语音处理节点 (Audio Processing Node)
交付物32 - 语音交互技术栈集成方案

功能:
1. 订阅 /audio/raw 音频流
2. 缓冲音频数据 (3-5秒)
3. 调用 denoise_and_recognize.sh 进行降噪和识别
4. 发布识别结果到 /speech/text

作者: Antigravity (AI Assistant)
日期: 2025-12-14
"""

import os
import sys
import time
import subprocess
import wave
import struct
import threading

# 尝试导入 ROS 库，如果失败则进入"模拟模式"
try:
    import rospy
    from std_msgs.msg import String, Int16MultiArray
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    print("警告: 未检测到 ROS 环境，将运行在模拟模式下。")

# 配置参数
AUDIO_TOPIC = "/audio/raw"
TEXT_TOPIC = "/speech/text"
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit = 2 bytes
BUFFER_DURATION = 30000  # 每次处理 5 秒音频
SCRIPT_PATH = os.path.abspath("denoise_and_recognize.sh")

class AudioProcessingNode:
    def __init__(self):
        self.audio_buffer = bytearray()
        self.buffer_lock = threading.Lock()
        self.is_processing = False
        
        if ROS_AVAILABLE:
            rospy.init_node('audio_processing_node', anonymous=True)
            
            # 发布者
            self.pub = rospy.Publisher(TEXT_TOPIC, String, queue_size=10)
            
            # 订阅者 (假设音频数据以 Int16MultiArray 格式传输)
            rospy.Subscriber(AUDIO_TOPIC, Int16MultiArray, self.audio_callback)
            
            print(f"ROS 节点已启动，正在监听 {AUDIO_TOPIC} ...")
        else:
            print("模拟节点已初始化。")

    def audio_callback(self, msg):
        """
        接收音频数据的回调函数
        """
        if self.is_processing:
            return  # 如果正在处理，丢弃新数据或存入二级缓存

        # 将 Int16 数组转换为字节流
        # 注意: 这里假设 msg.data 是 int16 列表
        raw_data = struct.pack(f'{len(msg.data)}h', *msg.data)
        
        with self.buffer_lock:
            self.audio_buffer.extend(raw_data)
            
            # 检查缓冲区是否已满
            bytes_needed = SAMPLE_RATE * SAMPLE_WIDTH * BUFFER_DURATION
            if len(self.audio_buffer) >= bytes_needed:
                # 取出数据进行处理
                chunk = self.audio_buffer[:bytes_needed]
                self.audio_buffer = self.audio_buffer[bytes_needed:]
                
                # 启动处理线程
                threading.Thread(target=self.process_audio, args=(chunk,)).start()

    def process_audio(self, audio_data):
        """
        保存音频 -> 调用脚本 -> 发布结果
        """
        self.is_processing = True
        temp_wav = f"temp_{int(time.time())}.wav"
        
        try:
            # 1. 保存为临时 WAV 文件
            print(f"正在保存 {BUFFER_DURATION}秒 音频到 {temp_wav}...")
            with wave.open(temp_wav, 'wb') as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(SAMPLE_WIDTH)
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_data)
            
            # 2. 调用集成脚本 (降噪 + 识别)
            print(f"调用 {SCRIPT_PATH} 进行处理...")
            # 使用 subprocess.check_output 获取脚本输出
            result = subprocess.run(
                [SCRIPT_PATH, temp_wav],
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                print(f"脚本执行失败: {result.stderr}")
                return

            # 3. 解析识别结果
            # recognize_noisy.sh 的输出格式中，识别结果在 "识别结果:" 下一行
            output_lines = result.stdout.split('\n')
            recognized_text = ""
            capture_next = False
            
            for line in output_lines:
                if "识别结果:" in line:
                    capture_next = True
                    continue
                if capture_next and line.strip() != "" and "=====" not in line:
                    recognized_text = line.strip()
                    break
            
            if recognized_text:
                print(f"识别成功: {recognized_text}")
                
                # 4. 发布到 ROS Topic
                if ROS_AVAILABLE:
                    self.pub.publish(recognized_text)
                    print(f"已发布到 {TEXT_TOPIC}")
            else:
                print("未能识别出有效文本。")

        except Exception as e:
            print(f"处理过程中出错: {e}")
        finally:
            # 清理临时文件
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
            # 清理生成的 clean 目录 (可选)
            clean_wav = f"clean/{temp_wav.replace('.wav', '_clean.wav')}"
            if os.path.exists(clean_wav):
                os.remove(clean_wav)
                
            self.is_processing = False

    def simulate_input(self, wav_file):
        """
        模拟模式：直接读取一个现有的 wav 文件作为输入
        """
        print(f"模拟输入: {wav_file}")
        with wave.open(wav_file, 'rb') as wf:
            frames = wf.readframes(wf.getnframes())
            # 模拟回调
            # 在模拟模式下，我们直接调用 process_audio，跳过 buffer 逻辑
            self.process_audio(frames)

if __name__ == '__main__':
    node = AudioProcessingNode()
    
    if ROS_AVAILABLE:
        rospy.spin()
    else:
        # 模拟运行
        if len(sys.argv) > 1:
            test_file = sys.argv[1]
            node.simulate_input(test_file)
        else:
            print("请提供测试音频文件路径进行模拟。")
            print(f"用法: python3 {sys.argv[0]} <test_audio.wav>")

