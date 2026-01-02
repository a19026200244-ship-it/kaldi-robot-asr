# 使用包含 Kaldi 运行环境的基础镜像
# 这是一个假设的镜像名，实际交付时建议使用已经安装好 Kaldi 的 Ubuntu 镜像
FROM ubuntu:20.04

# 设置非交互模式
ENV DEBIAN_FRONTEND=noninteractive

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    sox \
    libatlas-base-dev \
    g++ \
    make \
    cmake \
    git \
    wget \
    bc \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制项目文件
# 在实际构建时，我们会复制整个 s5 目录
COPY . /app/kaldi_project

# 安装 Python 依赖
RUN pip3 install --no-cache-dir -r /app/kaldi_project/operation/requirements.txt

# 设置环境变量 (Kaldi 必需)
ENV KALDI_ROOT=/app/kaldi
ENV PATH=$KALDI_ROOT/src/bin:$KALDI_ROOT/tools/openfst/bin:$KALDI_ROOT/src/fstbin:$KALDI_ROOT/src/gmmbin:$KALDI_ROOT/src/featbin:$KALDI_ROOT/src/nnetbin:$KALDI_ROOT/src/nnet2bin:$KALDI_ROOT/src/nnet3bin:$KALDI_ROOT/src/chainbin:$KALDI_ROOT/src/ivectorbin:$KALDI_ROOT/src/lmbin:$PATH

# 暴露 API 端口
EXPOSE 8000

# 启动 API 服务
CMD ["python3", "/app/kaldi_project/operation/app.py"]
