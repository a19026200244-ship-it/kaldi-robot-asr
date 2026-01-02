from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import subprocess
import os
import uuid
import shutil

app = FastAPI()

# 路径配置
PROJECT_ROOT = "/home/jing/kaldi/egs/aishell/s5"
RECOGNIZE_SCRIPT = os.path.join(PROJECT_ROOT, "operation/denoise_RNNoise.sh")
INDEX_HTML = os.path.join(PROJECT_ROOT, "operation/index.html")
TEMP_DIR = "/tmp/kaldi_web_api"

os.makedirs(TEMP_DIR, exist_ok=True)

# 允许跨域请求
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def get_index():
    if os.path.exists(INDEX_HTML):
        return FileResponse(INDEX_HTML)
    return JSONResponse(status_code=404, content={"message": f"Index file not found at {INDEX_HTML}"})

@app.post("/recognize")
async def recognize_audio(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    input_path = os.path.join(TEMP_DIR, f"{file_id}.wav")
    
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        process = subprocess.Popen(
            ["bash", RECOGNIZE_SCRIPT, input_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=PROJECT_ROOT,
            env=os.environ.copy()
        )
        stdout, stderr = process.communicate()
        output = stdout.decode("utf-8")
        error_output = stderr.decode("utf-8")
        
        print(f"Subprocess Output:\n{output}")
        print(f"Subprocess Error:\n{error_output}")
        
        result_text = ""
        lines = output.splitlines()
        
        # 尝试提取标点恢复后的结果
        for i, line in enumerate(lines):
            if "[阶段2] 标点恢复" in line:
                # 结果通常在下一行
                if i + 1 < len(lines):
                    candidate = lines[i+1].strip()
                    if candidate:
                        result_text = candidate
                        break
        
        # 如果没找到，尝试提取原始识别结果
        if not result_text:
            for i, line in enumerate(lines):
                if "[阶段1] Kaldi 原始识别:" in line:
                    if i + 1 < len(lines):
                        candidate = lines[i+1].strip()
                        if candidate:
                            result_text = candidate
                            break

        if not result_text:
            result_text = "未检测到有效语音或识别失败"

        return {
            "status": "success",
            "text": result_text
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)

if __name__ == "__main__":
    import uvicorn
    # 监听所有接口，方便外部访问
    uvicorn.run(app, host="0.0.0.0", port=8000)