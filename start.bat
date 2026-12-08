@chcp 65001 >nul
@echo off
cd /d %~dp0

echo [1/3] 检查 Ollama ...
curl -s -o nul --max-time 3 http://localhost:11434/api/tags
if errorlevel 1 (
    echo     ❌ Ollama 没在运行，请先打开 Ollama，然后重新双击本文件。
    pause
    exit /b 1
)

echo [2/3] 同步向量库 ...
py -m uv run python build_db.py

echo [3/3] 启动网页 ...
start "" http://localhost:8501
py -m uv run streamlit run app.py

pause