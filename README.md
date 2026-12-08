# python+ollama部署大模型的RAG本地知识库问答系统

基于 Python + Ollama 的本地 RAG 知识库问答系统，全程本地运行，无需云端 API Key。

## 环境准备

### 1. 安装 uv

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

安装后重新打开终端，验证：
```powershell
uv --version
```

### 2. 安装依赖

项目根目录下执行：

```powershell
uv sync
```

uv 会自动创建 `.venv` 虚拟环境并安装全部依赖，无需手动激活。

### 3. 安装 Ollama 并拉取模型

从 https://ollama.com/download 下载安装 Ollama，然后执行：

```powershell
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text
```

两个模型合计约 3.5GB，下载完成后用 `ollama list` 确认。

### 4. 准备知识库文档

在项目根目录创建 `knowledge_base` 文件夹，放入 PDF / TXT / MD 格式的文档。

## 运行

### 方式一：双击启动

直接双击 `start.bat`，脚本会自动检测 Ollama、同步向量库并打开浏览器。

### 方式二：命令行启动

```powershell
uv run python build_db.py
uv run streamlit run app.py

```

访问 http://localhost:8501

## 注意事项

**内存占用**：模型加载后常驻内存，qwen3:4b 约占 3GB。`KEEP_ALIVE = "30m"` 表示空闲 30 分钟才卸载，期间内存不释放属正常现象。构建向量库时若卡顿或内存不足，把 `config.py` 里的 `EMBED_BATCH` 从 64 改为 32 或 16。

**Ollama 未启动**：若提示「Ollama 没在运行」，从开始菜单启动 Ollama，等托盘图标出现后重新双击 `start.bat`。

**首次运行较慢**：第一次提问需加载模型，可能等待 10~30 秒，后续会明显加快。

**修改切分参数后**：若改动了 `CHUNK_SIZE` 或 `CHUNK_OVERLAP`，需删除 `vector_db/` 和 `.kb_manifest.json` 后全量重建，否则新旧切分方式会混用。

**文档编码**：txt 文件必须保存为 UTF-8 编码，否则中文乱码。扫描版 PDF 需先做 OCR。

**端口占用**：Streamlit 默认 8501 端口，被占用时会自动切换，按终端提示的地址访问即可。

**更新知识库**：新增或修改文档后，重新运行 `build_db.py` 或重新双击 `start.bat`，脚本会自动增量同步。
