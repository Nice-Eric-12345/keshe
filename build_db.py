import os
import sys
import json
import time
import hashlib
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from config import *

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, DATA_DIR)
MANIFEST = os.path.join(BASE_DIR, MANIFEST_FILE)
SUPPORTED = (".txt", ".md", ".markdown", ".pdf", ".docx", ".ppt", ".pptx", ".csv")

def parse_file(path):
    """解析成「按页/按幻灯片」的 Document 列表。"""
    suffix = os.path.splitext(path)[1].lower()

    if suffix == ".pptx":
        from unstructured.partition.pptx import partition_pptx
        elements = partition_pptx(filename=path)
    elif suffix == ".ppt":
        from unstructured.partition.ppt import partition_ppt
        elements = partition_ppt(filename=path)
    elif suffix == ".pdf":
        from unstructured.partition.pdf import partition_pdf
        elements = partition_pdf(filename=path)
    elif suffix == ".docx":
        from unstructured.partition.docx import partition_docx
        elements = partition_docx(filename=path)
    elif suffix == ".csv":
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                cells = [c.strip() for c in line.replace("\t", ",").split(",")]
                rows.append(" | ".join(c for c in cells if c))
        text = "\n".join(r for r in rows if r)
        return [Document(page_content=text,
                         metadata={"source": os.path.basename(path), "page_number": ""})] if text.strip() else []
    else:
        from unstructured.partition.text import partition_text
        elements = partition_text(filename=path)

    pages = {}
    for el in elements:
        text = str(el).strip()
        if not text:
            continue
        meta = getattr(el, "metadata", None)
        page = getattr(meta, "page_number", None) if meta else None
        key = page if page not in (None, "") else 0
        pages.setdefault(key, []).append(text)

    docs = []
    for page, parts in pages.items():
        docs.append(Document(
            page_content="\n".join(parts),
            metadata={"source": os.path.basename(path),
                      "page_number": "" if page == 0 else str(page)},
        ))
    return docs


def load_manifest():
    if os.path.exists(MANIFEST):
        try:
            with open(MANIFEST, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_manifest(data):
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def file_signature(path):
    st = os.stat(path)
    return f"{st.st_size}-{int(st.st_mtime)}"


def build_vector_db(rebuild=False):
    started = time.time()

    if not os.path.isdir(DATA_PATH):
        print(f"❌ 文件夹不存在: {DATA_PATH}")
        return

    files = sorted(f for f in os.listdir(DATA_PATH)
                   if f.lower().endswith(SUPPORTED) and not f.startswith("."))
    if not files:
        print(f"❌ 没有发现支持的文件（{', '.join(SUPPORTED)}）")
        return

    emb = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL, dimensions=768)
    db = Chroma(persist_directory=VECTOR_DB_PATH, embedding_function=emb)

    manifest = {} if rebuild else load_manifest()

    if rebuild:
        try:
            old_ids = db.get().get("ids", [])
            if old_ids:
                db.delete(ids=old_ids)
            print(f"🧹 已清空旧向量库（{len(old_ids)} 个片段）")
        except Exception as e:
            print(f"⚠️ 清空旧库失败：{e}")
        manifest = {}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", ". ", "，", " ", ""],
    )

    processed = skipped = 0
    print(f"🔍 发现 {len(files)} 个文件，正在增量处理…")

    for name in files:
        path = os.path.join(DATA_PATH, name)
        sig = file_signature(path)
        entry = manifest.get(name)

        if entry and entry.get("sig") == sig:
            skipped += 1
            continue

        # 先删掉这个文件的旧向量，避免重复
        if entry and entry.get("ids"):
            try:
                db.delete(ids=entry["ids"])
            except Exception as e:
                print(f"  ⚠️ 清理旧片段失败 {name}：{e}")

        try:
            docs = parse_file(path)
            chunks = splitter.split_documents(docs)
            chunks = [c for c in chunks if c.page_content.strip()]
            if not chunks:
                print(f"  ⚠️ 提取内容为空：{name}")
                manifest.pop(name, None)
                continue

            prefix = hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
            ids = [f"{prefix}-{i}" for i in range(len(chunks))]

            for i in range(0, len(chunks), EMBED_BATCH):
                db.add_documents(chunks[i:i + EMBED_BATCH], ids=ids[i:i + EMBED_BATCH])

            manifest[name] = {"sig": sig, "ids": ids, "chunks": len(chunks)}
            processed += 1
            print(f"  ✅ {name} → {len(chunks)} 个片段")

        except Exception as e:
            print(f"  ❌ 解析失败 {name}：{e}")
            continue

    save_manifest(manifest)

    try:
        total = len(db.get().get("ids", []))
    except Exception:
        total = 0

    print(f"🚀 完成：更新 {processed} 个、跳过 {skipped} 个，库内共 {total} 个片段，"
          f"耗时 {time.time() - started:.1f}s")
    print(f"   向量库位置：{VECTOR_DB_PATH}")


if __name__ == "__main__":
    build_vector_db(rebuild="--rebuild" in sys.argv)