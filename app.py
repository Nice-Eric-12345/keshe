"""本地知识库问答（Streamlit 网页版）。

启动：
    streamlit run app.py
"""

import contextlib
import io
import json
import os
import re
import time

import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

import config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(BASE_DIR, config.MANIFEST_FILE)
DATA_PATH = os.path.join(BASE_DIR, config.DATA_DIR)

st.set_page_config(page_title="本地知识库问答", page_icon="📚", layout="wide")


# ============================================================
# 通用工具
# ============================================================
def read_manifest() -> dict:
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def write_manifest(data: dict) -> None:
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def kb_files() -> list[str]:
    try:
        return sorted(
            n for n in os.listdir(DATA_PATH)
            if os.path.isfile(os.path.join(DATA_PATH, n))
        )
    except Exception:  # noqa: BLE001
        return []


def human_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.0f}{unit}" if unit == "B" else f"{num:.1f}{unit}"
        num /= 1024
    return f"{num:.1f}GB"


def run_build() -> str:
    import build_db

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        build_db.build_vector_db()
    return buf.getvalue()


def flash(msg: str, kind: str = "success") -> None:
    """把一条提示存到 session_state，rerun 之后再显示。"""
    st.session_state["_flash"] = (msg, kind)


def do_build(label: str) -> None:
    """跑一次构建，然后 rerun 让全页刷新。"""
    with st.status(label, expanded=True) as state:
        box = st.empty()
        try:
            log = run_build()
            box.code(log[-1500:] or "（无输出）", language="text")
            state.update(label="构建完成", state="complete")
        except Exception as exc:  # noqa: BLE001
            state.update(label="构建失败", state="error")
            st.error(str(exc))
    st.cache_resource.clear()
    st.rerun()


# ============================================================
# 侧边栏 · 第一段（不依赖向量库）
# ============================================================
if "_flash" in st.session_state:
    _msg, _kind = st.session_state.pop("_flash")
    getattr(st.sidebar, _kind)(_msg)

st.sidebar.markdown("## 📚 知识库")

_manifest = read_manifest()
_files = kb_files()
_total_chunks = sum(
    e.get("chunks", 0) for e in _manifest.values() if isinstance(e, dict)
)

st.sidebar.markdown(
    f"""<div style="display:flex;gap:10px;margin:6px 0 14px">
      <div style="flex:1;padding:10px 12px;border-radius:10px;background:rgba(128,128,128,.12)">
        <div style="font-size:12px;opacity:.65">文档</div>
        <div style="font-size:20px;font-weight:600;line-height:1.3">{len(_files)} 个</div>
      </div>
      <div style="flex:1;padding:10px 12px;border-radius:10px;background:rgba(128,128,128,.12)">
        <div style="font-size:12px;opacity:.65">知识片段</div>
        <div style="font-size:20px;font-weight:600;line-height:1.3">{_total_chunks} 块</div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

if st.sidebar.button("🔄 重建知识库", use_container_width=True, type="primary"):
    do_build("正在重建知识库……")

st.sidebar.divider()

# 用平铺小标题代替 st.expander：expander 的箭头图标在字体异常时会糊成 "_arrow"
st.sidebar.markdown("##### ➕ 添加文档")
uploaded = st.sidebar.file_uploader(
    "选择文件",
    type=["pdf", "docx", "doc", "pptx", "ppt", "csv", "txt", "md", "markdown"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)
if uploaded and st.sidebar.button("保存并构建索引", use_container_width=True):
    os.makedirs(DATA_PATH, exist_ok=True)
    for file in uploaded:
        with open(os.path.join(DATA_PATH, file.name), "wb") as out:
            out.write(file.getbuffer())
    flash("已保存 " + "、".join(f.name for f in uploaded))
    do_build("正在构建索引……")


# ============================================================
# 向量库与模型
# ============================================================
@st.cache_resource
def load_vector_db() -> Chroma:
    embeddings = OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        dimensions=768,
    )
    db_path = config.VECTOR_DB_PATH
    if not os.path.isabs(db_path):
        db_path = os.path.join(BASE_DIR, db_path)
    return Chroma(persist_directory=db_path, embedding_function=embeddings)


@st.cache_resource
def load_llm() -> ChatOllama:
    return ChatOllama(
        model=config.MODEL_NAME,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.TEMPERATURE,
        num_ctx=config.NUM_CTX,
        num_predict=config.MAX_NEW_TOKENS,
        keep_alive=config.KEEP_ALIVE,
    )


try:
    db = load_vector_db()
    llm = load_llm()
except Exception as e:  # noqa: BLE001
    st.sidebar.error(f"初始化失败：{e}")
    st.caption("请确认 Ollama 正在运行，且向量库已构建。")
    st.stop()


# ============================================================
# 知识库文件管理（依赖 db）
# ============================================================
def delete_document(name: str) -> None:
    """删除一个文件：向量片段 + 原始文件 + manifest 记录，三处一起清。"""
    entry = read_manifest().get(name) or {}
    ids = entry.get("ids") or []

    if ids:
        try:
            db.delete(ids=ids)
        except Exception as exc:  # noqa: BLE001
            try:
                db._collection.delete(ids=ids)  # 兜底：不同版本签名差异
            except Exception:  # noqa: BLE001
                st.sidebar.warning(f"删除向量失败：{exc}")

    path = os.path.join(DATA_PATH, name)
    if os.path.exists(path):
        os.remove(path)

    data = read_manifest()
    data.pop(name, None)
    write_manifest(data)
    st.cache_resource.clear()


def cleanup_orphans() -> list[str]:
    """清理 manifest 中残留、但磁盘上文件已不存在的记录。"""
    data = read_manifest()
    orphans = [
        name for name in data
        if not os.path.exists(os.path.join(DATA_PATH, name))
    ]
    for name in orphans:
        ids = (data.get(name) or {}).get("ids") or []
        if ids:
            try:
                db.delete(ids=ids)
            except Exception:  # noqa: BLE001
                pass
        data.pop(name, None)
    if orphans:
        write_manifest(data)
        st.cache_resource.clear()
    return orphans


def clear_all() -> None:
    data = read_manifest()
    for entry in data.values():
        ids = (entry or {}).get("ids") or []
        if ids:
            try:
                db.delete(ids=ids)
            except Exception:  # noqa: BLE001
                pass
    for name in kb_files():
        try:
            os.remove(os.path.join(DATA_PATH, name))
        except OSError:
            pass
    write_manifest({})
    st.cache_resource.clear()


st.sidebar.divider()
st.sidebar.markdown("##### 📄 知识库文件")

if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None
if "confirm_clear" not in st.session_state:
    st.session_state.confirm_clear = False

if not _files:
    st.sidebar.caption("暂无文件")

for name in _files:
    cols = st.sidebar.columns([0.72, 0.28], gap="small")
    size = human_size(os.path.getsize(os.path.join(DATA_PATH, name)))
    cols[0].caption(f"{name} · {size}")

    if st.session_state.pending_delete == name:
        if cols[1].button("确认", key=f"ok_{name}", type="primary"):
            delete_document(name)
            st.session_state.pending_delete = None
            flash(f"已删除：{name}")
            st.rerun()
        else:
            # 再点一下别处可取消，这里给个显式取消按钮
            pass
    else:
        if cols[1].button("删", key=f"del_{name}", help="删除该文件"):
            st.session_state.pending_delete = name
            st.rerun()

if st.session_state.pending_delete:
    st.sidebar.caption(f"⚠️ 再次点击「确认」才会删除：{st.session_state.pending_delete}")
    if st.sidebar.button("取消删除", use_container_width=True):
        st.session_state.pending_delete = None
        st.rerun()

if st.sidebar.button(
    "🧹 清理失效记录",
    use_container_width=True,
    help="清理 manifest 中残留、但文件已被手动删除的记录",
    disabled=not _files,
):
    _removed = cleanup_orphans()
    flash(
        f"已清理 {len(_removed)} 条失效记录" if _removed else "没有需要清理的记录",
        "info",
    )
    st.rerun()

if st.session_state.confirm_clear:
    st.sidebar.warning("确认要清空全部文档？此操作不可恢复。")
    if st.sidebar.button("⚠️ 确认清空", use_container_width=True, type="primary"):
        clear_all()
        st.session_state.confirm_clear = False
        flash("知识库已清空")
        st.rerun()
    if st.sidebar.button("取消", use_container_width=True):
        st.session_state.confirm_clear = False
        st.rerun()
elif _files:
    if st.sidebar.button("🗑 清空知识库", use_container_width=True):
        st.session_state.confirm_clear = True
        st.rerun()

st.sidebar.divider()
st.sidebar.caption(f"对话模型 `{config.MODEL_NAME}`")
st.sidebar.caption(f"向量模型 `{config.EMBED_MODEL}`")
top_k = st.sidebar.slider("每次检索片段数", 3, 12, config.TOP_K)

if st.sidebar.button("🗑 清空对话", use_container_width=True):
    st.session_state.messages = []
    st.rerun()


# ============================================================
# 检索
# ============================================================
def keywords(text: str) -> set[str]:
    han = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
    grams = {han[i:i + 2] for i in range(len(han) - 1)}
    words = set(re.findall(r"[a-zA-Z0-9_]{2,}", text.lower()))
    return grams | words


def hit_ratio(qset: set[str], content: str) -> float:
    if not qset:
        return 0.0
    content = content.lower()
    return sum(1 for g in qset if g in content) / len(qset)


def retrieve(question: str, k: int):
    qset = keywords(question)
    pairs = db.similarity_search_with_score(question, k=max(config.FETCH_K, k))
    scored = []
    for doc, distance in pairs:
        similarity = 1.0 / (1.0 + float(distance))
        scored.append((similarity + 0.6 * hit_ratio(qset, doc.page_content), doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:k]]


def build_context(docs):
    parts, sources, used = [], [], 0
    for i, doc in enumerate(docs, start=1):
        text = " ".join(doc.page_content.split())
        if not text:
            continue
        remain = config.CONTEXT_CHAR_BUDGET - used
        if remain <= 0:
            break
        if len(text) > remain:
            text = text[:remain]

        meta = doc.metadata or {}
        source = os.path.basename(str(meta.get("source", "未知")))
        page = meta.get("page_number") or meta.get("page") or ""
        label = f"[{i}]《{source}》" + (
            f" 第{page}页" if str(page) not in ("", "None") else ""
        )
        parts.append(f"{label}\n{text}")
        sources.append(label)
        used += len(text)
    return "\n\n".join(parts), sources


SYSTEM_PROMPT = """你是资料问答助手，回答必须遵守：
1. 第一句先给直接结论，然后再分点展开，最多 5 点。
2. 每条关键结论后用 [n] 标注依据的资料编号，例如 [1]、[2]。
3. 资料中没有直接提到时，先写“资料中没有直接提到”，再给通用理解并标注“（推测）”，不得编造引用编号。
4. 只要资料中出现相关术语或同义表述，就应当基于资料作答，不要因为表述与问题不同就判定“未找到”。
5. 资料完全无法支撑回答时，才说明“资料中未找到相关内容”。
6. 用简洁中文，不要整段复述资料原文。"""


# ============================================================
# 主区域
# ============================================================
st.markdown("### 📚 本地知识库问答")  # 用 h3 代替 st.title，避免 wide 模式下标题过大
st.caption("基于本地 Ollama 模型，资料不会离开你的电脑。")

if not _files:
    st.info("知识库还没有文档：把文件放进 `knowledge_base`，或在左侧上传。")
elif not _total_chunks:
    st.warning("知识库里有文件但还没有索引，点左侧「重建知识库」。")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption("来源：" + "；".join(msg["sources"]))

if question := st.chat_input("请输入问题"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("🔍 正在检索…", expanded=False)
        t0 = time.time()
        docs = retrieve(question, top_k)
        t1 = time.time()
        context, sources = build_context(docs)

        if not context:
            status.update(label="⚠️ 向量库里没有可用内容", state="error")
            answer = "向量库里还没有可用内容，请先重建知识库。"
            st.markdown(answer)
        else:
            status.update(
                label=f"📚 命中 {len(docs)} 个片段 · 检索 {t1 - t0:.2f}s",
                state="running",
            )
            messages = [
                ("system", SYSTEM_PROMPT),
                ("human", f"【资料】\n{context}\n\n【问题】\n{question}"),
            ]
            answer = st.write_stream(llm.stream(messages))
            t2 = time.time()
            status.update(
                label=f"✅ 检索 {t1 - t0:.2f}s · 生成 {t2 - t1:.1f}s · 上下文 {len(context)} 字",
                state="complete",
            )
            if sources:
                st.caption("来源：" + "；".join(sources))

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )