import os
import re
import time
import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
import config

st.set_page_config(page_title="本地知识库问答", page_icon="📚")
st.title("📚 本地知识库问答")
# ---------------- 向量库 ----------------
@st.cache_resource
def load_vector_db():
    embeddings = OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        dimensions=768,
    )
    return Chroma(
        persist_directory=config.VECTOR_DB_PATH,
        embedding_function=embeddings,
    )

@st.cache_resource
def load_llm():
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
except Exception as e:
    st.error(f"初始化失败：{e}")
    st.stop()
# ---------------- 检索 ----------------
def keywords(text):
    """中文取 bigram，英文/数字取单词，用于关键词命中打分。"""
    han = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
    grams = {han[i:i + 2] for i in range(len(han) - 1)}
    words = set(re.findall(r"[a-zA-Z0-9_]{2,}", text.lower()))
    return grams | words

def hit_ratio(qset, content):
    if not qset:
        return 0.0
    content = content.lower()
    return sum(1 for g in qset if g in content) / len(qset)

def retrieve(question):
    """只向量化一次：取 FETCH_K 个候选，按 相似度 + 关键词命中 重排。"""
    qset = keywords(question)
    pairs = db.similarity_search_with_score(question, k=config.FETCH_K)

    scored = []
    for doc, distance in pairs:
        similarity = 1.0 / (1.0 + float(distance))
        scored.append((similarity + 0.6 * hit_ratio(qset, doc.page_content), doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[: config.TOP_K]]

def build_context(docs):
    """按字数预算拼上下文，返回 (上下文, 来源列表)。"""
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
        label = f"[{i}]《{source}》" + (f" 第{page}页" if str(page) not in ("", "None") else "")

        parts.append(f"{label}\n{text}")
        sources.append(label.replace("\n", " "))
        used += len(text)

    return "\n\n".join(parts), sources

# ---------------- 提示词 ----------------
SYSTEM_PROMPT = """你是资料问答助手，回答必须遵守：
1. 第一句先给直接结论，然后再分点展开，最多 5 点。
2. 每条关键结论后用 [n] 标注依据的资料编号，例如 [1]、[2]。
3. 资料没有直接提到时，先写“资料中没有直接提到”，再给出你的通用理解，并标注“（推测）”，不得编造引用编号。
4. 用简洁中文，不要整段复述资料原文。"""

# ---------------- 对话 ----------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant",
         "content": "你好，先运行 build_db.py 构建知识库，然后就可以提问了。"}
    ]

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
        status = st.status("🔍 正在检索知识库…", expanded=False)
        t0 = time.time()
        docs = retrieve(question)
        t1 = time.time()
        context, sources = build_context(docs)

        if not context:
            status.update(label="⚠️ 向量库里没有可用内容", state="error")
            answer = "向量库里还没有可用内容，请先运行 build_db.py 构建知识库。"
            st.markdown(answer)
        else:
            status.update(
                label=f"📚 命中 {len(docs)} 个片段 · 检索 {t1 - t0:.2f}s，正在生成回答…",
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