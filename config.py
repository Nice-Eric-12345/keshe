VECTOR_DB_PATH = "./vector_db"
DATA_DIR = "knowledge_base"

# ---- 切分 ----
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

# ---- 检索 ----
TOP_K = 4                  
FETCH_K = 40                
CONTEXT_CHAR_BUDGET = 6000   # 上下文总字数上限

# ---- 模型 ----
MODEL_NAME = "qwen3:4b-instruct"   
EMBED_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"
NUM_CTX = 8192              
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.3          
KEEP_ALIVE = "30m"

# ---- 增量构建 ----
MANIFEST_FILE = ".kb_manifest.json"
EMBED_BATCH = 64
