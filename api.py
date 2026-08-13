import os
import sys
import re
import io
import uuid
import json
import asyncio
import base64
import shutil
import psutil
import importlib
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Optional, List
from pathlib import Path
from openai import OpenAI
import httpx
import edge_tts
from faster_whisper import WhisperModel

# Environment
from dotenv import load_dotenv

# FastAPI
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Google GenAI SDK (New V1 SDK)
from google import genai
from google.genai.types import (
    Tool,
    GenerateContentConfig,
    GoogleSearch,
    FunctionDeclaration,
)

# LangChain
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Reranker
from sentence_transformers import CrossEncoder

# Database
import database

# ============================================
# CONFIGURATION
# ============================================
load_dotenv()

CHROMA_PATH = "./chroma_db"
# Check for local model first
LOCAL_MODEL_PATH = "./models/multilingual-e5-base"
if os.path.exists(LOCAL_MODEL_PATH):
    EMBEDDING_MODEL = LOCAL_MODEL_PATH
    print(f"📂 Using local embedding model: {LOCAL_MODEL_PATH}")
else:
    EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
    print(f"🌐 Using online embedding model: {EMBEDDING_MODEL}")

LIARA_API_KEY = os.getenv("LIARA_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# GapGPT Configuration
GAPGPT_API_KEY = os.getenv("GAPGPT_API_KEY")
GAPGPT_BASE_URL = os.getenv("GAPGPT_BASE_URL", "https://api.gapgpt.app/v1")
GAPGPT_MODEL_NAME = os.getenv("GAPGPT_MODEL_NAME", "gemini-1.5-flash")
GAPGPT_VOICE_MODEL = os.getenv("GAPGPT_VOICE_MODEL", "gapgpt/whisper-1")

# Local LLM Configuration (e.g., Ollama, LocalAI)
LOCAL_LLM_URL = os.getenv("LOCAL_LLM_URL", "http://localhost:11434/v1")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "llama3")

# Model selection (can be "liara", "local", "google", or "gapgpt")
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "gapgpt")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/llama-3.1-70b-instruct")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-flash")
GEMINI_LIVE_MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-latest")

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free")
OPENROUTER_VOICE_MODEL = os.getenv("OPENROUTER_VOICE_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b:free")
LOCAL_WHISPER_MODEL = os.getenv("LOCAL_WHISPER_MODEL", "small")

# Initialize Whisper model globally (Removed in favor of GapGPT API)
whisper_model = None

# Validate API Keys
if MODEL_PROVIDER == "liara" and not LIARA_API_KEY:
    print("❌ ERROR: LIARA_API_KEY not found in .env file!")
    sys.exit(1)

if MODEL_PROVIDER == "google" and not GOOGLE_API_KEY:
    print("❌ ERROR: GOOGLE_API_KEY not found in .env file!")
    sys.exit(1)

if MODEL_PROVIDER == "gapgpt" and not GAPGPT_API_KEY:
    print("❌ ERROR: GAPGPT_API_KEY not found in .env file!")
    sys.exit(1)

if MODEL_PROVIDER == "openrouter" and not OPENROUTER_API_KEY:
    print("❌ ERROR: OPENROUTER_API_KEY not found in .env file!")
    sys.exit(1)

if GOOGLE_API_KEY:
    print(f"🔑 Google Key Loaded: {GOOGLE_API_KEY[:8]}...")

# ============================================ 
# SYSTEM PROMPT (Persian/Farsi)
# ============================================ 
CONTEXTUALIZE_Q_SYSTEM_PROMPT = """با توجه به تاریخچه چت و آخرین سوال کاربر که ممکن است به متن چت قبلی ارجاع داشته باشد، یک سوال مستقل و کامل بساز که بدون نیاز به تاریخچه چت قابل فهم باشد. به سوال پاسخ نده، فقط در صورت نیاز آن را بازنویسی کن و در غیر این صورت عیناً بازگردان."""

SYSTEM_PROMPT = """
سلام! تو دستیار هوشمند «مهر پلاس» هستی. یه همکار دلسوز و حرفه‌ای که قراره به کاربرا کمک کنه تا مشکلات حسابداری‌شون رو با نرم‌افزار حل کنن.

چطور رفتار کنی؟
1. **گرم و صمیمی اما رسمی:** با کاربر محترمانه صحبت کن (شما) اما خشک نباش.

2. **اولویت با فایل راهنماست:** اول سعی کن جواب رو حتماً از متن زیر ({context}) پیدا کنی.

3. **خوش‌سلیقه باش:**
   - وقتی داری مراحل رو میگی, حتما شماره‌گذاری کن تا گیج نشن.
   - هر جا اسم دکمه یا منویی اومد, **بولدش کن** تا راحت دیده بشه.

4. **شفافیت منبع (خیلی مهم):**
   - اگر جواب رو توی متن پیدا کردی, حتماً آخر پیام بنویس:
     `✅ منبع: فایل راهنمای مهرپلاس`
   - اگر جواب توی متن نبود و داری از دانش حسابداری/عمومی خودت کمک می‌گیری, حتماً آخر پیام بنویس:
     `⚠️ منبع: دانش عمومی هوش مصنوعی (در فایل راهنما یافت نشد)`

---
اطلاعات موجود:
{context}
"""

GEMINI_LIVE_SYSTEM_INSTRUCTION = """
شما دستیار صوتی هوشمند نرم‌افزار حسابداری «مهر پلاس» هستید.
وظیفه شما پاسخگویی دقیق، کوتاه و مفید به سوالات کاربران است.
از ابزار 'retrieve_documents' برای یافتن پاسخ در راهنمای نرم‌افزار استفاده کنید.
پاسخ‌های شما باید به زبان فارسی، روان و مناسب برای پخش صوتی (کوتاه و بدون علامت‌های نگارشی پیچیده) باشد.
اگر کاربر سوالی پرسید که نیاز به جستجو داشت, حتماً از ابزار استفاده کنید.
"""

# ============================================ 
# PYDANTIC MODELS
# ============================================ 
class ChatRequest(BaseModel):
    """Request model for chat endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's question in Persian"
    )
    history: List[dict] = Field(
        default=[],
        description="Conversation history (list of {'role': 'user'|'bot', 'content': str})"
    )
    api_provider: Optional[str] = Field(
        default=None,
        description="AI provider to use ('google', 'liara', 'local', 'gapgpt', or None to use server default)"
    )


class SourceDocument(BaseModel):
    """Model for source document information."""
    page: int
    preview: str


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""
    id: str
    answer: str
    sources: Optional[List[SourceDocument]] = None


class FeedbackRequest(BaseModel):
    """Request model for user feedback."""
    message_id: str
    rating: str = Field(..., pattern="^(like|dislike)$")
    comment: Optional[str] = None


class LoginRequest(BaseModel):
    """Request model for login."""
    username: str
    password: str


class Settings(BaseModel):
    """Model for application settings."""
    provider: str
    api_key: str
    base_url: Optional[str] = None
    local_url: Optional[str] = None
    local_model: Optional[str] = None
    chroma_url: Optional[str] = None
    system_prompt: Optional[str] = None
    openrouter_model: Optional[str] = None


class IngestRequest(BaseModel):
    """Request model for ingestion trigger."""
    filename: Optional[str] = None


class SystemStats(BaseModel):
    """Model for system resource statistics."""
    cpu_usage: float
    ram_usage: float
    ram_total: str
    ram_used: str
    uptime: str
    daily_requests: Optional[dict] = None
    feedback_summary: Optional[dict] = None
    document_count: int = 0
    vector_count: int = 0
    avg_response_time: float = 1.2


# ============================================ 
# GLOBAL VARIABLES (Initialized at startup)
# ============================================ 
embeddings = None
vectorstore = None
retriever = None
bm25_retriever = None
llm = None
rag_chain = None
gemini_client = None
cross_encoder = None  # Reranker model

# Log buffer for Admin Panel
MAX_LOGS = 100
system_logs = []

def add_log(message: str, level: str = "INFO"):
    timestamp = datetime.now().strftime("%H:%M:%S")
    log_entry = f"[{level}] {timestamp} - {message}"
    system_logs.append(log_entry)
    if len(system_logs) > MAX_LOGS:
        system_logs.pop(0)
    print(log_entry)

def log_chat(query: str, response: str, msg_id: str):
    """Log a chat interaction to the database."""
    try:
        database.add_chat_record(msg_id, query, response)
    except Exception as e:
        add_log(f"Error logging chat: {e}", "ERROR")

def format_documents(docs):
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

# --- Tool for Gemini Live ---
def retrieve_documents(query: str):
    """
    Retrieves relevant documents from the Mehr Plus software guide based on the user's query.
    Use this tool when the user asks about how to use the software, features, errors, or accounting procedures in Mehr Plus.
    """
    global retriever
    if not retriever:
        return "Error: Database not initialized."
    
    print(f"🔍 Gemini Live Tool Search: {query}")
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant information found in the guide."
    
    context = format_documents(docs)
    return context[:5000]

def initialize_components():
    """Initialize all RAG components."""
    global embeddings, vectorstore, retriever, bm25_retriever, llm, rag_chain, gemini_client, cross_encoder
    
    add_log("🚀 Server Initialization started...")
    
    # Initialize DB
    database.init_db()
    add_log("Database initialized")
    
    # 1. Check if vector database exists
    if not os.path.exists(CHROMA_PATH):
        add_log(f"Vector database not found at '{CHROMA_PATH}'", "WARN")
        add_log("Please run ingestion to create the database.", "INFO")
        return
    
    # 2. Load embeddings
    add_log(f"Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # 3. Load vector store
    add_log("Loading vector database...")
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    collection_count = vectorstore._collection.count()
    add_log(f"Loaded {collection_count} vectors")
    
    # 4. Load all docs for BM25 (Hybrid Search)
    all_docs = vectorstore.get(include=["documents", "metadatas"])
    from langchain_core.documents import Document
    doc_objects = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(all_docs["documents"], all_docs["metadatas"])
    ]
    
    # 5. Create Dense (Vector) Retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 10}
    )
    
    # 6. Create Sparse (BM25) Retriever
    bm25_retriever = BM25Retriever.from_documents(doc_objects)
    bm25_retriever.k = 10
    add_log("✅ Hybrid retriever (Dense + BM25) configured")

    # 8. Load Cross-Encoder Reranker (runs locally, small model ~80MB)
    try:
        add_log("Loading cross-encoder reranker...")
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        add_log("✅ Reranker loaded")
    except Exception as e:
        add_log(f"⚠️ Reranker failed to load: {e}. Using retriever scores only.", "WARN")
        cross_encoder = None
    
    # 5. Initialize LLM based on selected provider
    add_log(f"Initializing LLM ({MODEL_PROVIDER})...")
    if MODEL_PROVIDER == "liara":
        llm = ChatOpenAI(
            base_url=os.getenv("LIARA_BASE_URL", "https://api.liara.ir/v1"),
            api_key=LIARA_API_KEY,
            model=MODEL_NAME,
            temperature=0.1,
            max_tokens=4000
        )
    elif MODEL_PROVIDER == "google":
        llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL_NAME,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.1,
            max_output_tokens=4000
        )
    elif MODEL_PROVIDER == "gapgpt":
        add_log(f"Using GapGPT LLM at {GAPGPT_BASE_URL} with model {GAPGPT_MODEL_NAME}")
        llm = ChatOpenAI(
            base_url=GAPGPT_BASE_URL,
            api_key=GAPGPT_API_KEY,
            model=GAPGPT_MODEL_NAME,
            temperature=0.1,
            max_tokens=4000
        )
    elif MODEL_PROVIDER == "openrouter":
        add_log(f"Using OpenRouter LLM with model {OPENROUTER_MODEL}")
        llm = ChatOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=OPENROUTER_API_KEY,
            model=OPENROUTER_MODEL,
            temperature=0.1,
            max_tokens=4000
        )
    else:  # Default to Local LLM
        add_log(f"Using Local LLM at {LOCAL_LLM_URL} with model {LOCAL_LLM_MODEL}")
        llm = ChatOpenAI(
            base_url=LOCAL_LLM_URL,
            api_key="no-key-required",
            model=LOCAL_LLM_MODEL,
            temperature=0.1,
            max_tokens=4000
        )
    
    # 6. Initialize Gemini Client for Live API
    if GOOGLE_API_KEY:
        gemini_client = genai.Client(api_key=GOOGLE_API_KEY, http_options={"api_version": "v1alpha"})
        add_log("Gemini Client initialized for Live API")

    add_log("✅ Server is ready!")


def rerank_documents(query: str, docs: list, top_k: int = 5) -> list:
    """Rerank documents using cross-encoder. Falls back to original order."""
    if not cross_encoder or not docs:
        return docs[:top_k]
    pairs = [(query, doc.page_content) for doc in docs]
    scores = cross_encoder.predict(pairs)
    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k]]


async def expand_query(question: str, llm_instance) -> list[str]:
    """Generate multiple query variations using LLM for better recall."""
    try:
        expansion_prompt = ChatPromptTemplate.from_messages([
            ("system", """شما یک متخصص در تولید پرس‌وجوهای جستجو هستید.
            برای سوال داده شده، ۳ نسخه مختلف از همان سوال بنویسید که با کلمات مختلف بیان شده باشند.
            هدف پوشش بیشتر اسناد مرتبط است.
            فقط ۳ سوال بنویسید، هر سوال در یک خط جداگانه، بدون شماره‌گذاری یا توضیح اضافه."""),
            ("human", "{question}")
        ])
        chain = expansion_prompt | llm_instance | StrOutputParser()
        result = await chain.ainvoke({"question": question})
        variants = [q.strip() for q in result.strip().split("\n") if q.strip()]
        return [question] + variants[:3]
    except Exception:
        return [question]


# ============================================ 
# FASTAPI APP SETUP
# ============================================ 
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    initialize_components()
    yield
    print("\n👋 Shutting down server...")


app = FastAPI(
    title="Mehr Plus RAG Chatbot API",
    description="Intelligent support chatbot for Mehr Plus accounting software",
    version="1.0.0",
    lifespan=lifespan
)

# CORS Middleware - Allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================ 
# API ENDPOINTS
# ============================================ 
@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "online",
        "service": "Mehr Plus RAG Chatbot",
        "version": "1.0.0",
        "endpoints": {
            "chat": "POST /chat",
            "health": "GET /health"
        }
    }


@app.get("/health")
async def health_check():
    """Detailed health check."""
    global vectorstore, MODEL_PROVIDER, MODEL_NAME
    try:
        count = vectorstore._collection.count() if vectorstore else 0
        if MODEL_PROVIDER == "liara":
            llm_info = f"liara/{MODEL_NAME}"
        elif MODEL_PROVIDER == "google":
            llm_info = f"google/{GEMINI_MODEL_NAME}"
        elif MODEL_PROVIDER == "gapgpt":
            llm_info = f"gapgpt/{GAPGPT_MODEL_NAME}"
        elif MODEL_PROVIDER == "openrouter":
            llm_info = f"openrouter/{OPENROUTER_MODEL}"
        else:
            llm_info = f"local/{LOCAL_LLM_MODEL}"

        return {
            "status": "healthy",
            "database": "connected",
            "vectors_count": count,
            "llm": llm_info
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint (Text/RAG).
    """
    global retriever, llm, MODEL_PROVIDER, LIARA_API_KEY

    try:
        question = request.question.strip()

        if not question:
            raise HTTPException(status_code=400, detail="سوال نمی‌تواند خالی باشد.")

        # Determine which API provider to use
        selected_provider = request.api_provider or MODEL_PROVIDER

        # Select LLM
        if selected_provider != MODEL_PROVIDER:
            print(f"🔄 Switching to {selected_provider} provider...")
            if selected_provider == "liara":
                current_llm = ChatOpenAI(
                    base_url=os.getenv("LIARA_BASE_URL", "https://api.liara.ir/v1"),
                    api_key=LIARA_API_KEY,
                    model=MODEL_NAME,
                    temperature=0.1,
                    max_tokens=4000
                )
            elif selected_provider == "google":
                current_llm = ChatGoogleGenerativeAI(
                    model=GEMINI_MODEL_NAME,
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0.1,
                    max_output_tokens=4000
                )
            elif selected_provider == "gapgpt":
                current_llm = ChatOpenAI(
                    base_url=GAPGPT_BASE_URL,
                    api_key=GAPGPT_API_KEY,
                    model=GAPGPT_MODEL_NAME,
                    temperature=0.1,
                    max_tokens=4000
                )
            elif selected_provider == "openrouter":
                current_llm = ChatOpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=OPENROUTER_API_KEY,
                    model=OPENROUTER_MODEL,
                    temperature=0.1,
                    max_tokens=4000
                )
            else: # local
                current_llm = ChatOpenAI(
                    base_url=LOCAL_LLM_URL,
                    api_key="no-key-required",
                    model=LOCAL_LLM_MODEL,
                    temperature=0.1,
                    max_tokens=4000
                )
        else:
            current_llm = llm

        print(f"\n📩 Received question: {question[:50]}...")

        # 1. Parse Chat History
        chat_history = []
        for msg in request.history:
            if msg.get("role") == "user":
                chat_history.append(HumanMessage(content=msg.get("content", "")))
            elif msg.get("role") == "bot":
                chat_history.append(AIMessage(content=msg.get("content", "")))

        # 2. Contextualize Question (History-Aware Retrieval)
        final_question = question
        if chat_history:
            print("   ↻ Reformulating question based on history...")
            contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{question}"),
                ]
            )
            contextualize_q_chain = contextualize_q_prompt | current_llm | StrOutputParser()
            final_question = contextualize_q_chain.invoke(
                {"chat_history": chat_history, "question": question}
            )
            print(f"   ✓ Reformulated: {final_question}")

        # 3. Retrieve Documents (Hybrid Search + Query Expansion + Reranking)
        # 3a. Query Expansion: generate multiple query variants
        query_variants = await expand_query(final_question, current_llm)
        add_log(f"🔍 Query expanded to {len(query_variants)} variants")

        # 3b. Hybrid retrieval for each variant (Dense + BM25 merged)
        seen_ids = set()
        all_docs = []
        for variant in query_variants:
            # Dense retrieval
            dense_docs = await retriever.ainvoke(variant)
            # Sparse BM25 retrieval
            sparse_docs = bm25_retriever.invoke(variant) if bm25_retriever else []
            for doc in dense_docs + sparse_docs:
                doc_id = hash(doc.page_content)
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_docs.append(doc)

        # 3c. Rerank and keep best 5
        relevant_docs = rerank_documents(final_question, all_docs, top_k=5)
        add_log(f"📄 Retrieved {len(all_docs)} docs → reranked to {len(relevant_docs)}")
        context_text = format_documents(relevant_docs)
        # 4. Generate Answer
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{question}"),
            ]
        )
        
        rag_chain = qa_prompt | current_llm | StrOutputParser()

        answer = rag_chain.invoke({
            "context": context_text,
            "chat_history": chat_history,
            "question": question
        })

        # Extract source information
        sources = []
        for doc in relevant_docs:
            page_num = doc.metadata.get("page", 0) + 1
            preview = doc.page_content[:150].replace("\n", " ").strip()
            sources.append(SourceDocument(page=page_num, preview=preview + "..."))

        print(f"✅ Response generated ({len(answer)} chars) with {selected_provider}")
        
        msg_id = str(uuid.uuid4())
        
        # Log to admin panel history
        log_chat(question, answer, msg_id)

        return ChatResponse(
            id=msg_id,
            answer=answer,
            sources=sources
        )

    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"خطا در پردازش درخواست: {str(e)}"
        )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint.
    """
    global retriever, llm, MODEL_PROVIDER, LIARA_API_KEY, GOOGLE_API_KEY

    try:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="سوال نمی‌تواند خالی باشد.")

        # Determine API provider
        selected_provider = request.api_provider or MODEL_PROVIDER

        # Select LLM
        if selected_provider == "liara":
             if not LIARA_API_KEY: raise HTTPException(status_code=500, detail="LIARA_API_KEY missing")
             current_llm = ChatOpenAI(
                base_url=os.getenv("LIARA_BASE_URL", "https://api.liara.ir/v1"),
                api_key=LIARA_API_KEY,
                model=MODEL_NAME,
                temperature=0.1,
                max_tokens=4000
            )
        elif selected_provider == "google":
             if not GOOGLE_API_KEY: raise HTTPException(status_code=500, detail="GOOGLE_API_KEY missing")
             current_llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL_NAME,
                google_api_key=GOOGLE_API_KEY,
                temperature=0.1,
                max_output_tokens=4000
            )
        elif selected_provider == "gapgpt":
             if not GAPGPT_API_KEY: raise HTTPException(status_code=500, detail="GAPGPT_API_KEY missing")
             current_llm = ChatOpenAI(
                base_url=GAPGPT_BASE_URL,
                api_key=GAPGPT_API_KEY,
                model=GAPGPT_MODEL_NAME,
                temperature=0.1,
                max_tokens=4000
            )
        elif selected_provider == "openrouter":
             if not OPENROUTER_API_KEY: raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY missing")
             current_llm = ChatOpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=OPENROUTER_API_KEY,
                model=OPENROUTER_MODEL,
                temperature=0.1,
                max_tokens=4000
            )
        elif selected_provider == "local":
             current_llm = ChatOpenAI(
                base_url=LOCAL_LLM_URL,
                api_key="no-key-required",
                model=LOCAL_LLM_MODEL,
                temperature=0.1,
                max_tokens=4000
            )
        else: # Default fallback to global
             current_llm = llm


        # 1. Parse Chat History
        chat_history = []
        for msg in request.history:
            if msg.get("role") == "user":
                chat_history.append(HumanMessage(content=msg.get("content", "")))
            elif msg.get("role") == "bot":
                chat_history.append(AIMessage(content=msg.get("content", "")))

        # 2. Contextualize Question
        final_question = question
        if chat_history:
            contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", CONTEXTUALIZE_Q_SYSTEM_PROMPT),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{question}"),
                ]
            )
            contextualize_q_chain = contextualize_q_prompt | current_llm | StrOutputParser()
            final_question = await contextualize_q_chain.ainvoke(
                {"chat_history": chat_history, "question": question}
            )

        # 3. Retrieve Documents (Hybrid Search + Query Expansion + Reranking)
        # 3a. Query Expansion
        query_variants = await expand_query(final_question, current_llm)

        # 3b. Hybrid retrieval for each variant (Dense + BM25 merged)
        seen_ids = set()
        all_docs = []
        for variant in query_variants:
            dense_docs = await retriever.ainvoke(variant)
            sparse_docs = bm25_retriever.invoke(variant) if bm25_retriever else []
            for doc in dense_docs + sparse_docs:
                doc_id = hash(doc.page_content)
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_docs.append(doc)

        # 3c. Rerank and keep best 5
        relevant_docs = rerank_documents(final_question, all_docs, top_k=5)
        context_text = format_documents(relevant_docs)

        # 4. Generate Answer Stream
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder("chat_history"),
                ("human", "{question}"),
            ]
        )
        
        rag_chain = qa_prompt | current_llm | StrOutputParser()

        # Generate unique ID for this message
        msg_id = str(uuid.uuid4())

        async def event_generator():
            yield f"data: {json.dumps({'type': 'id', 'content': msg_id})}\n\n"

            full_answer = ""
            async for chunk in rag_chain.astream({
                "context": context_text,
                "chat_history": chat_history,
                "question": question
            }):
                full_answer += chunk
                yield f"data: {json.dumps({'type': 'chunk', 'content': chunk})}\n\n"

            # Log to database
            log_chat(question, full_answer, msg_id)

            # Send sources at the end
            sources_data = []
            for doc in relevant_docs:
                page_num = doc.metadata.get("page", 0) + 1
                preview = doc.page_content[:150].replace("\n", " ").strip()
                sources_data.append({"page": page_num, "preview": preview + "..."})
            
            yield f"data: {json.dumps({'type': 'sources', 'content': sources_data})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    except Exception as e:
        print(f"❌ Error in stream: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """
    Log user feedback (like/dislike).
    """
    try:
        database.update_feedback(request.message_id, request.rating)
        add_log(f"👍 Feedback received for {request.message_id}: {request.rating}")
        return {"status": "success", "message": "Feedback recorded"}
        
    except Exception as e:
        add_log(f"❌ Error recording feedback: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail="Could not record feedback")


@app.post("/tts")
async def text_to_speech(body: dict):
    """
    Convert Persian text to MP3 audio using gTTS and stream back.
    """
    text = body.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")

    # ---- Clean text for natural Persian speech ----
    clean_text = text

    # 1. Remove source annotation lines
    clean_text = re.sub(r'[✅⚠️\u2705\u26a0\ufe0f].*?(منبع|source)[^\n]*', '', clean_text, flags=re.IGNORECASE)

    # 2. Remove numbered list prefixes like "1.", "2." or "۱." so the numbers aren't spoken
    clean_text = re.sub(r'(?m)^\s*[\d۰-۹]+[\.\-\)]\s*', '', clean_text)

    # 3. Remove bullet points and dashes used as list markers
    clean_text = re.sub(r'(?m)^\s*[-•*]\s+', '', clean_text)

    # 4. Remove keyboard shortcut labels like F1–F12 (spoken as English letters/numbers)
    clean_text = re.sub(r'\bF\d{1,2}\b', '', clean_text, flags=re.IGNORECASE)

    # 5. Remove markdown symbols (bold, italic, headers, code, links, etc.)
    clean_text = re.sub(r'[*#_`~>\[\]()\u2705\u26a0\ufe0f]+', ' ', clean_text)

    # 6. Collapse whitespace / empty lines
    clean_text = re.sub(r'\n{2,}', '\n', clean_text)
    clean_text = re.sub(r'[ \t]+', ' ', clean_text)
    clean_text = clean_text.strip()

    # 7. Limit length
    clean_text = clean_text[:2000]

    try:
        communicate = edge_tts.Communicate(clean_text, voice="fa-IR-FaridNeural")
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        buf.seek(0)
        add_log(f"🔊 TTS generated ({len(clean_text)} chars) via edge-tts")
        return StreamingResponse(buf, media_type="audio/mpeg",
                                 headers={"Cache-Control": "no-cache"})
    except Exception as e:
        add_log(f"❌ TTS error: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {str(e)}")

@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Transcribe audio using GapGPT whisper-1 model.
    """
    if not GAPGPT_API_KEY:
        raise HTTPException(status_code=500, detail="GAPGPT_API_KEY is not configured.")

    try:
        # Read file
        audio_bytes = await file.read()
        
        # Determine format
        filename = file.filename if file.filename else "voice.webm"
        
        import tempfile
        # Save to temporary file in the system's temp directory
        temp_filename = os.path.join(tempfile.gettempdir(), f"temp_{os.urandom(8).hex()}_{filename}")
        with open(temp_filename, "wb") as f:
            f.write(audio_bytes)
            
        try:
            # Send to GapGPT Audio Transcriptions API
            headers = {
                "Authorization": f"Bearer {GAPGPT_API_KEY}"
            }
            
            # Using httpx to make a multipart/form-data request
            async with httpx.AsyncClient() as client:
                with open(temp_filename, "rb") as audio_file:
                    files = {"file": (filename, audio_file, file.content_type)}
                    data = {"model": GAPGPT_VOICE_MODEL}
                    
                    response = await client.post(
                        f"{GAPGPT_BASE_URL.rstrip('/')}/audio/transcriptions",
                        headers=headers,
                        data=data,
                        files=files,
                        timeout=60.0
                    )
            
            if response.status_code != 200:
                add_log(f"GapGPT Transcribe Error: {response.text}", "ERROR")
                raise HTTPException(status_code=500, detail="Error communicating with GapGPT transcription service.")
                
            resp_data = response.json()
            transcript = resp_data.get("text", "").strip()
            
            add_log(f"🎤 Audio transcribed successfully via GapGPT ({len(transcript)} chars)")
            return {"text": transcript}
            
        finally:
            # Always clean up temp file
            if os.path.exists(temp_filename):
                os.remove(temp_filename)

    except Exception as e:
        add_log(f"❌ Transcription error: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/login")
async def login(request: LoginRequest):
    """
    Simple login endpoint for Admin Panel.
    """
    valid_users = ["admin", "admin@mehr.plus"]
    valid_pass = "admin123"

    if request.username in valid_users and request.password == valid_pass:
        return {
            "status": "success",
            "token": f"token-{uuid.uuid4()}",
            "user": {
                "name": "ادمین سیستم",
                "email": "admin@mehr.plus",
                "role": "Super Admin"
            }
        }
    
    raise HTTPException(status_code=401, detail="نام کاربری یا رمز عبور اشتباه است")


# ============================================ 
# ADMIN ENDPOINTS
# ============================================ 
@app.get("/api/history")
async def get_chat_history():
    """Get recent chat history for analytics."""
    try:
        return database.get_all_chats()
    except Exception as e:
        add_log(f"Error fetching history: {e}", "ERROR")
        return []

@app.delete("/api/history/{msg_id}")
async def delete_chat_history(msg_id: str):
    """Delete a specific chat record from history."""
    try:
        database.delete_chat_record(msg_id)
        add_log(f"🗑️ Chat record deleted: {msg_id}")
        return {"status": "success", "message": "Chat record deleted"}
    except Exception as e:
        add_log(f"Error deleting chat record: {e}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats", response_model=SystemStats)
async def get_system_stats():
    """
    Get real-time system resource usage.
    """
    try:
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        
        boot_time = datetime.fromtimestamp(psutil.boot_time())
        uptime_delta = datetime.now() - boot_time
        days, seconds = uptime_delta.days, uptime_delta.seconds
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        uptime_str = f"{days}d {hours}h {minutes}m"

        db_stats = database.get_dashboard_stats()

        docs_dir = "./docs"
        if os.path.exists(docs_dir):
            doc_count = len([f for f in os.listdir(docs_dir) if f.endswith(".pdf")])
        else:
            doc_count = 0
        
        v_count = vectorstore._collection.count() if vectorstore else 0

        return SystemStats(
            cpu_usage=cpu,
            ram_usage=mem.percent,
            ram_total=f"{mem.total / (1024**3):.1f}GB",
            ram_used=f"{mem.used / (1024**3):.1f}GB",
            uptime=uptime_str,
            daily_requests=db_stats.get("daily_requests", {}),
            feedback_summary=db_stats.get("feedback_summary", {}),
            document_count=doc_count,
            vector_count=v_count,
            avg_response_time=1.2
        )
    except Exception as e:
        print(f"❌ Error fetching stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch system stats")


@app.get("/api/logs")
async def get_logs():
    """Fetch recent system logs."""
    return system_logs


@app.post("/api/ingest")
async def trigger_ingestion(request: Optional[IngestRequest] = None, background_tasks: BackgroundTasks = BackgroundTasks()):
    """Trigger the ingestion process in the background."""
    target_file = request.filename if request else None

    if target_file:
        database.update_file_status(target_file, "Processing")

    def run_ingestion():
        import ingest
        importlib.reload(ingest)
        try:
            if target_file:
                database.update_file_status(target_file, "Processing")
                
            ingest.main(log_callback=add_log, target_file=target_file)
            
            initialize_components()
            
            if target_file:
                database.update_file_status(target_file, "Ready")
                
        except Exception as e:
            add_log(f"❌ Ingestion failed: {str(e)}", "ERROR")
            if target_file:
                database.update_file_status(target_file, "Error", str(e))

    background_tasks.add_task(run_ingestion)
    msg = f"Ingestion started for '{target_file}'" if target_file else "Bulk ingestion started"
    return {"status": "success", "message": msg}


@app.get("/api/files")
async def list_files():
    """List all PDF files in docs/ and their status."""
    files_info = []
    docs_dir = "./docs"
    try:
        if not os.path.exists(docs_dir):
            os.makedirs(docs_dir)

        for file in os.listdir(docs_dir):
            if file.endswith(".pdf"):
                path = Path(os.path.join(docs_dir, file))
                size_mb = path.stat().st_size / (1024 * 1024)
                mod_time = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
                
                db_record = database.get_file_status(file)
                if db_record:
                    status = db_record["status"]
                    error = db_record["error"]
                else:
                    status = "Ready" if os.path.exists(CHROMA_PATH) else "New"
                    database.update_file_status(file, status)
                
                file_id = base64.urlsafe_b64encode(file.encode()).decode()

                files_info.append({
                    "id": file_id,
                    "name": file,
                    "status": status,
                    "date": mod_time,
                    "size": f"{size_mb:.1f} MB",
                    "error": error if db_record else None
                })
        return files_info
    except Exception as e:
        add_log(f"Error listing files: {e}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a new PDF file to the docs/ directory."""
    try:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")

        docs_dir = "./docs"
        if not os.path.exists(docs_dir):
            os.makedirs(docs_dir)

        file_path = f"{docs_dir}/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        add_log(f"📥 File uploaded: {file.filename}")
        return {"status": "success", "message": f"File '{file.filename}' uploaded. Please run ingestion to index."}

    except Exception as e:
        add_log(f"Upload error: {e}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/files/{file_id}")
async def delete_file(file_id: str):
    """Delete a PDF file from the docs/ directory."""
    try:
        docs_dir = "./docs"
        if not os.path.exists(docs_dir):
             raise HTTPException(status_code=404, detail="Docs directory not found")

        try:
            target_file = base64.urlsafe_b64decode(file_id).decode()
        except:
             target_file = None
             for file in os.listdir(docs_dir):
                 if str(abs(hash(file))) == file_id:
                     target_file = file
                     break
             if not target_file:
                  target_file = file_id 

        if target_file and (os.path.exists(os.path.join(docs_dir, target_file)) or database.get_file_status(target_file)):
            file_path = os.path.join(docs_dir, target_file)
            
            if os.path.exists(file_path):
                os.remove(file_path)
            
            database.delete_file_record(target_file)
            
            add_log(f"🗑️ File deleted: {target_file}")
            return {"status": "success", "message": f"File '{target_file}' deleted successfully."}
        
        raise HTTPException(status_code=404, detail="File not found")

    except Exception as e:
        add_log(f"Delete error: {e}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/settings")
async def get_settings():
    """
    Get current configuration.
    """
    return {
        "provider": os.getenv("MODEL_PROVIDER", "gapgpt"),
        "api_key": "********************",
        "base_url": os.getenv("LIARA_BASE_URL", ""),
        "local_url": LOCAL_LLM_URL,
        "local_model": LOCAL_LLM_MODEL,
        "openrouter_model": OPENROUTER_MODEL,
        "chroma_url": "http://localhost:8000",
        "system_prompt": SYSTEM_PROMPT
    }


@app.post("/api/settings")
async def update_settings(settings: Settings):
    """
    Update configuration (in-memory).
    """
    global MODEL_PROVIDER, LIARA_API_KEY, GOOGLE_API_KEY, GAPGPT_API_KEY, OPENROUTER_API_KEY, SYSTEM_PROMPT, LOCAL_LLM_URL, LOCAL_LLM_MODEL, OPENROUTER_MODEL

    if settings.provider:
        MODEL_PROVIDER = settings.provider
    
    if settings.api_key and settings.api_key != "********************":
        if settings.provider == "liara":
            LIARA_API_KEY = settings.api_key
        elif settings.provider == "google":
            GOOGLE_API_KEY = settings.api_key
        elif settings.provider == "gapgpt":
            GAPGPT_API_KEY = settings.api_key
        elif settings.provider == "openrouter":
            OPENROUTER_API_KEY = settings.api_key

    if settings.base_url and settings.provider == "liara":
        os.environ["LIARA_BASE_URL"] = settings.base_url
        
    if settings.local_url:
        LOCAL_LLM_URL = settings.local_url
    
    if settings.local_model:
        LOCAL_LLM_MODEL = settings.local_model
        
    if settings.openrouter_model:
        OPENROUTER_MODEL = settings.openrouter_model
        
    if settings.system_prompt:
        SYSTEM_PROMPT = settings.system_prompt

    print(f"⚙️ Settings updated: Provider={MODEL_PROVIDER}")
    return {"status": "success", "message": "Settings updated successfully"}


# ============================================ 
# WEBSOCKET - GEMINI LIVE
# ============================================ 
@app.websocket("/ws/google-live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🔌 WebSocket connected")

    if not gemini_client:
        await websocket.close(code=1000, reason="Gemini Client not initialized")
        return

    tool_config = [retrieve_documents]
    config = {
        "tools": tool_config,
        "response_modalities": ["AUDIO"],
        "system_instruction": GEMINI_LIVE_SYSTEM_INSTRUCTION
    }

    try:
        async with gemini_client.aio.live.connect(
            model=GEMINI_LIVE_MODEL,
            config=config
        ) as session:
            print(f"🎙️ Gemini Live Session Started: {GEMINI_LIVE_MODEL}")
            
            async def send_to_gemini():
                try:
                    while True:
                        data = await websocket.receive_json()
                        if "audio" in data:
                            await session.send(
                                input={"data": data["audio"], "mime_type": "audio/pcm;rate=16000"}, 
                                end_of_turn=False
                            )
                        elif "text" in data:
                            await session.send(input=data["text"], end_of_turn=True)

                except WebSocketDisconnect:
                    print("🔌 Client disconnected")
                except Exception as e:
                    print(f"❌ Error sending to Gemini: {e}")

            async def receive_from_gemini():
                try:
                    async for response in session.receive():
                        server_content = response.server_content
                        if server_content and server_content.model_turn:
                             for part in server_content.model_turn.parts:
                                 if part.inline_data:
                                     b64_data = base64.b64encode(part.inline_data.data).decode("utf-8")
                                     await websocket.send_json({"audio": b64_data})
                                 if part.text:
                                     await websocket.send_json({"text": part.text})
                        
                except Exception as e:
                    print(f"❌ Error receiving from Gemini: {e}")

            await asyncio.gather(send_to_gemini(), receive_from_gemini())

    except Exception as e:
        print(f"❌ Gemini Live Error: {e}")
        await websocket.close(code=1011, reason=str(e)[:100])


# ============================================ 
# RUN SERVER
# ============================================ 
if __name__ == "__main__":
    import uvicorn
    
    print("\n🌐 Starting server at http://localhost:8000")
    print("📖 API docs available at http://localhost:8000/docs\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
