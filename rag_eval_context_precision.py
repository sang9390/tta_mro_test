# naive_rag_14_stream_ttft.py
# -*- coding: utf-8 -*-
"""
열차 정비 도메인 RAG
- ⏱️ 스트리밍 고정(on) + TTFT(think 제외), Retrieval, TextGen, (think on) Think Total 측정
- 🧠 Qwen3(sglang) 공식 스위치 적용: enable_thinking / separate_reasoning
- 🧹 think=off 시 reasoning 토큰(<think>..</think>) 저장/표시 금지
- 🔁 think augment: off,on 두 모드 지원
- 📏 성능 측정: Context Precision / Context Recall 만 유지 (Relevancy, Faithfulness 제거)
"""

import os
import sys
import re
import json
import time
import tempfile
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

os.environ.setdefault("PYTHONUNBUFFERED", "1")
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# LlamaIndex core
from llama_index.core import (
    Document,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.schema import TextNode

# 청킹
from llama_index.core.node_parser import MarkdownNodeParser
try:
    from llama_index.core.node_parser import SemanticSplitterNodeParser
    HAS_SEMANTIC_SPLITTER = True
except Exception:
    HAS_SEMANTIC_SPLITTER = False

# 검색 후처리
from llama_index.core.postprocessor import LongContextReorder, SimilarityPostprocessor
HAS_SENT_WINDOW = False
SentenceWindowNodePostprocessor = None
try:
    from llama_index.core.postprocessor import SentenceWindowNodePostprocessor as _S1
    SentenceWindowNodePostprocessor = _S1
    HAS_SENT_WINDOW = True
except Exception:
    try:
        from llama_index.postprocessor import SentenceWindowNodePostprocessor as _S2
        SentenceWindowNodePostprocessor = _S2
        HAS_SENT_WINDOW = True
    except Exception:
        HAS_SENT_WINDOW = False

# 하이브리드 검색
HAS_BM25 = True
try:
    from llama_index.core.retrievers import BM25Retriever
except Exception:
    HAS_BM25 = False
from llama_index.core.retrievers import QueryFusionRetriever

# OpenAI-Like LLM/Embedding
from llama_index.llms.openai_like import OpenAILike as LLMOpenAILike
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

# (선택) Google GenAI LLM/Embedding (judge)
_HAS_GOOGLE_LLM = True
try:
    from llama_index.llms.google_genai import GoogleGenAI
except Exception:
    _HAS_GOOGLE_LLM = False

_HAS_GOOGLE_EMB = True
try:
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
except Exception:
    _HAS_GOOGLE_EMB = False

# ⚠️ 제거됨: Relevancy/Faithfulness Evaluators
# from llama_index.core.evaluation import AnswerRelevancyEvaluator, FaithfulnessEvaluator

# FAISS
import faiss
from llama_index.vector_stores.faiss import FaissVectorStore

# Pretty console
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeRemainingColumn, TimeElapsedColumn, MofNCompleteColumn
from rich.panel import Panel
from rich import box
from rich.traceback import install as rich_traceback_install
rich_traceback_install(show_locals=False, width=120)

# ---------------------------------------------
# 설정
# ---------------------------------------------
@dataclass
class RAGConfig:
    # 데이터
    md_dir: str
    qa_json_path: str

    # 생성 LLM (OpenAI-Like)
    generator_provider: str = "sglang"  # "sglang" | "google_genai"
    sglang_llm_base_url: str = "http://localhost:30000/v1"
    sglang_llm_api_key: str = ""
    llm_model: str = "Qwen/Qwen3-8B-Instruct"
    gen_timeout_sec: float = 600.0
    gen_num_ctx: int = 8192
    max_output_tokens: int = 600
    gen_temperature: float = 0.2
    is_chat_model: bool = True

    # ✅ Qwen3 think augment 제어 (항상 스트리밍)
    think_augments: List[str] = field(default_factory=lambda: ["off", "on"])
    separate_reasoning: bool = True  # think=on에서 reasoning/content 분리 스트림
    streaming: bool = True           # 고정 True

    # 인덱싱/검색 임베딩
    embed_provider: str = "sglang"
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    sglang_embed_base_url: str = "http://localhost:30001/v1"
    sglang_embed_api_key: str = ""
    embed_batch_size: int = 8
    embed_input_token_limit: int = 8192  # 인덱싱용 노드 1개 토큰 상한(근사)

    # 평가(심판) — LLM은 더 이상 사용하지 않지만 남겨둠 (임베딩은 CP/CR에 사용)
    judge_provider: str = "google_genai"  # "sglang" | "google_genai"
    judge_model: str = "gemini-1.5-pro"
    judge_embed_provider: str = "google_genai"
    judge_embed_model: str = "gemini-embedding-001"
    eval_embed_token_limit: int = 32000

    google_api_key: str = ""  # 환경변수 GOOGLE_API_KEY 가능

    # 검색 파라미터
    similarity_top_k: int = 5
    bm25_top_k: int = 8
    similarity_cutoff: Optional[float] = None

    # 컨텍스트/평가
    sim_threshold: float = 0.7 # org 0.75
    use_korean: bool = True

    # 폴백
    fallback_top_k: int = 3
    fallback_ctx_chars: int = 1200

    # 출력/런 폴더
    out_dir_base: str = "runs_rag"
    run_dir: Optional[str] = None
    out_csv: str = "rag_eval_results.csv"
    answers_jsonl_path: str = "rag_answers_stream.jsonl"
    answers_state_json_path: str = "rag_answers_state.json"

    # 인덱스 재사용
    faiss_save_dir: Optional[str] = None
    faiss_load_dir: Optional[str] = None

    # 청킹
    md_keep_codeblocks: bool = True
    semantic_split_all: bool = True
    semantic_target_chars: int = 1200
    semantic_breakpoint_percentile: int = 95
    max_node_chars: int = 2800

    # 프롬프트 컨텍스트 제한
    ctx_chars_per_node: int = 900
    ctx_max_total_chars: int = 6000

    # 보조 저장
    vector_store_dir: Optional[str] = None
    nodes_jsonl: str = "nodes.jsonl"

    # 모드
    eval_only_json: Optional[str] = None


# ---------------------------------------------
# Console/IO
# ---------------------------------------------
def make_console() -> Console:
    return Console(force_terminal=True, force_interactive=True, log_time=True, width=120)

def make_progress(console: Console) -> Progress:
    return Progress(
        SpinnerColumn(), TextColumn("[bold]{task.description}[/]"), BarColumn(),
        MofNCompleteColumn(), TextColumn("•"), TimeElapsedColumn(),
        TextColumn("ETA"), TimeRemainingColumn(), transient=False,
        refresh_per_second=12, console=console,
    )

def log(console: Console, msg: str):
    console.log(msg)
    try: console.file.flush()
    except Exception: pass

def append_jsonl(path: str, obj: Dict[str, Any]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())

def write_json_atomic(path: str, obj_list: List[Dict[str, Any]]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    dirp = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", dir=dirp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj_list, f, ensure_ascii=False, indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try: os.unlink(tmp_path)
        except Exception: pass
        raise

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def sanitize_for_path(name: str) -> str:
    return ((name or "").replace("/", "_").replace("\\", "_").replace(":", "_").replace(" ", ""))

def create_run_dir(cfg: RAGConfig) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    llm_name = sanitize_for_path(cfg.llm_model)
    emb_name = sanitize_for_path(f"{cfg.embed_provider}-{cfg.embed_model}")
    judge_name = sanitize_for_path(f"{cfg.judge_provider}-{cfg.judge_model}")
    jemb_name = sanitize_for_path(f"{cfg.judge_embed_provider}-{cfg.judge_embed_model}")
    run_dir_name = f"{ts}__llm={llm_name}__emb={emb_name}__judge={judge_name}__jemb={jemb_name}"
    base = Path(cfg.out_dir_base).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    run_dir = base / run_dir_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return str(run_dir)

def bind_output_paths_to_run_dir(cfg: RAGConfig):
    assert cfg.run_dir
    cfg.out_csv = str(Path(cfg.run_dir) / cfg.out_csv)
    cfg.answers_jsonl_path = str(Path(cfg.run_dir) / cfg.answers_jsonl_path)
    cfg.answers_state_json_path = str(Path(cfg.run_dir) / cfg.answers_state_json_path)
    cfg.vector_store_dir = cfg.vector_store_dir or str(Path(cfg.run_dir) / "vector_store")
    manifest = {
        "created_at_local": datetime.now().isoformat(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {
            "generator": {
                "provider": cfg.generator_provider, "model": cfg.llm_model,
                "timeout_sec": cfg.gen_timeout_sec, "num_ctx": cfg.gen_num_ctx,
                "max_output_tokens": cfg.max_output_tokens, "temperature": cfg.gen_temperature,
                "api_base": cfg.sglang_llm_base_url,
                "think_augments": cfg.think_augments,
                "separate_reasoning": cfg.separate_reasoning,
                "streaming": True,
            },
            "index_embed": {
                "provider": cfg.embed_provider, "model": cfg.embed_model,
                "api_base": cfg.sglang_embed_base_url, "embed_batch_size": cfg.embed_batch_size,
                "embed_input_token_limit": cfg.embed_input_token_limit,
            },
            "judge_llm": {"provider": cfg.judge_provider, "model": cfg.judge_model},
            "judge_embed": {"provider": cfg.judge_embed_provider, "model": cfg.judge_embed_model,
                            "eval_embed_token_limit": cfg.eval_embed_token_limit},
        },
        "paths": {
            "run_dir": cfg.run_dir,
            "out_csv": cfg.out_csv,
            "answers_jsonl": cfg.answers_jsonl_path,
            "answers_state_json": cfg.answers_state_json_path,
            "vector_store_dir": cfg.vector_store_dir,
            "faiss_save_dir": cfg.faiss_save_dir,
            "faiss_load_dir": cfg.faiss_load_dir,
            "nodes_jsonl": str(Path(cfg.run_dir) / cfg.nodes_jsonl),
        },
        "data": {"md_dir": cfg.md_dir, "qa_json_path": cfg.qa_json_path, "eval_only_json": cfg.eval_only_json},
        "params": {"similarity_top_k": cfg.similarity_top_k, "bm25_top_k": cfg.bm25_top_k, "sim_threshold": cfg.sim_threshold},
        "chunking": {
            "semantic_split_all": cfg.semantic_split_all,
            "semantic_target_chars": cfg.semantic_target_chars,
            "semantic_breakpoint_percentile": cfg.semantic_breakpoint_percentile,
            "max_node_chars": cfg.max_node_chars,
        },
    }
    with open(Path(cfg.run_dir) / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

# ---------------------------------------------
# 모델 빌더
# ---------------------------------------------
def _resolve_api_key(explicit_key: Optional[str], env_fallback: str, default: str = "sk-test") -> str:
    return (explicit_key or "").strip() or os.getenv(env_fallback) or default

def _require_google_api_key(explicit_key: Optional[str]) -> str:
    api_key = explicit_key or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Google Generative AI API 키 필요: --google_api_key 또는 환경변수 GOOGLE_API_KEY")
    os.environ["GOOGLE_API_KEY"] = api_key
    return api_key

def build_embed_model(provider: str, model_name: str, google_api_key: Optional[str], embed_base_url: str, embed_api_key: str, embed_batch_size: int):
    provider = (provider or "sglang").lower()
    if provider == "google_genai":
        if not _HAS_GOOGLE_EMB:
            raise ImportError("pip install -U llama-index-embeddings-google-genai google-generativeai")
        _require_google_api_key(google_api_key)
        return GoogleGenAIEmbedding(model_name=model_name)
    return OpenAILikeEmbedding(
        model_name=model_name,
        api_base=embed_base_url,
        api_key=embed_api_key,
        embed_batch_size=max(1, int(embed_batch_size)),
    )

def _build_sglang_llm(cfg: RAGConfig, override_model: Optional[str] = None) -> LLMOpenAILike:
    model = override_model or cfg.llm_model
    api_key = _resolve_api_key(cfg.sglang_llm_api_key, "SGLANG_LLM_API_KEY")
    try:
        return LLMOpenAILike(
            model=model, api_base=cfg.sglang_llm_base_url, api_key=api_key,
            temperature=cfg.gen_temperature, max_tokens=cfg.max_output_tokens,
            timeout=cfg.gen_timeout_sec, is_chat_model=cfg.is_chat_model,
        )
    except TypeError:
        return LLMOpenAILike(
            model=model, api_base=cfg.sglang_llm_base_url, api_key=api_key,
            temperature=cfg.gen_temperature, max_tokens=cfg.max_output_tokens,
            request_timeout=cfg.gen_timeout_sec, is_chat_model=cfg.is_chat_model,
        )

def build_generator_llm(cfg: RAGConfig):
    if (cfg.generator_provider or "sglang").lower() == "google_genai":
        if not _HAS_GOOGLE_LLM:
            raise ImportError("pip install -U llama-index-llms-google-genai google-generativeai")
        _require_google_api_key(cfg.google_api_key)
        try:
            return GoogleGenAI(model=cfg.llm_model, temperature=cfg.gen_temperature, max_output_tokens=cfg.max_output_tokens)
        except TypeError:
            return GoogleGenAI(model=cfg.llm_model, temperature=cfg.gen_temperature)
    return _build_sglang_llm(cfg)

def init_generation_models(cfg: RAGConfig):
    llm = build_generator_llm(cfg)
    emb = build_embed_model(
        cfg.embed_provider, cfg.embed_model, cfg.google_api_key,
        cfg.sglang_embed_base_url, _resolve_api_key(cfg.sglang_embed_api_key, "SGLANG_EMBED_API_KEY"),
        cfg.embed_batch_size,
    )
    Settings.llm = llm
    Settings.embed_model = emb
    return llm, emb

def build_judge_llm(cfg: RAGConfig):
    if (cfg.judge_provider or "google_genai").lower() == "google_genai":
        if not _HAS_GOOGLE_LLM:
            raise ImportError("pip install -U llama-index-llms-google-genai google-generativeai")
        _require_google_api_key(cfg.google_api_key)
        return GoogleGenAI(model=cfg.judge_model)
    tmp = RAGConfig(md_dir=cfg.md_dir, qa_json_path=cfg.qa_json_path, llm_model=cfg.judge_model,
                    sglang_llm_base_url=cfg.sglang_llm_base_url, sglang_llm_api_key=cfg.sglang_llm_api_key)
    return _build_sglang_llm(tmp, override_model=cfg.judge_model)

def build_judge_embedding(cfg: RAGConfig):
    return build_embed_model(
        cfg.judge_embed_provider, cfg.judge_embed_model, cfg.google_api_key,
        cfg.sglang_embed_base_url, _resolve_api_key(cfg.sglang_embed_api_key, "SGLANG_EMBED_API_KEY"),
        cfg.embed_batch_size,
    )

# ---------------------------------------------
# 토큰 근사 & 안전 분할/임베딩
# ---------------------------------------------
_CHAR_PER_TOKEN = 4  # 보수적 근사

def approx_token_count(s: str) -> int:
    if not s: return 0
    return max(1, int(len(s) / _CHAR_PER_TOKEN))

def hard_split_by_token_limit(text: str, token_limit: int, overlap_ratio: float = 0.1) -> List[str]:
    if token_limit <= 0: return [text]
    if approx_token_count(text) <= token_limit:
        return [text]
    max_chars = max(100, int(token_limit * _CHAR_PER_TOKEN * 0.95))
    step = max(1, int(max_chars * (1 - max(0.0, min(0.9, overlap_ratio)))))
    parts = []
    for i in range(0, len(text), step):
        chunk = text[i:i + max_chars]
        if chunk.strip(): parts.append(chunk)
    return parts

def embed_text_safely(text: str, embed_model, token_limit: int) -> np.ndarray:
    parts = hard_split_by_token_limit(text, token_limit)
    vecs: List[np.ndarray] = []
    for p in parts:
        v = embed_model.get_text_embedding(p)
        vecs.append(np.array(v, dtype=np.float32))
    if not vecs:
        v = embed_model.get_text_embedding(" ")
        return np.array(v, dtype=np.float32)
    if len(vecs) == 1:
        return vecs[0]
    return np.mean(np.stack(vecs, axis=0), axis=0)

def embed_batch_safely(texts: List[str], embed_model, token_limit: int) -> np.ndarray:
    embs = [embed_text_safely(t or "", embed_model, token_limit) for t in texts]
    return np.vstack(embs)

# ---------------------------------------------
# 문서 로드/청킹
# ---------------------------------------------
def scan_markdown_files(md_root: str) -> List[Path]:
    root = Path(md_root)
    return sorted([p for p in root.rglob("*.md") if p.is_file()])

def load_documents_with_progress(files: List[Path]) -> List[Document]:
    console = make_console()
    docs: List[Document] = []
    if not files: return docs
    with make_progress(console) as prog:
        t = prog.add_task("문서 로드", total=len(files))
        for fp in files:
            try:
                text = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = fp.read_text(encoding="cp949", errors="ignore")
            meta = {"file_name": fp.name, "file_path": str(fp), "dir": str(fp.parent)}
            docs.append(Document(text=text, metadata=meta))
            prog.update(t, advance=1); prog.refresh()
    log(console, f"[green]로드 완료[/]: {len(docs)} docs")
    return docs

def md_chunk_documents_with_progress(docs: List[Document], cfg: RAGConfig, console: Console) -> List[TextNode]:
    parser = MarkdownNodeParser()
    nodes_all: List[TextNode] = []
    with make_progress(console) as prog:
        t = prog.add_task("Markdown 구조 청킹", total=len(docs))
        for d in docs:
            nodes = parser.get_nodes_from_documents([d])
            if not cfg.md_keep_codeblocks:
                nodes = [n for n in nodes if "```" not in n.get_content()]
            nodes_all.extend(nodes)
            prog.update(t, advance=1); prog.refresh()
    log(console, f"[green]1차 청킹 완료[/]: {len(nodes_all)} nodes")
    return nodes_all

def _textnode(text: str, meta: Dict[str, Any]) -> TextNode:
    return TextNode(text=text, metadata=meta or {})

def semantic_split_all_nodes(nodes_in: List[TextNode], cfg: RAGConfig, console: Console) -> List[TextNode]:
    if not HAS_SEMANTIC_SPLITTER:
        log(console, "[yellow]SemanticSplitter 사용 불가 → 입력 노드 그대로 사용")
        return nodes_in
    splitter = SemanticSplitterNodeParser(
        buffer_size=1,
        breakpoint_percentile_threshold=cfg.semantic_breakpoint_percentile,
        embed_model=Settings.embed_model,
        chunk_size=cfg.semantic_target_chars,
    )
    out_nodes: List[TextNode] = []
    with make_progress(console) as prog:
        t = prog.add_task("의미 청킹(전구간)", total=len(nodes_in))
        for n in nodes_in:
            text, meta = n.get_content(), n.metadata or {}
            if approx_token_count(text) > int(cfg.embed_input_token_limit * 1.5):
                for p in hard_split_by_token_limit(text, cfg.embed_input_token_limit):
                    out_nodes.append(_textnode(p, meta))
            else:
                new_nodes = splitter.get_nodes_from_documents([Document(text=text, metadata=meta)])
                out_nodes.extend(new_nodes)
            prog.update(t, advance=1); prog.refresh()
    log(console, f"[green]2차 의미 청킹 완료[/]: {len(out_nodes)} nodes (from {len(nodes_in)})")
    return out_nodes

def enforce_per_node_token_limit(nodes: List[TextNode], cfg: RAGConfig, console: Console) -> List[TextNode]:
    limit = max(1024, int(cfg.embed_input_token_limit))
    if not nodes or limit <= 0: return nodes
    kept: List[TextNode] = []
    over_cnt = 0
    with make_progress(console) as prog:
        t = prog.add_task("임베딩 입력 토큰 상한 보정(하드)", total=len(nodes))
        for n in nodes:
            text, meta = n.get_content(), n.metadata or {}
            if approx_token_count(text) <= limit:
                kept.append(n)
            else:
                over_cnt += 1
                for p in hard_split_by_token_limit(text, limit):
                    if p.strip(): kept.append(_textnode(p, meta))
            prog.update(t, advance=1); prog.refresh()
    if over_cnt:
        log(console, f"[yellow]임베딩 상한 초과 노드 {over_cnt}개 → 하드 분할 완료[/]")
    return kept

# ---------------------------------------------
# FAISS 인덱스 저장/로드 + nodes.jsonl
# ---------------------------------------------
def save_nodes_jsonl(nodes: List[TextNode], path: str):
    for n in nodes:
        append_jsonl(path, {"text": n.get_content(), "metadata": n.metadata or {}})

def load_nodes_jsonl(path: str) -> List[TextNode]:
    out: List[TextNode] = []
    if not path or not Path(path).exists(): return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            out.append(_textnode(obj.get("text", ""), obj.get("metadata") or {}))
    return out

def _detect_faiss_store_dir(load_dir: str) -> str:
    p = Path(load_dir)
    cand = [p, p / "vector_store"]
    faiss_names = {"faiss.index", "index.faiss", "faiss_store.index"}
    for base in cand:
        if not base.exists(): continue
        files = {x.name for x in base.iterdir() if x.is_file()}
        if files & faiss_names:
            return str(base)
    return str(p)

def build_or_load_index(cfg: RAGConfig, nodes: Optional[List[TextNode]], console: Console) -> Tuple[VectorStoreIndex, List[TextNode]]:
    if cfg.faiss_load_dir:
        load_dir = str(Path(cfg.faiss_load_dir).expanduser().resolve())
        log(console, f"[bold yellow]FAISS 로드 모드[/]: {load_dir}")
        if not Path(load_dir).exists():
            raise ValueError(f"지정한 로드 경로가 없습니다: {load_dir}")

        try:
            faiss_dir = _detect_faiss_store_dir(load_dir)
            vs = FaissVectorStore.from_persist_dir(faiss_dir)
            storage_context = StorageContext.from_defaults(
                persist_dir=load_dir,
                vector_store=vs,
            )
            index = load_index_from_storage(storage_context)
            log(console, f"[green]인덱스 복구[/]: {load_dir} (faiss_dir={faiss_dir})")
        except Exception as e:
            raise RuntimeError(
                f"FAISS 로드 실패: {type(e).__name__}: {e}\n"
                f"- 경로에 FAISS 파일(예: faiss.index)이 있는지 확인하세요.\n"
                f"- 저장 시 사용한 디렉터리를 그대로 --faiss_load_dir로 지정해야 합니다."
            )

        nodes_path = str(Path(load_dir) / "nodes.jsonl")
        bm25_nodes = load_nodes_jsonl(nodes_path)
        if bm25_nodes:
            log(console, f"[green]BM25 노드 복구[/]: {len(bm25_nodes)}개")
        else:
            log(console, "[yellow]nodes.jsonl 없음 → BM25 비활성(벡터 검색만)")
        return index, bm25_nodes

    assert nodes is not None, "nodes is required for building index"
    log(console, "[bold yellow]새 FAISS 인덱스 생성[/]")
    dim = len(Settings.embed_model.get_text_embedding("dimtest"))
    faiss_index = faiss.IndexFlatL2(dim)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=False)

    persist_dir = cfg.faiss_save_dir or cfg.vector_store_dir or str(Path(cfg.run_dir) / "vector_store")
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    storage_context.persist(persist_dir=persist_dir)
    save_nodes_jsonl(nodes, str(Path(persist_dir) / "nodes.jsonl"))
    log(console, f"[green]인덱스 저장[/]: {persist_dir}")
    return index, nodes

# ---------------------------------------------
# Retriever & 후처리
# ---------------------------------------------
def build_retriever(index: VectorStoreIndex, bm25_nodes: Optional[List[TextNode]], cfg: RAGConfig, console: Console):
    vec_retriever = index.as_retriever(similarity_top_k=cfg.similarity_top_k)
    retriever = vec_retriever
    if cfg.bm25_top_k > 0 and HAS_BM25 and (bm25_nodes and len(bm25_nodes) > 0):
        try:
            bm25 = BM25Retriever.from_nodes(bm25_nodes, similarity_top_k=cfg.bm25_top_k)
            retriever = QueryFusionRetriever(
                retrievers=[vec_retriever, bm25],
                num_queries=1,
                similarity_top_k=max(cfg.similarity_top_k, cfg.bm25_top_k),
                mode="reciprocal_rerank",
            )
            log(console, "[green]하이브리드 검색 활성화[/] (Vector + BM25, RRF)")
        except Exception as e:
            log(console, f"[yellow]BM25 초기화 실패 → 벡터만 사용: {e}[/]")
    return retriever

def postprocess_nodes(nodes_with_scores, cfg: RAGConfig, console: Console):
    out = nodes_with_scores
    try:
        out = LongContextReorder().postprocess_nodes(out)
    except Exception as e:
        log(console, f"[yellow]LongContextReorder 스킵: {e}[/]")
    if cfg.similarity_cutoff is not None:
        try:
            out = SimilarityPostprocessor(similarity_cutoff=cfg.similarity_cutoff).postprocess_nodes(out)
        except Exception as e:
            log(console, f"[yellow]SimilarityCutoff 스킵: {e}[/]")
    if HAS_SENT_WINDOW and SentenceWindowNodePostprocessor is not None:
        try:
            out = SentenceWindowNodePostprocessor(window_size=2).postprocess_nodes(out)
        except Exception as e:
            log(console, f"[yellow]SentenceWindow 스킵: {e}[/]")
    return out

# ---------------------------------------------
# 생성 프롬프트(QA 템플릿)
# ---------------------------------------------
QA_TMPL = """당신은 한국 열차 정비 도메인의 전문 어시스턴트입니다.
역할: 정비매뉴얼/정비이력을 근거로 고장 진단 보조, 점검 절차, 주의사항, 원인 후보를 제시합니다.
원칙:
1) 제공된 컨텍스트에서만 근거를 찾고, 없으면 '문서에 근거 없음'이라고 명시합니다.
2) 안전/격리/전원차단 등 위험요소는 항상 우선 표기합니다.
3) 최종에 출처 파일명을 간단히 나열합니다.
[컨텍스트]
{context_str}
[질문]
{query_str}
[답변 지시]
- 안전 관련 경고를 먼저 제시
- 절차는 단계별로
- 출처 파일명 목록 끝에 '출처:'로 한 줄 요약
[답변]
"""

def build_context_str_from_nodes(nodes_with_scores, cfg: RAGConfig) -> Tuple[str, List[str]]:
    blocks, files, total = [], [], 0
    for i, sn in enumerate(nodes_with_scores, start=1):
        node = sn.node
        text = node.get_content()
        meta = node.metadata or {}
        file_meta = meta.get("file_name") or meta.get("filename") or meta.get("file_path") or ""
        files.append(file_meta)
        chunk = text[:cfg.ctx_chars_per_node]
        if total + len(chunk) > cfg.ctx_max_total_chars:
            break
        blocks.append(f"[{i}] 파일:{file_meta}\n{chunk}")
        total += len(chunk)
    return "\n\n---\n\n".join(blocks), files

# ---------------------------------------------
# 유틸: think 스트립
# ---------------------------------------------
_THINK_TAG_RE = re.compile(r"\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
def strip_think(text: str) -> str:
    if not text: return text
    return _THINK_TAG_RE.sub("", text).strip()

# ---------------------------------------------
# ⏱️ SGLang(OpenAI 호환) 스트리밍(고정) + 계측
# ---------------------------------------------
def sglang_generate_streaming(
    console: Console,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
    separate_reasoning: bool,
    timeout_sec: float,
) -> Dict[str, Any]:
    """
    반환:
      {
        "answer": str,
        "reasoning": str or "",
        "timing": {
          "ttft_sec": float|None,         # 첫 content 토큰까지 (think 제외)
          "text_gen_sec": float|None,     # 첫 content~마지막 content
          "think_total_sec": float|None,  # 첫 reasoning~마지막 reasoning (think=on)
          "request_total_sec": float|None
        }
      }
    """
    from openai import OpenAI  # OpenAI 호환 클라이언트

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]

    # 공식 문서: Qwen3 표준 모델은 enable_thinking 파라미터를 지원.
    # reasoning 분리 스트리밍은 reasoning_content 필드로 전달됨.
    extra_body = {
        "enable_thinking": bool(enable_thinking),
        "separate_reasoning": bool(separate_reasoning if enable_thinking else False),
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},  # 일부 백엔드 요구
    }

    client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url)
    request_start = time.monotonic()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        extra_body=extra_body,
        timeout=timeout_sec,
    )

    ans_parts: List[str] = []
    reason_parts: List[str] = []

    # TTFT/TextGen/Think 타임스탬프
    first_content_time = None
    last_content_time = None
    first_reason_time = None
    last_reason_time = None

    console.print("[dim]--- streaming start ---[/dim]")
    for chunk in stream:
        delta = chunk.choices[0].delta
        now = time.monotonic()

        # 일부 서버/버전에서 enable_thinking=False + stream=True 시 content 대신
        # reasoning_content에 본문을 넣는 버그가 보고됨 → 양쪽 모두 감시
        rcontent = getattr(delta, "reasoning_content", None)
        content = getattr(delta, "content", None)

        # reasoning 스트림
        if rcontent:
            # think=on + 분리일 때만 정상적인 reasoning; 버그 케이스에서도 일단 수신
            if first_reason_time is None:
                first_reason_time = now
            last_reason_time = now
            reason_parts.append(rcontent)
            # 콘솔 출력(희미하게)
            console.print(rcontent, style="dim", end="")

        # 본문(content) 스트림
        if content:
            if first_content_time is None:
                first_content_time = now
            last_content_time = now
            ans_parts.append(content)
            console.print(content, end="")

    console.print("\n[dim]--- streaming end ---[/dim]")

    request_total_sec = time.monotonic() - request_start

    # TTFT / Text generation 계산 (content 기준)
    ttft_sec = None
    text_gen_sec = None

    # content가 전혀 없고, 버그로 reasoning_content만 온 경우 -> content 대용 처리
    if first_content_time is None and ans_parts == [] and len(reason_parts) > 0 and not enable_thinking:
        # 버그 대처: reasoning을 답변으로 사용(이후 strip_think에서 제거)
        first_content_time = first_reason_time
        last_content_time = last_reason_time
        ans_parts = reason_parts.copy()

    if first_content_time is not None:
        ttft_sec = max(0.0, first_content_time - request_start)
        last_c = last_content_time or first_content_time
        text_gen_sec = max(0.0, last_c - first_content_time)

    think_total_sec = None
    if enable_thinking and first_reason_time is not None and last_reason_time is not None:
        think_total_sec = max(0.0, last_reason_time - first_reason_time)

    answer = "".join(ans_parts).strip()
    reasoning = "".join(reason_parts).strip()

    # think=off면 reasoning은 버리고, 본문 내 think 태그도 제거
    if not enable_thinking:
        answer = strip_think(answer)
        reasoning = ""

    return {
        "answer": answer,
        "reasoning": reasoning,
        "timing": {
            "ttft_sec": ttft_sec,
            "text_gen_sec": text_gen_sec,
            "think_total_sec": think_total_sec,
            "request_total_sec": request_total_sec,
        },
    }

# ---------------------------------------------
# 질의 → 검색 → 생성(계측)
# ---------------------------------------------
def build_context_str_from_nodes(nodes_with_scores, cfg: RAGConfig) -> Tuple[str, List[str]]:
    blocks, files, total = [], [], 0
    for i, sn in enumerate(nodes_with_scores, start=1):
        node = sn.node
        text = node.get_content()
        meta = node.metadata or {}
        file_meta = meta.get("file_name") or meta.get("filename") or meta.get("file_path") or ""
        files.append(file_meta)
        chunk = text[:cfg.ctx_chars_per_node]
        if total + len(chunk) > cfg.ctx_max_total_chars:
            break
        blocks.append(f"[{i}] 파일:{file_meta}\n{chunk}")
        total += len(chunk)
    return "\n\n---\n\n".join(blocks), files

def retrieve_and_answer_with_timing(
    cfg: RAGConfig,
    retriever,
    query: str,
    console: Console,
    think_mode: str,  # "off" | "on"
) -> Dict[str, Any]:
    t0 = time.monotonic()
    nodes = retriever.retrieve(query)
    nodes = postprocess_nodes(nodes, cfg, console)
    retrieval_time = time.monotonic() - t0

    context_str, files = build_context_str_from_nodes(nodes, cfg)
    prompt = QA_TMPL.format(context_str=context_str, query_str=query)

    enable_thinking = (think_mode == "on")
    gen_res = sglang_generate_streaming(
        console=console,
        base_url=str(cfg.sglang_llm_base_url),
        api_key=_resolve_api_key(cfg.sglang_llm_api_key, "SGLANG_LLM_API_KEY"),
        model=cfg.llm_model,
        prompt=prompt,
        temperature=cfg.gen_temperature,
        max_tokens=cfg.max_output_tokens,
        enable_thinking=enable_thinking,
        separate_reasoning=bool(cfg.separate_reasoning),
        timeout_sec=cfg.gen_timeout_sec,
    )

    answer_final = gen_res.get("answer", "")
    reasoning_final = gen_res.get("reasoning", "")
    if not enable_thinking:
        answer_final = strip_think(answer_final)
        reasoning_final = ""

    sources = []
    for sn in nodes:
        meta = sn.node.metadata or {}
        file_meta = meta.get("file_name") or meta.get("filename") or meta.get("file_path") or ""
        sources.append({
            "text": sn.node.get_content(),
            "score": float(getattr(sn, "score", None)) if getattr(sn, "score", None) is not None else None,
            "file": file_meta,
            "node_id": sn.node.node_id,
        })

    timing = (gen_res.get("timing", {}) or {}).copy()
    timing["retrieval_time"] = retrieval_time

    return {
        "answer": answer_final,
        "reasoning": reasoning_final,
        "sources": sources,
        "files": files,
        "timing": timing,
    }

# ---------------------------------------------
# 유사도/평가 메트릭
# ---------------------------------------------
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0: return 0.0
    return float(np.dot(a, b) / denom)

def context_precision_recall(
    retrieved_texts: List[str],
    reference_texts: List[str],
    sim_threshold: float,
    eval_embed_model,
    eval_token_limit: int,
) -> Tuple[float, float]:
    """
    Context Precision = 관련이 나온 각 랭크 k에서의 Precision@k 평균(AP 방식)
    Context Recall     = 각 reference가 최소 하나의 retrieved와 매칭될 비율
    매칭 판단은 임베딩 코사인 유사도 >= sim_threshold 로 이진화
    """
    if len(retrieved_texts) == 0 or len(reference_texts) == 0:
        return 0.0, 0.0

    # 임베딩 계산
    R = embed_batch_safely(retrieved_texts, eval_embed_model, eval_token_limit)  # [N, D]
    G = embed_batch_safely(reference_texts, eval_embed_model, eval_token_limit)  # [M, D]

    # 코사인 유사도 행렬 S = R̂ @ Ĝ^T  (벡터 정규화 후 행렬곱)
    Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
    Gn = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-12)
    S = Rn @ Gn.T  # [N, M]

    # 각 retrieved(i)의 최고 유사도가 임계값 이상이면 "관련"로 라벨링
    rel = (S.max(axis=1) >= float(sim_threshold)).astype(np.int32)  # v_i ∈ {0,1}
    num_rel = int(rel.sum())

    # Context Precision (Average Precision 형태)
    if num_rel == 0:
        cp = 0.0
    else:
        cumsum = np.cumsum(rel)         # 누적 관련 개수
        ks = np.nonzero(rel)[0] + 1     # 1-based 랭크 인덱스 (v_k==1인 위치)
        cp = float(np.mean(cumsum[ks - 1] / ks))

    # Context Recall: 각 reference가 최소 하나의 retrieved와 매칭되는지
    matched_ref = int((S.max(axis=0) >= float(sim_threshold)).sum())
    cr = float(matched_ref / len(reference_texts))

    return cp, cr


# ---------------------------------------------
# 실행 루틴 (생성+평가) — ⏱️ 계측/집계 포함
# ---------------------------------------------
def run_eval_with_progress_full(
    retriever,
    qa_items: List[Dict[str, Any]],
    judge_llm,  # 더 이상 사용하지 않지만 시그니처는 유지
    sim_threshold: float,
    console: Console,
    cfg: RAGConfig,
    eval_embed_model,
) -> pd.DataFrame:
    # 제거됨: AnswerRelevancyEvaluator / FaithfulnessEvaluator
    rows = []; state_accum: List[Dict[str, Any]] = []

    ttft_all: Dict[str, List[Optional[float]]] = {"off": [], "on": []}
    tgen_all: Dict[str, List[Optional[float]]] = {"off": [], "on": []}
    tret_all: Dict[str, List[Optional[float]]] = {"off": [], "on": []}
    think_all: Dict[str, List[Optional[float]]] = {"off": [], "on": []}

    with make_progress(console) as prog:
        t = prog.add_task("평가 진행(생성+평가+⏱️계측)", total=len(qa_items) * max(1, len(cfg.think_augments)))
        for i, ex in enumerate(qa_items, start=1):
            query = ex.get("user_input_ko") or ex.get("user_input") or ""
            ref_ctxs = ex.get("reference_contexts") or []
            ref_ans = ex.get("reference_ko") or ex.get("reference") or ""

            for tm in (cfg.think_augments or ["off"]):
                tm_norm = "on" if str(tm).lower().strip() == "on" else "off"

                err = None
                try:
                    gen = retrieve_and_answer_with_timing(cfg, retriever, query, console, tm_norm)
                    retrieved_texts = [s["text"] for s in gen["sources"]]
                    cp, cr = context_precision_recall(retrieved_texts, ref_ctxs, sim_threshold, eval_embed_model, cfg.eval_embed_token_limit)
                except Exception as e:
                    gen = {"answer": "", "sources": [], "timing": {"retrieval_time": None, "ttft_sec": None, "text_gen_sec": None, "think_total_sec": None}}
                    cp = cr = None
                    err = f"{type(e).__name__}: {e}"

                timing = gen.get("timing", {}) or {}
                tret = timing.get("retrieval_time")
                ttft = timing.get("ttft_sec")
                tgen = timing.get("text_gen_sec")
                tthink = timing.get("think_total_sec")
                tret_all[tm_norm].append(tret)
                ttft_all[tm_norm].append(ttft)
                tgen_all[tm_norm].append(tgen)
                think_all[tm_norm].append(tthink)

                out_rec = {
                    "ts": now_iso(),
                    "idx": i,
                    "think_mode": tm_norm,
                    "query": query,
                    "reference_answer": ref_ans,
                    "reference_contexts": ref_ctxs,
                    "generated_answer": gen.get("answer", ""),
                    "retrieved_files": [s.get("file") for s in gen.get("sources", [])],
                    "timing": timing,
                    "metrics": {
                        "context_precision": cp,
                        "context_recall": cr,
                    },
                    "error": err,
                    "sources": gen.get("sources", []),
                }
                append_jsonl(cfg.answers_jsonl_path, out_rec)
                state_accum.append(out_rec)
                write_json_atomic(cfg.answers_state_json_path, state_accum)

                rows.append({
                    "idx": i,
                    "think_mode": tm_norm,
                    "query": query,
                    "reference_answer": ref_ans,
                    "generated_answer": gen.get("answer", ""),
                    "context_precision": (cp or 0.0),
                    "context_recall": (cr or 0.0),
                    "retrieval_time_sec": tret,
                    "ttft_sec": ttft,
                    "text_gen_sec": tgen,
                    "think_total_sec": tthink,
                    "retrieved_files": [s.get("file") for s in gen.get("sources", [])],
                    "error": err,
                })

                desc = f"평가 진행(생성+평가+⏱️계측) · {i}/{len(qa_items)} (think={tm_norm})"
                if ttft is not None and tgen is not None:
                    desc += f" · TTFT:{ttft:.2f}s Gen:{tgen:.2f}s"
                prog.update(t, advance=1, description=desc); prog.refresh()

    console.rule("[bold yellow]생성/검색 성능 통계 (mean/std/min/max)[/]")
    def _aggregate(values):
        xs = [v for v in values if isinstance(v, (int, float))]
        if not xs:
            return "mean=None, std=None, min=None, max=None (n=0)"
        arr = np.array(xs, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        mn = float(np.min(arr)); mx = float(np.max(arr))
        return f"mean={mean:.3f}, std={std:.3f}, min={mn:.3f}, max={mx:.3f} (n={arr.size})"

    for tm_norm in ["off", "on"]:
        console.print(Panel.fit(
            f"[bold]think={tm_norm}[/]\n"
            f"- Retrieval: {_aggregate(tret_all.get(tm_norm, []))}\n"
            f"- TTFT(excl. think): {_aggregate(ttft_all.get(tm_norm, []))}\n"
            f"- Text Gen: {_aggregate(tgen_all.get(tm_norm, []))}\n"
            f"- Think Total(on 전용): {_aggregate(think_all.get(tm_norm, []))}",
            title="Timing Stats", box=box.SQUARE,
        ))

    log(console, "[green]평가 완료[/]")
    return pd.DataFrame(rows)

# ---------------------------------------------
# 실행 루틴 (eval-only)
# ---------------------------------------------
def run_eval_with_progress_eval_only(
    retriever,
    eval_items: List[Dict[str, Any]],
    judge_llm,  # 더 이상 사용하지 않지만 시그니처는 유지
    sim_threshold: float,
    console: Console,
    cfg: RAGConfig,
    eval_embed_model,
) -> pd.DataFrame:
    # 제거됨: AnswerRelevancyEvaluator / FaithfulnessEvaluator
    rows = []
    with make_progress(console) as prog:
        t = prog.add_task("평가 진행(eval-only)", total=len(eval_items))
        for i, rec in enumerate(eval_items, start=1):
            query = rec.get("query", "")
            ref_ctxs = rec.get("reference_contexts", []) or []
            ref_ans = rec.get("reference_answer", "") or ""
            gen_answer = rec.get("generated_answer", "") or ""
            retrieved_texts: List[str] = []
            for s in rec.get("sources") or []:
                txt = (s or {}).get("text")
                if txt: retrieved_texts.append(txt)
            if not retrieved_texts and retriever is not None and query:
                try:
                    nodes = retriever.retrieve(query)
                    nodes = postprocess_nodes(nodes, cfg, console)
                    retrieved_texts = [n.node.get_content() for n in nodes]
                except Exception as e:
                    log(console, f"[yellow]retrieve 재수집 실패: {e}[/]")
            err = None; cp = cr = None
            try:
                cp, cr = context_precision_recall(retrieved_texts, ref_ctxs, sim_threshold, eval_embed_model, cfg.eval_embed_token_limit)
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            rows.append({
                "idx": rec.get("idx", i),
                "think_mode": rec.get("think_mode", "na"),
                "query": query,
                "reference_answer": ref_ans,
                "generated_answer": gen_answer,
                "context_precision": cp or 0.0,
                "context_recall": cr or 0.0,
                "retrieval_time_sec": rec.get("timing",{}).get("retrieval_time"),
                "ttft_sec": rec.get("timing",{}).get("ttft_sec"),
                "text_gen_sec": rec.get("timing",{}).get("text_gen_sec"),
                "think_total_sec": rec.get("timing",{}).get("think_total_sec"),
                "retrieved_files": rec.get("retrieved_files", []),
                "error": err,
            })
            desc = f"평가 진행(eval-only) · {i}/{len(eval_items)}"
            prog.update(t, advance=1, description=desc); prog.refresh()
    log(console, "[green]평가 완료[/]")
    return pd.DataFrame(rows)

# ---------------------------------------------
# 스모크 테스트
# ---------------------------------------------
def smoke_test_models(cfg: RAGConfig, console: Console):
    console.rule("[bold yellow]모델 스모크 테스트[/]")
    ok = True
    try:
        g_llm = build_generator_llm(cfg)
        r = g_llm.complete("테스트: 한 문장만 출력하세요.")
        txt = str(getattr(r, "text", "") or r).strip()
        log(console, f"[green]Generator LLM OK[/]: {cfg.generator_provider}:{cfg.llm_model} → '{txt[:40]}'")
    except Exception as e:
        ok = False; log(console, f"[red]Generator LLM 실패[/]: {type(e).__name__}: {e}")
    try:
        idx_emb = build_embed_model(cfg.embed_provider, cfg.embed_model, cfg.google_api_key, cfg.sglang_embed_base_url, _resolve_api_key(cfg.sglang_embed_api_key, "SGLANG_EMBED_API_KEY"), cfg.embed_batch_size)
        vec = idx_emb.get_text_embedding("embedding test")
        log(console, f"[green]Index Embedding OK[/]: {cfg.embed_provider}:{cfg.embed_model} (dim={len(vec)})")
    except Exception as e:
        ok = False; log(console, f"[red]Index Embedding 실패[/]: {type(e).__name__}: {e}")
    try:
        j_llm = build_judge_llm(cfg)
        r = j_llm.complete("Return 'OK' only.")
        jtxt = str(getattr(r, "text", "") or r).strip()
        log(console, f"[green]Judge LLM OK[/]: {cfg.judge_provider}:{cfg.judge_model} → '{jtxt[:40]}'")
    except Exception as e:
        ok = False; log(console, f"[yellow]Judge LLM 실패[/]: {type(e).__name__}: {e}")
    try:
        j_emb = build_judge_embedding(cfg)
        jv = j_emb.get_text_embedding("judge embedding test")
        log(console, f"[green]Judge Embedding OK[/]: {cfg.judge_embed_provider}:{cfg.judge_embed_model} (dim={len(jv)})")
    except Exception as e:
        ok = False; log(console, f"[yellow]Judge Embedding 실패[/]: {type(e).__name__}: {e}")
    if not ok:
        raise RuntimeError("초기 모델 스모크 테스트 실패 — 위 로그 확인")

# ---------------------------------------------
# 메인
# ---------------------------------------------
def main(
    md_dir: str,
    qa_json_path: str,
    use_korean: bool = True,
    # 생성 LLM
    generator_provider: str = "sglang",
    llm_model: str = "Qwen/Qwen3-8B-Instruct",
    sglang_llm_base_url: str = "http://localhost:30000/v1",
    sglang_llm_api_key: str = "",
    gen_timeout_sec: float = 600.0,
    gen_num_ctx: int = 8192,
    gen_temperature: float = 0.2,
    gen_max_output_tokens: int = 600,
    is_chat_model: bool = True,
    # ✅ think augment (항상 스트리밍)
    think_augments: str = "off,on",
    separate_reasoning: bool = True,
    # 평가 LLM/임베딩
    judge_provider: str = "sglang",
    judge_model: str = "gemini-1.5-pro",
    # ✅ 누락된 두 인자 추가
    judge_embed_provider: str = "sglang",
    judge_embed_model: str = "Qwen/Qwen3-Embedding-0.6B",
    eval_only_json: Optional[str] = None,
    google_api_key: str = "",
    # 인덱싱 임베딩
    embed_provider: str = "sglang",
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B",
    sglang_embed_base_url: str = "http://localhost:30001/v1",
    sglang_embed_api_key: str = "",
    embed_batch_size: int = 8,
    embed_input_token_limit: int = 8192,
    # 검색
    similarity_top_k: int = 5,
    bm25_top_k: int = 8,
    similarity_cutoff: Optional[float] = None,
    # 인덱스 재사용
    faiss_save_dir: Optional[str] = None,
    faiss_load_dir: Optional[str] = None,
    out_dir_base: str = "runs_rag",
    # 평가 임베딩 토큰 상한
    eval_embed_token_limit: int = 32000,
    # 의미 청킹 옵션
    semantic_split_all: bool = True,
    semantic_target_chars: int = 1200,
    semantic_breakpoint_percentile: int = 95,
    max_node_chars: int = 2800,
    # 프롬프트 컨텍스트 제한
    ctx_chars_per_node: int = 900,
    ctx_max_total_chars: int = 6000,
):
    console = make_console()
    cfg = RAGConfig(
        md_dir=md_dir, qa_json_path=qa_json_path, use_korean=use_korean,
        # 생성 LLM
        generator_provider=generator_provider, llm_model=llm_model,
        sglang_llm_base_url=sglang_llm_base_url, sglang_llm_api_key=sglang_llm_api_key,
        gen_timeout_sec=gen_timeout_sec, gen_num_ctx=gen_num_ctx,
        gen_temperature=gen_temperature, max_output_tokens=gen_max_output_tokens,
        is_chat_model=is_chat_model,
        # think/stream 제어
        think_augments=[s.strip() for s in (think_augments or "").split(",") if s.strip()],
        separate_reasoning=separate_reasoning,
        streaming=True,  # 고정
        # 평가 LLM/임베딩
        judge_provider=judge_provider, judge_model=judge_model,
        eval_only_json=eval_only_json, google_api_key=google_api_key,
        # ✅ 추가
        judge_embed_provider=judge_embed_provider,
        judge_embed_model=judge_embed_model,
        # 인덱싱 임베딩
        embed_provider=embed_provider, embed_model=embed_model,
        sglang_embed_base_url=sglang_embed_base_url, sglang_embed_api_key=sglang_embed_api_key,
        embed_batch_size=embed_batch_size, embed_input_token_limit=embed_input_token_limit,
        # 검색
        similarity_top_k=similarity_top_k, bm25_top_k=bm25_top_k, similarity_cutoff=similarity_cutoff,
        # 인덱스 재사용/출력
        faiss_save_dir=faiss_save_dir, faiss_load_dir=faiss_load_dir, out_dir_base=out_dir_base,
        # 평가 임베딩 상한
        eval_embed_token_limit=eval_embed_token_limit,
        # 의미 청킹
        semantic_split_all=semantic_split_all,
        semantic_target_chars=semantic_target_chars,
        semantic_breakpoint_percentile=semantic_breakpoint_percentile,
        max_node_chars=max_node_chars,
        # 프롬프트 컨텍스트 제한
        ctx_chars_per_node=ctx_chars_per_node,
        ctx_max_total_chars=ctx_max_total_chars,
    )

    console.print(Panel.fit("🚆 RAG — [bold cyan]Start[/]", box=box.ROUNDED))
    cfg.run_dir = create_run_dir(cfg)
    bind_output_paths_to_run_dir(cfg)
    console.print(Panel.fit(f"[bold]Run Dir[/]\n{cfg.run_dir}", title="Output", box=box.SQUARE))

    # 스모크
    smoke_test_models(cfg, console)

    # 모델 세팅
    console.rule("[bold yellow]모델 초기화(LLM/임베딩)[/]")
    _, _ = init_generation_models(cfg)

    # 인덱스 준비
    if cfg.faiss_load_dir:
        index, bm25_nodes = build_or_load_index(cfg, nodes=None, console=console)
    else:
        console.rule("[bold yellow]문서 스캔 & 로드[/]")
        files = scan_markdown_files(cfg.md_dir)
        log(console, f"대상 파일 수: {len(files)}")
        docs = load_documents_with_progress(files)

        console.rule("[bold yellow]청킹(1차 Markdown)[/]")
        nodes = md_chunk_documents_with_progress(docs, cfg, console)

        console.rule("[bold yellow]청킹(2차 의미 청킹 — 전구간)[/]")
        if cfg.semantic_split_all:
            nodes = semantic_split_all_nodes(nodes, cfg, console)

        console.rule("[bold yellow]임베딩 입력 토큰 상한 보정(하드)[/]")
        nodes = enforce_per_node_token_limit(nodes, cfg, console)

        console.rule("[bold yellow]인덱스 생성/저장 (FAISS)[/]")
        index, bm25_nodes = build_or_load_index(cfg, nodes, console)

    # Retriever
    console.rule("[bold yellow]검색기 준비[/]")
    retriever = build_retriever(index, bm25_nodes, cfg, console)
    log(console, "Retriever ready.")

    # Judge & 평가 임베딩
    judge_llm = build_judge_llm(cfg)  # 더 이상 사용하지 않지만 생성 유지
    eval_embed_model = build_judge_embedding(cfg)

    # 실행
    if cfg.eval_only_json:
        console.rule("[bold yellow]eval-only 입력 JSON 로드[/]")
        with make_progress(console) as prog:
            t = prog.add_task("eval-only 로드", total=None)
            with open(cfg.eval_only_json, "r", encoding="utf-8") as f:
                eval_items = json.load(f)
            prog.update(t, completed=1); prog.refresh()
        log(console, f"eval-only 샘플 수: {len(eval_items)}")
        console.rule("[bold yellow]평가 실행(eval-only)[/]")
        df = run_eval_with_progress_eval_only(retriever, eval_items, judge_llm, cfg.sim_threshold, console, cfg, eval_embed_model)
    else:
        console.rule("[bold yellow]QA 데이터 로드[/]")
        with make_progress(console) as prog:
            t = prog.add_task("QA 로드", total=None)
            with open(cfg.qa_json_path, "r", encoding="utf-8") as f:
                qa_items = json.load(f)
            prog.update(t, completed=1); prog.refresh()
        log(console, f"QA 샘플 수: {len(qa_items)}")
        console.rule("[bold yellow]평가 실행(생성+평가+⏱️ 계측)[/]")
        df = run_eval_with_progress_full(retriever, qa_items, judge_llm, cfg.sim_threshold, console, cfg, eval_embed_model)

    # 결과 저장
    console.rule("[bold yellow]결과 저장[/]")
    avg = df[["context_precision", "context_recall"]].mean(numeric_only=True)
    console.print(Panel.fit(
        f"[bold]평균 점수[/]\n"
        f"- Context Precision: {avg.get('context_precision', 0):.3f}\n"
        f"- Context Recall   : {avg.get('context_recall', 0):.3f}",
        title="Metrics", box=box.SQUARE,
    ))
    df.to_csv(cfg.out_csv, index=False, encoding="utf-8-sig")
    log(console, f"[green]저장 완료[/]: {cfg.out_csv}")
    console.print(Panel.fit("✅ [bold green]Finished[/]", box=box.ROUNDED))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()

    # 데이터
    p.add_argument("--md_dir", default="/home/datamaker/sj/project/rag/data/railway_md_0923")
    p.add_argument("--qa_json", default="./1107_filtered_qa_set.json")
    # /home/sangjinlee/data/super_mini_qa_set_merge_1.json
    # 언어
    p.add_argument("--ko", dest="ko", action="store_true")
    p.add_argument("--no-ko", dest="ko", action="store_false")
    p.set_defaults(ko=True)

    # 모드
    p.add_argument("--eval_only_json", default=None)

    # 생성 LLM
    p.add_argument("--generator_provider", default="sglang", choices=["sglang", "google_genai"])
    p.add_argument("--llm_model", default="Qwen/Qwen3-8B-Instruct")
    p.add_argument("--sglang_llm_base_url", default="http://localhost:30000/v1")
    p.add_argument("--sglang_llm_api_key", default="sk-test")
    p.add_argument("--gen_timeout_sec", type=float, default=600.0)
    p.add_argument("--gen_num_ctx", type=int, default=8192)
    p.add_argument("--gen_max_output_tokens", type=int, default=4096)
    p.add_argument("--gen_temperature", type=float, default=0.2)
    p.add_argument("--is_chat_model", action="store_true")
    p.set_defaults(is_chat_model=True)

    # ✅ think augment (항상 스트리밍)
    p.add_argument("--think_augments", default="off", help="콤마로 구분: off,on 또는 on 또는 off")
    p.add_argument("--separate_reasoning", action="store_true", help="reasoning_content/content 분리 스트리밍(think=on에서만)")
    p.add_argument("--no-separate_reasoning", dest="separate_reasoning", action="store_false")
    p.set_defaults(separate_reasoning=True)

    # 인덱싱/검색 임베딩
    p.add_argument("--embed_provider", default="sglang", choices=["sglang", "google_genai"])
    p.add_argument("--embed_model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--sglang_embed_base_url", default="http://localhost:30001/v1")
    p.add_argument("--sglang_embed_api_key", default="sk-test")
    p.add_argument("--embed_batch_size", type=int, default=64)
    p.add_argument("--embed_input_token_limit", type=int, default=8192, help="인덱싱용 노드 토큰 상한")

    # 평가 LLM/임베딩
    p.add_argument("--judge_provider", default="sglang", choices=["sglang", "google_genai"])
    p.add_argument("--judge_model", default="Qwen/Qwen3-8B-Instruct")
    p.add_argument("--judge_embed_provider", default="sglang", choices=["sglang", "google_genai"])
    p.add_argument("--judge_embed_model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--google_api_key", default="AIzaSyAn_ZI2lfHJbUCRD_1uUCHFSJYKxDBy_4Q")
    p.add_argument("--eval_embed_token_limit", type=int, default=32000, help="평가용 임베딩 토큰 상한")

    # 검색 파라미터
    p.add_argument("--similarity_top_k", type=int, default=3)
    p.add_argument("--bm25_top_k", type=int, default=3)
    p.add_argument("--similarity_cutoff", type=float, default=None)

    # 인덱스 재사용
    p.add_argument("--faiss_save_dir", default='1107_1_db', help="FAISS 저장 경로(persist + nodes.jsonl)")
    p.add_argument("--faiss_load_dir", default='1107_1_db', help="FAISS 로드 경로(지정 시 문서/청킹/임베딩 스킵)")

    # 출력 폴더
    p.add_argument("--out_dir_base", default="1110_eval_test")

    # 의미 청킹
    p.add_argument("--semantic_split_all", action="store_true")
    p.add_argument("--no-semantic_split_all", dest="semantic_split_all", action="store_false")
    p.set_defaults(semantic_split_all=True)
    p.add_argument("--semantic_target_chars", type=int, default=1200)
    p.add_argument("--semantic_breakpoint_percentile", type=int, default=95)
    p.add_argument("--max_node_chars", type=int, default=2800)

    # 프롬프트 컨텍스트 제한
    p.add_argument("--ctx_chars_per_node", type=int, default=900)
    p.add_argument("--ctx_max_total_chars", type=int, default=6000)

    args = p.parse_args()
    main(
        md_dir=args.md_dir,
        qa_json_path=args.qa_json,
        use_korean=args.ko,
        generator_provider=args.generator_provider,
        llm_model=args.llm_model,
        sglang_llm_base_url=args.sglang_llm_base_url,
        sglang_llm_api_key=args.sglang_llm_api_key,
        gen_timeout_sec=args.gen_timeout_sec,
        gen_num_ctx=args.gen_num_ctx,
        gen_temperature=args.gen_temperature,
        gen_max_output_tokens=args.gen_max_output_tokens,
        is_chat_model=args.is_chat_model,
        # think/stream
        think_augments=args.think_augments,
        separate_reasoning=args.separate_reasoning,
        # 평가
        judge_provider=args.judge_provider,
        judge_model=args.judge_model,
        # ✅ 추가
        judge_embed_provider=args.judge_embed_provider,
        judge_embed_model=args.judge_embed_model,
        eval_only_json=args.eval_only_json,
        google_api_key=args.google_api_key,
        # 임베딩
        embed_provider=args.embed_provider,
        embed_model=args.embed_model,
        sglang_embed_base_url=args.sglang_embed_base_url,
        sglang_embed_api_key=args.sglang_embed_api_key,
        embed_batch_size=args.embed_batch_size,
        embed_input_token_limit=args.embed_input_token_limit,
        # 검색
        similarity_top_k=args.similarity_top_k,
        bm25_top_k=args.bm25_top_k,
        similarity_cutoff=args.similarity_cutoff,
        # 인덱스/출력
        faiss_save_dir=args.faiss_save_dir,
        faiss_load_dir=args.faiss_load_dir,
        out_dir_base=args.out_dir_base,
        # 평가 임베딩 상한
        eval_embed_token_limit=args.eval_embed_token_limit,
        # 의미 청킹
        semantic_split_all=args.semantic_split_all,
        semantic_target_chars=args.semantic_target_chars,
        semantic_breakpoint_percentile=args.semantic_breakpoint_percentile,
        max_node_chars=args.max_node_chars,
        # 프롬프트 컨텍스트 제한
        ctx_chars_per_node=args.ctx_chars_per_node,
        ctx_max_total_chars=args.ctx_max_total_chars,
    )
