# file: app_resume_matcher.py
"""
Resume Matcher (Streamlit) — wired with robust percentage math.
- Keeps internals on [0,1], converts to percent at the end only.
- Safe cosine, top-k aggregation, chunk coverage, keyword F1.
- Preserves original structure and features; only scoring is refactored.
"""

import os
import io
import math
import requests

import streamlit as st
import pandas as pd
import numpy as np
from docx import Document
import json
from json.decoder import JSONDecodeError
from openai import OpenAI
import chromadb
from chromadb.config import Settings

# NEW: utils for robust scoring
from dataclasses import dataclass
from typing import Iterable, List, Set, Tuple, Optional, Dict
import re

# ───── SETUP ─────
OLLAMA_BASE_URL       = "http://localhost:11434"
EMBED_MODEL           = "nomic-embed-text"
CHUNK_MATCH_THRESHOLD = 0.5  # interpreted on [0,1] cosine
OPENAI_MODEL          = "gpt-4o-mini"

chroma_client = chromadb.PersistentClient(path="./.chromadb")
collection = chroma_client.get_or_create_collection(
    name="resume_chunks",
    metadata={"hnsw:space": "cosine"}
)


def get_api_key():
    key = os.getenv("OPENAI_API_KEY", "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")
    if not key:
        key = st.sidebar.text_input("Paste your OpenAI API Key:", type="password").strip()
    return key


api_key = get_api_key()
if not api_key:
    st.error("❌ OpenAI API key is missing. Provide it via environment or sidebar.")
    st.stop()
openai_client = OpenAI(api_key=api_key)


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url

    def check_connection(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except:
            return False

    def get_embeddings(self, texts: list[str], model: str = EMBED_MODEL) -> np.ndarray:
        try:
            resp = requests.post(
                f"{self.base_url}/api/embeddings",
                json={"model": model, "prompt": texts},
                timeout=60
            )
            batch = resp.json().get("embeddings", [])
        except:
            batch = []
        if len(batch) != len(texts):
            batch = []
            for t in texts:
                try:
                    r = requests.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": model, "prompt": t},
                        timeout=30
                    )
                    emb = r.json().get("embedding", [])
                except:
                    emb = []
                batch.append(emb or [0.0] * 768)
        return np.array(batch)


ollama_client = OllamaClient()


def extract_text_from_docx(file) -> str:
    doc = Document(file)
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    tables = [c.text.strip() for t in doc.tables for r in t.rows for c in r.cells if c.text.strip()]
    return "\n".join(paras + tables)


def chunk_text(text: str, max_chars: int = 2000, overlap: int = 200) -> list[str]:
    chunks, start, length = [], 0, len(text)
    while start < length:
        end = start + max_chars
        chunks.append(text[start:end])
        start += max_chars - overlap
    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# NEW: Robust percentage scoring utilities
# ──────────────────────────────────────────────────────────────────────────────
_STOPWORDS: Set[str] = {
    "a","an","and","are","as","at","be","by","for","from","has","have","in","is","it","its",
    "of","on","or","that","the","to","was","were","will","with","this","those","these","your",
    "you","i","we","they","their","our","my","but","not","if","so","than","then","over","under",
}
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,63}")


def _normalize(text: str) -> str:
    return text.lower()


def _tokenize(text: str) -> List[str]:
    text = _normalize(text)
    return _WORD_RE.findall(text)


def _lemmatize_light(tok: str) -> str:
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("sses"):
        return tok[:-2]
    if tok.endswith("s") and len(tok) > 3 and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def extract_keywords(text: str) -> Set[str]:
    toks = (_lemmatize_light(t) for t in _tokenize(text))
    return {t for t in toks if t not in _STOPWORDS and len(t) >= 2}


def safe_cosine(a: np.ndarray, b: np.ndarray, *, eps: float = 1e-12, map_to_unit: bool = True) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    cos = float(np.dot(a, b) / (na * nb))
    cos = max(-1.0, min(1.0, cos))
    if map_to_unit:
        return 0.5 * (cos + 1.0)
    return cos


def aggregate_chunk_similarity(
    jd_embedding: np.ndarray,
    resume_chunk_embeddings: Iterable[np.ndarray],
    *,
    topk: int = 5,
    threshold: float = 0.5,
) -> Tuple[float, float]:
    sims = [safe_cosine(jd_embedding, c) for c in resume_chunk_embeddings]
    if not sims:
        return 0.0, 0.0
    sims_sorted = sorted(sims, reverse=True)
    k = max(1, min(topk, len(sims_sorted)))
    topk_mean = float(np.mean(sims_sorted[:k]))
    coverage = float(np.mean([1.0 if s >= threshold else 0.0 for s in sims]))
    return topk_mean, coverage


def keyword_precision_recall_f1(jd_text: str, resume_text: str) -> Tuple[float, float, float, Set[str]]:
    jd_kw = extract_keywords(jd_text)
    res_kw = extract_keywords(resume_text)
    if not jd_kw:
        return 0.0, 0.0, 0.0, set()
    inter = jd_kw & res_kw
    recall = len(inter) / len(jd_kw)
    precision = (len(inter) / len(res_kw)) if res_kw else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, inter


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def _to_percent(x: float, *, ndigits: int = 2) -> float:
    return round(100.0 * _clamp01(x), ndigits)


@dataclass
class ScoringConfig:
    w_embed: float = 0.5
    w_keywords: float = 0.35
    w_coverage: float = 0.15
    topk: int = 5
    chunk_match_threshold: float = 0.5

    def validate(self) -> None:
        s = self.w_embed + self.w_keywords + self.w_coverage
        if not math.isclose(s, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Weights must sum to 1.0 (got {s:.4f}).")
        if not (0.0 <= self.chunk_match_threshold <= 1.0):
            raise ValueError("chunk_match_threshold must be in [0,1].")


@dataclass
class ScoreBreakdown:
    embed_similarity: float
    chunk_coverage: float
    keyword_precision: float
    keyword_recall: float
    keyword_f1: float
    raw_score: float
    percent: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "embed_similarity": self.embed_similarity,
            "chunk_coverage": self.chunk_coverage,
            "keyword_precision": self.keyword_precision,
            "keyword_recall": self.keyword_recall,
            "keyword_f1": self.keyword_f1,
            "raw_score": self.raw_score,
            "percent": self.percent,
        }


def compute_match_percent(
    *,
    jd_text: str,
    resume_text: str,
    jd_embedding: np.ndarray,
    resume_chunk_embeddings: Iterable[np.ndarray],
    config: Optional[ScoringConfig] = None,
) -> ScoreBreakdown:
    cfg = config or ScoringConfig()
    cfg.validate()

    topk_mean, coverage = aggregate_chunk_similarity(
        jd_embedding,
        resume_chunk_embeddings,
        topk=cfg.topk,
        threshold=cfg.chunk_match_threshold,
    )

    prec, rec, f1, _ = keyword_precision_recall_f1(jd_text, resume_text)

    raw = (
        cfg.w_embed * topk_mean +
        cfg.w_keywords * f1 +
        cfg.w_coverage * coverage
    )
    raw = _clamp01(raw)
    percent = _to_percent(raw)

    return ScoreBreakdown(
        embed_similarity=topk_mean,
        chunk_coverage=coverage,
        keyword_precision=prec,
        keyword_recall=rec,
        keyword_f1=f1,
        raw_score=raw,
        percent=percent,
    )


def calibrate_scores_to_percentile(raw_scores: List[float]) -> List[float]:
    if not raw_scores:
        return []
    xs = [float(_clamp01(x)) for x in raw_scores]
    lo, hi = min(xs), max(xs)
    if math.isclose(lo, hi, abs_tol=1e-9):
        return [_to_percent(x) for x in xs]
    return [
        _to_percent((x - lo) / (hi - lo))
        for x in xs
    ]


# ──────────────────────────────────────────────────────────────────────────────
# ORIGINAL API names kept for compatibility (now use safe_cosine semantics)
# ──────────────────────────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Compatibility wrapper: returns cosine mapped to [0,1]."""
    return safe_cosine(a, b, map_to_unit=True)


def keyword_similarity(jd_keywords: list[str], resume_text: str) -> float:
    """Original signature retained (not used in final score)."""
    count = sum(1 for kw in jd_keywords if kw.lower() in resume_text.lower())
    return count / len(jd_keywords) if jd_keywords else 0.0


def hybrid_similarity(cosine: float, keyword_sim: float, weight_cosine: float = 0.6) -> float:
    """Original function retained (not used in final score)."""
    return round((cosine * weight_cosine + keyword_sim * (1 - weight_cosine)) * 100, 2)


# ──────────────────────────────────────────────────────────────────────────────
# LLM-powered insights
# ──────────────────────────────────────────────────────────────────────────────

def extract_keyword_insights(jd: str, resume: str, matched_chunks: list[str], unmatched_chunks: list[str]) -> dict:
    matched_json = json.dumps(matched_chunks, ensure_ascii=False)
    unmatched_json = json.dumps(unmatched_chunks, ensure_ascii=False)
    prompt = f"""
You are an **Expert Text Analyst**. You will be given two JSON arrays of text chunks from a resume after comparison with a Job Description:

- **matched_chunks** (aligns with the JD):
  {matched_json}

- **unmatched_chunks** (does not align with the JD):
  {unmatched_json}

**Your task:**
Return _only_ a JSON object with exactly four fields:
1. "matched_keywords": an array of the top keywords/phrases in the matched_chunks.
2. "unmatched_keywords": an array of the top keywords/phrases in the unmatched_chunks.
3. "mandatory_skills": an array of skills explicitly required by the Job Description and present in matched_chunks.
4. "provisional_skills": an array of relevant skills from unmatched_chunks that could be valuable additions.

**Output format (no extra text!):**
```json
{{  
  "matched_keywords": ["keyword1", "keyword2"],  
  "unmatched_keywords": ["gap1", "gap2"],  
  "mandatory_skills": ["skill1", "skill2"],  
  "provisional_skills": ["prov1", "prov2"]  
}}"""
    resp = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    content = resp.choices[0].message.content.strip()
    if content.startswith("```json"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        result = json.loads(content)
        return {
            "matched_keywords": result.get("matched_keywords", []),
            "unmatched_keywords": result.get("unmatched_keywords", []),
            "mandatory_skills": result.get("mandatory_skills", []),
            "provisional_skills": result.get("provisional_skills", [])
        }
    except JSONDecodeError:
        st.error("⚠️ Failed to parse JSON from LLM. Here's the raw response:")
        st.code(content, language="json")
        return {
            "matched_keywords": [],
            "unmatched_keywords": [],
            "mandatory_skills": [],
            "provisional_skills": []
        }


def generate_initial_feedback(jd: str, resume_content: str) -> str:
    prompt = f"""
You are an **Expert Career Coach** with exceptional skills in resume analysis.
Provide feedback on how well the Resume matches a Job Description.

### Job Description:
{jd}

### Original Resume Text:
{resume_content}

### Feedback:
"""
    resp = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return resp.choices[0].message.content.strip()


def generate_feedback(jd: str, resume_content: str, feedback: str) -> str:
    prompt = f"""
You are a **Senior Technical Recruiter** rewriting the resume to integrate feedback and align with the Job Description.

### Job Description:
{jd}

### Original Resume Text:
{resume_content}

### Feedback:
{feedback}

### Rewritten Resume:
"""
    resp = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.5
    )
    return resp.choices[0].message.content.strip()


# ─── STREAMLIT UI ───
st.set_page_config("Resume-JD Matcher", layout="wide")
st.title("Resume Matcher")

if "results" not in st.session_state:
    st.session_state.results = []
if "jd_text" not in st.session_state:
    st.session_state.jd_text = ""
if "initial_feedback" not in st.session_state:
    st.session_state.initial_feedback = {}
if "rewritten" not in st.session_state:
    st.session_state.rewritten = {}

col1, col2 = st.columns(2)
with col1:
    jd_file = st.file_uploader("Upload Job Description (.docx)", type=["docx"])
with col2:
    jd_textarea = st.text_area("Or paste Job Description text here:", height=200)

jd_text = "\n".join(filter(None, [extract_text_from_docx(jd_file) if jd_file else "", jd_textarea]))
# ensure jd_text is available to downstream calls
st.session_state.jd_text = jd_text

resume_files = st.file_uploader("Upload Resumes (.docx)", type=["docx"], accept_multiple_files=True)

if st.button("🔍 Match Resumes", disabled=not (jd_text and resume_files)):
    st.session_state.results = []
    jd_chunks = chunk_text(jd_text)
    resumes_txt = [extract_text_from_docx(f) for f in resume_files]
    all_chunks = jd_chunks + [c for txt in resumes_txt for c in chunk_text(txt)]
    all_embs = ollama_client.get_embeddings(all_chunks)
    num_jd = len(jd_chunks)
    jd_emb = np.mean(all_embs[:num_jd], axis=0)
    idx = num_jd
    jd_keywords = list(set(jd_text.lower().split()))
    results = []

    for name, full_txt in zip([f.name for f in resume_files], resumes_txt):
        chunks = chunk_text(full_txt)
        chunk_embs = all_embs[idx: idx + len(chunks)]
        idx += len(chunks)

        # matched/unmatched using safe cosine on [0,1]
        matched, unmatched = [], []
        for c, emb in zip(chunks, chunk_embs):
            if safe_cosine(jd_emb, emb) >= CHUNK_MATCH_THRESHOLD:
                matched.append(c)
            else:
                unmatched.append(c)

        # NEW: robust combined score
        bd = compute_match_percent(
            jd_text=jd_text,
            resume_text=full_txt,
            jd_embedding=jd_emb,
            resume_chunk_embeddings=chunk_embs,
            config=ScoringConfig(
                chunk_match_threshold=CHUNK_MATCH_THRESHOLD,
                topk=5,
                w_embed=0.5,
                w_keywords=0.35,
                w_coverage=0.15,
            ),
        )

        results.append({
            "resume_name": name,
            "match_perc": bd.percent,
            "text": full_txt,
            "matched_chunks": matched,
            "unmatched_chunks": unmatched,
            "_breakdown": bd.as_dict(),
        })

    st.session_state.results = sorted(results, key=lambda r: r["match_perc"], reverse=True)

if "results" in st.session_state and st.session_state.results:
    st.markdown("---")
    df = pd.DataFrame([{"Resume": r["resume_name"], "Match %": f"{r['match_perc']}%"} for r in st.session_state.results])
    st.subheader("Overall Match Summary")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown("---")
    tabs = st.tabs([r["resume_name"] for r in st.session_state.results])
    for tab, res in zip(tabs, st.session_state.results):
        with tab:
            st.metric("Match Percentage", f"{res['match_perc']}%")
            with st.expander("View score breakdown"):
                st.json(res.get("_breakdown", {}))
            insights = extract_keyword_insights(
                st.session_state.jd_text,
                res["text"],
                res["matched_chunks"],
                res["unmatched_chunks"]
            )
            st.subheader("🔑 Keyword Insights")
            st.markdown(f"**Matched Keywords:** {insights['matched_keywords']}")
            st.markdown(f"**Unmatched Keywords:** {insights['unmatched_keywords']}")
            st.markdown(f"**Mandatory Skills:** {insights['mandatory_skills']}")
            st.markdown(f"**Preffered Skills:** {insights['provisional_skills']}")

            if st.button("📝 Generate Initial Feedback", key=f"init_{res['resume_name']}"):
                st.session_state.initial_feedback[res['resume_name']] = generate_initial_feedback(jd_text, res['text'])
            if res['resume_name'] in st.session_state.initial_feedback:
                st.subheader("Strengths & Areas for Improvement")
                st.markdown(st.session_state.initial_feedback[res['resume_name']].replace("\n", "\n\n"))
                if st.button("✏️ Rewrite Resume", key=f"rew_{res['resume_name']}"):
                    st.session_state.rewritten[res['resume_name']] = generate_feedback(jd_text, res['text'], st.session_state.initial_feedback[res['resume_name']])
            if res['resume_name'] in st.session_state.rewritten:
                st.subheader("Rewritten Resume")
                st.markdown(st.session_state.rewritten[res['resume_name']].replace("\n", "\n\n"))
                buf = io.BytesIO()
                buf.write(res['text'].encode())
                buf.write(b"\n\n--- Rewritten Section Below ---\n\n")
                buf.write(st.session_state.rewritten[res['resume_name']].encode())
                buf.seek(0)
                st.download_button("📅 Download Enhanced Resume", data=buf, file_name=f"enhanced_{res['resume_name']}.txt")
