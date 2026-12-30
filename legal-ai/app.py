# app.py - Legal Document Analyzer with Multi-LLM APIs & ML Risk Models
import json
import logging
import os
import re
import uuid
from datetime import datetime

from docx import Document
from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
import PyPDF2
from werkzeug.utils import secure_filename

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from llm_service import LLMService
from ml_models import LegalMLEngine

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "static"),
    template_folder=os.path.join(BASE_DIR, "templates"),
)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-in-production")
CORS(app, supports_credentials=True)

# Configuration
app.config["UPLOAD_FOLDER"] = os.path.join(BASE_DIR, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max
app.config["ALLOWED_EXTENSIONS"] = {"txt", "pdf", "docx"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "templates"), exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "static"), exist_ok=True)

# API Key (environment / .env takes precedence)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""

# Initialize ML Models & LLM Service
ml_engine = LegalMLEngine(models_dir=os.path.join(BASE_DIR, "models"))
llm_service = LLMService(
    gemini_api_key=GEMINI_API_KEY,
    default_model=os.environ.get("GEMINI_MODEL", "gemini-helium"),
)

# In-memory storage
documents = {}
sessions = {}

LEGAL_SYSTEM_INSTRUCTION = (
    "You are an expert legal document analysis assistant. Be concise, accurate, "
    "and ground answers strictly in the provided document text whenever present. "
    "Highlight risks, obligations, and key clauses clearly."
)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]


def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    try:
        with open(file_path, "rb") as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                except Exception:
                    continue
        return text.strip() or "No text could be extracted"
    except Exception as exc:
        raise Exception(f"PDF extraction failed: {exc}")


def extract_text_from_docx(file_path: str) -> str:
    try:
        doc = Document(file_path)
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts).strip() or "No text could be extracted"
    except Exception as exc:
        raise Exception(f"DOCX extraction failed: {exc}")


def extract_text_from_txt(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except UnicodeDecodeError:
        with open(file_path, "r", encoding="latin-1") as f:
            return f.read().strip()
    except Exception as exc:
        raise Exception(f"TXT extraction failed: {exc}")


def parse_bullet_points(text: str):
    items = []
    for line in text.split("\n"):
        line = line.strip()
        if line and (line.startswith("-") or line.startswith("•") or line.startswith("*") or re.match(r"^\d+\.", line)):
            clean_line = re.sub(r"^[-•*\d\.\s]+", "", line).strip()
            if clean_line:
                items.append(clean_line)
    return items[:10]


def find_relevant_documents(question: str, session_id: str | None = None, explicit_doc_id: str | None = None):
    """Locate uploaded document(s) referenced by doc_id, filename, or active session."""
    matched = []
    if explicit_doc_id and explicit_doc_id in documents:
        matched.append(documents[explicit_doc_id])

    pool_ids = sessions.get(session_id, {}).get("documents", []) if session_id and session_id in sessions else list(documents.keys())
    lower_q = question.lower()

    for doc_id in pool_ids:
        doc = documents.get(doc_id)
        if not doc or doc in matched:
            continue
        if doc["filename"].lower() in lower_q:
            matched.append(doc)

    # Also search across all docs if filename wasn't in session pool
    if not matched:
        for doc in documents.values():
            if doc["filename"].lower() in lower_q:
                matched.append(doc)

    # Fallback to most recently uploaded document in session
    if not matched and pool_ids:
        for doc_id in reversed(pool_ids):
            if doc_id in documents:
                matched.append(documents[doc_id])
                break

    return matched[:2]


def analyze_with_llm(text: str, analysis_type: str, model: str | None = None) -> dict:
    """Use configured LLM API with ML fallback."""
    prompts = {
        "summary": (
            "Provide a comprehensive summary of this legal document in 3-4 clear paragraphs. "
            "Focus on main purpose, key parties involved, and core legal provisions.\n\n"
            f"Document text:\n{text[:12000]}"
        ),
        "risks": (
            "Analyze this legal document and identify the top 5 most significant legal risks. "
            "Format each risk as a concise bullet point starting with a dash (-).\n\n"
            f"Document text:\n{text[:10000]}"
        ),
        "obligations": (
            "Extract and list all key obligations from this legal document. "
            "Format each obligation as a concise bullet point starting with a dash (-).\n\n"
            f"Document text:\n{text[:10000]}"
        ),
    }
    prompt = prompts.get(analysis_type, prompts["summary"])
    resp = llm_service.generate(prompt, model=model, system_instruction=LEGAL_SYSTEM_INSTRUCTION)
    if resp.get("success"):
        return {
            "success": True,
            "result": resp["text"],
            "model": resp.get("model"),
            "provider": resp.get("provider"),
        }
    return {"success": False, "error": resp.get("error", "LLM unavailable"), "model": "ml-fallback"}


def build_ml_chat_fallback(question: str, matched_docs: list) -> str:
    """Deterministic ML answer when no external LLM API is reachable."""
    q_low = question.lower()

    if len(matched_docs) >= 2 and "compare" in q_low:
        doc_a, doc_b = matched_docs[0], matched_docs[1]
        comp = ml_engine.compare_documents(
            doc_a.get("text", ""),
            doc_b.get("text", ""),
            doc_a["filename"],
            doc_b["filename"],
        )
        return (
            f"### ML Document Comparison\n"
            f"- **Similarity:** {comp['similarity_score']}%\n"
            f"- **{doc_a['filename']} Risk:** {comp['risk_comparison'][doc_a['filename']]['risk_level']} "
            f"({comp['risk_comparison'][doc_a['filename']]['risk_score']}/100)\n"
            f"- **{doc_b['filename']} Risk:** {comp['risk_comparison'][doc_b['filename']]['risk_level']} "
            f"({comp['risk_comparison'][doc_b['filename']]['risk_score']}/100)\n"
            f"- **Shared Clauses:** {', '.join(comp['shared_clauses']) or 'None'}\n"
            f"- **Unique to {doc_a['filename']}:** {', '.join(comp['unique_to_a']) or 'None'}\n"
            f"- **Unique to {doc_b['filename']}:** {', '.join(comp['unique_to_b']) or 'None'}\n"
            f"- **Lower Risk Document:** {comp['lower_risk_document']}"
        )

    if not matched_docs:
        return "Please upload and select a legal document first so I can run ML and LLM analysis on it."

    doc = matched_docs[0]
    risk = doc.get("risk_analysis", {})
    risks = doc.get("risks") or risk.get("risk_texts") or []
    obligations = doc.get("obligations") or []
    clauses = doc.get("clauses") or []
    terms = doc.get("legal_terms") or []
    summary = doc.get("summary") or doc.get("extractive_summary") or ""

    if "json" in q_low and "risks" in q_low and "obligations" in q_low:
        return json.dumps({
            "risks": risks[:5] or ["Standard contractual review recommended"],
            "obligations": obligations[:5] or ["Review payment, notice, and compliance obligations"],
            "risk_level": risk.get("risk_level", "Medium"),
            "risk_score": risk.get("risk_score", 0),
        })

    if "clause" in q_low:
        lines = [f"- **{c['clause']}** ({c['severity']} risk, {int(c['confidence']*100)}% conf): {c['excerpt'][:140]}" for c in clauses[:7]]
        return "### ML-Classified Key Clauses\n" + ("\n".join(lines) or "- No standard legal clauses detected.")

    if "risk" in q_low:
        lines = [f"- {r}" for r in risks[:6]]
        missing = risk.get("missing_clauses", [])
        extra = f"\n\n**Missing Important Clauses:** {', '.join(missing)}" if missing else ""
        return (
            f"### Risk Assessment: **{risk.get('risk_level', 'Low')} ({risk.get('risk_score', 0)}/100)**\n"
            + ("\n".join(lines) or "- No major risk triggers detected.")
            + extra
        )

    if "ml_summary" in q_low or "comprehensive" in q_low or "risk level" in q_low:
        return (
            f"### 1) Summary\n{summary}\n\n"
            f"### 2) Key Legal Terms\n{', '.join(terms[:12]) or 'None detected'}\n\n"
            f"### 3) Critical Clauses\n"
            + ("\n".join([f"- **{c['clause']}** ({c['severity']})" for c in clauses[:6]]) or "- None")
            + f"\n\n### 4) Risk Level\n**{risk.get('risk_level', 'Low')}** — Score: **{risk.get('risk_score', 0)}/100** "
            f"(Confidence: {int(risk.get('confidence', 0)*100)}%)"
        )

    if "important points" in q_low or "key points" in q_low:
        pts = doc.get("key_sentences") or ml_engine.extract_key_sentences(doc.get("text", ""), top_k=5)
        return "\n".join([f"- {p}" for p in pts[:5]]) or summary

    return (
        f"**{doc['filename']}** — Risk Level: **{risk.get('risk_level', 'Low')} ({risk.get('risk_score', 0)}/100)**\n\n"
        f"{summary}\n\n"
        f"*Key Terms:* {', '.join(terms[:8]) or 'N/A'}"
    )


# ------------------------------------------------------------------
# Core Routes (existing routes preserved)
# ------------------------------------------------------------------
@app.route("/")
def index():
    try:
        return render_template("index.html")
    except Exception as exc:
        logger.error("Error serving index: %s", exc)
        return "Template not found. Please ensure templates/index.html exists.", 404


@app.route("/health")
def health():
    llm_health = llm_service.get_health()
    ml_status = ml_engine.get_status()
    return jsonify({
        "status": "ok",
        "gemini": llm_health["gemini_configured"],
        "gemini_configured": llm_health["gemini_configured"],
        "gemini_model": llm_health["default_model"],
        "llm": llm_health,
        "ml": {
            "status": ml_status["status"],
            "trained": ml_status["trained"],
            "risk_model": ml_status["models"].get("risk_ensemble"),
            "clause_model": ml_status["models"].get("clause_classifier"),
        },
        "documents_count": len(documents),
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/session/init", methods=["POST"])
def init_session():
    data = request.get_json(silent=True) or {}
    client_session_id = data.get("session_id")
    session_id = client_session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = {
            "documents": [],
            "model": llm_service.default_model,
            "created": datetime.now().isoformat(),
        }
    return jsonify({
        "success": True,
        "session_id": session_id,
        "default_model": sessions[session_id].get("model", llm_service.default_model),
    })


@app.route("/upload", methods=["POST"])
def upload_file():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "File type not allowed. Upload PDF, DOCX, or TXT."}), 400

        session_id = request.form.get("session_id") or str(uuid.uuid4())
        if session_id not in sessions:
            sessions[session_id] = {
                "documents": [],
                "model": llm_service.default_model,
                "created": datetime.now().isoformat(),
            }

        filename = secure_filename(file.filename)
        file_ext = filename.rsplit(".", 1)[1].lower()
        file_id = str(uuid.uuid4())
        local_file_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{file_id}_{filename}")
        file.save(local_file_path)

        # Extract text
        if file_ext == "pdf":
            text = extract_text_from_pdf(local_file_path)
        elif file_ext == "docx":
            text = extract_text_from_docx(local_file_path)
        else:
            text = extract_text_from_txt(local_file_path)

        # Run full ML pipeline (always fast & deterministic)
        ml_result = ml_engine.analyze_document(text)
        basic_stats = ml_result["basic_stats"]
        risk_analysis = ml_result["risk_analysis"]
        clauses = ml_result["clauses"]
        legal_terms = ml_result["legal_terms"]
        key_sentences = ml_result["key_sentences"]
        importance_score = ml_result["importance_score"]
        ml_obligations = ml_result["obligations"]
        ml_summary = ml_result["extractive_summary"]

        # Optional LLM enrichment (falls back cleanly to ML outputs)
        selected_model = request.form.get("model") or sessions[session_id].get("model") or llm_service.default_model
        summary = ml_summary
        llm_model_used = "ml-fallback"
        llm_provider = "local-ml"
        risks = risk_analysis.get("risk_texts", [])
        obligations = ml_obligations

        if llm_service.gemini_client or any(
            v for k, v in llm_service.get_available_models()["providers"].items() if k != "ml_fallback"
        ):
            summary_resp = analyze_with_llm(text, "summary", model=selected_model)
            if summary_resp.get("success"):
                summary = summary_resp["result"]
                llm_model_used = summary_resp.get("model", selected_model)
                llm_provider = summary_resp.get("provider", "google")

            risks_resp = analyze_with_llm(text, "risks", model=selected_model)
            if risks_resp.get("success"):
                parsed_risks = parse_bullet_points(risks_resp["result"])
                if parsed_risks:
                    # Merge LLM risks with unique ML risk factors
                    merged = list(parsed_risks)
                    for mr in risks:
                        if mr.lower() not in " ".join(merged).lower():
                            merged.append(mr)
                    risks = merged[:8]

            obligations_resp = analyze_with_llm(text, "obligations", model=selected_model)
            if obligations_resp.get("success"):
                parsed_obl = parse_bullet_points(obligations_resp["result"])
                if parsed_obl:
                    obligations = parsed_obl

        doc_info = {
            "doc_id": file_id,
            "filename": filename,
            "type": file_ext,
            "local_path": local_file_path,
            "text": text[:50000],
            "basic_stats": basic_stats,
            "importance_score": importance_score,
            "legal_terms": legal_terms,
            "key_sentences": key_sentences,
            "key_sentences_raw": "\n".join(key_sentences),
            "clauses": clauses,
            "risk_analysis": risk_analysis,
            "summary": summary,
            "extractive_summary": ml_summary,
            "risks": risks,
            "obligations": obligations,
            "llm_model": llm_model_used,
            "llm_provider": llm_provider,
            "uploaded_at": datetime.now().isoformat(),
        }
        documents[file_id] = doc_info
        sessions[session_id]["documents"].append(file_id)

        return jsonify({
            "success": True,
            "doc_id": file_id,
            "filename": filename,
            "type": file_ext,
            "chunks": basic_stats.get("chunk_count", 1),
            "word_count": basic_stats.get("word_count", 0),
            "metadata": {
                "importance_score": importance_score,
                "legal_terms": legal_terms,
                "risk_level": risk_analysis.get("risk_level"),
                "risk_score": risk_analysis.get("risk_score"),
                "llm_model": llm_model_used,
                "llm_provider": llm_provider,
            },
            "risk_analysis": risk_analysis,
            "clauses": clauses,
        })

    except Exception as exc:
        logger.exception("Upload error: %s", exc)
        return jsonify({"error": str(exc), "success": False}), 500


@app.route("/api/documents", methods=["GET"])
def get_documents():
    session_id = request.args.get("session_id")
    if not session_id or session_id not in sessions:
        return jsonify({"documents": []})

    doc_list = []
    for doc_id in sessions[session_id]["documents"]:
        doc = documents.get(doc_id)
        if not doc:
            continue
        doc_list.append({
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "type": doc["type"],
            "importance_score": doc.get("importance_score", 0.5),
            "legal_terms": doc.get("legal_terms", []),
            "chunks": doc["basic_stats"].get("chunk_count", 1),
            "word_count": doc["basic_stats"].get("word_count", 0),
            "risk_level": doc.get("risk_analysis", {}).get("risk_level", "Low"),
            "risk_score": doc.get("risk_analysis", {}).get("risk_score", 0),
            "uploaded_at": doc["uploaded_at"],
        })

    return jsonify({"documents": doc_list})


@app.route("/api/documents/<doc_id>", methods=["GET"])
def get_document(doc_id):
    doc = documents.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404

    return jsonify({
        "success": True,
        "document": {
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "type": doc["type"],
            "summary": doc.get("summary", ""),
            "risks": doc.get("risks", []),
            "obligations": doc.get("obligations", []),
            "legal_terms": doc.get("legal_terms", []),
            "key_sentences": doc.get("key_sentences_raw", ""),
            "clauses": doc.get("clauses", []),
            "basic_stats": doc.get("basic_stats", {}),
            "importance_score": doc.get("importance_score", 0.5),
            "risk_analysis": doc.get("risk_analysis", {}),
            "llm_model": doc.get("llm_model", "ml-fallback"),
            "llm_provider": doc.get("llm_provider", "local-ml"),
        },
    })


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    try:
        if doc_id in documents:
            local_path = documents[doc_id].get("local_path")
            if local_path and os.path.exists(local_path):
                os.remove(local_path)
            for session in sessions.values():
                if doc_id in session["documents"]:
                    session["documents"].remove(doc_id)
            del documents[doc_id]
        return jsonify({"success": True})
    except Exception as exc:
        logger.error("Delete error: %s", exc)
        return jsonify({"error": str(exc), "success": False}), 500


@app.route("/api/documents/<doc_id>/analyze", methods=["GET"])
def analyze_document(doc_id):
    doc = documents.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404

    # Recompute risk analysis if somehow missing
    risk_analysis = doc.get("risk_analysis") or ml_engine.predict_risk(doc.get("text", ""))
    clauses = doc.get("clauses") or ml_engine.classify_clauses(doc.get("text", ""))
    legal_terms = doc.get("legal_terms", [])
    basic_stats = doc.get("basic_stats", {})

    return jsonify({
        "success": True,
        "legal_terms": {"result": "\n".join(legal_terms)},
        "key_sentences": {"result": doc.get("key_sentences_raw", "")},
        "risk_analysis": risk_analysis,
        "risks": doc.get("risks", []),
        "obligations": doc.get("obligations", []),
        "clauses": clauses,
        "basic_stats": basic_stats,
        "metadata": {
            "importance_score": doc.get("importance_score", 0.5),
            "chunks": basic_stats.get("chunk_count", 1),
            "word_count": basic_stats.get("word_count", 0),
            "risk_level": risk_analysis.get("risk_level", "Low"),
            "risk_score": risk_analysis.get("risk_score", 0),
            "llm_model": doc.get("llm_model", "ml-fallback"),
            "ml_model": risk_analysis.get("model"),
        },
    })


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("message") or data.get("prompt") or "").strip()
    session_id = data.get("session_id")
    doc_id = data.get("doc_id")
    requested_model = data.get("model") or sessions.get(session_id, {}).get("model")

    if not question:
        return jsonify({"error": "No question provided"}), 400

    matched_docs = find_relevant_documents(question, session_id=session_id, explicit_doc_id=doc_id)

    # Build grounded context block from uploaded document(s)
    context_parts = []
    for doc in matched_docs:
        risk = doc.get("risk_analysis", {})
        context_parts.append(
            f"--- DOCUMENT: {doc['filename']} (Risk: {risk.get('risk_level', 'Unknown')} {risk.get('risk_score', 0)}/100) ---\n"
            f"{doc.get('text', '')[:12000]}"
        )
    context_block = "\n\n".join(context_parts)

    prompt = (
        f"Context documents:\n{context_block}\n\nUser request:\n{question}"
        if context_block
        else question
    )

    resp = llm_service.generate(
        prompt,
        model=requested_model,
        system_instruction=LEGAL_SYSTEM_INSTRUCTION,
    )

    if resp.get("success"):
        return jsonify({
            "success": True,
            "response": resp["text"],
            "model": resp.get("model"),
            "provider": resp.get("provider"),
            "documents_used": [d["filename"] for d in matched_docs],
        })

    # Clean ML fallback so the UI always gets a grounded response
    fallback_answer = build_ml_chat_fallback(question, matched_docs)
    return jsonify({
        "success": True,
        "response": fallback_answer,
        "model": "ml-fallback",
        "provider": "local-ml",
        "fallback": True,
        "documents_used": [d["filename"] for d in matched_docs],
    })


# ------------------------------------------------------------------
# New API Endpoints (LLM Models, ML Risk, Clauses, Compare, Embeddings)
# ------------------------------------------------------------------
@app.route("/api/models", methods=["GET"])
def get_models():
    """Return available LLM and ML models and provider configuration."""
    return jsonify({
        "success": True,
        "llm": llm_service.get_available_models(),
        "ml": ml_engine.get_status(),
    })


@app.route("/api/models/select", methods=["POST"])
def select_model():
    """Select active LLM model globally or for a session."""
    data = request.get_json(silent=True) or {}
    model_name = (data.get("model") or "").strip()
    session_id = data.get("session_id")

    if not model_name:
        return jsonify({"error": "Model name is required"}), 400

    available = {m["id"] for m in llm_service.get_available_models()["models"]}
    if model_name not in available:
        return jsonify({"error": f"Unknown model '{model_name}'", "available": sorted(available)}), 400

    if session_id:
        if session_id not in sessions:
            sessions[session_id] = {"documents": [], "model": model_name, "created": datetime.now().isoformat()}
        else:
            sessions[session_id]["model"] = model_name
    else:
        llm_service.set_default_model(model_name)

    return jsonify({"success": True, "selected_model": model_name})


@app.route("/api/ml/status", methods=["GET"])
def ml_status():
    return jsonify({"success": True, **ml_engine.get_status()})


@app.route("/api/documents/<doc_id>/risk", methods=["GET"])
def get_document_risk(doc_id):
    """Dedicated endpoint returning ML risk level & chart dataset for a document."""
    doc = documents.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404

    risk_analysis = doc.get("risk_analysis") or ml_engine.predict_risk(doc.get("text", ""))
    return jsonify({
        "success": True,
        "doc_id": doc_id,
        "filename": doc["filename"],
        "risk_analysis": risk_analysis,
    })


@app.route("/api/documents/<doc_id>/clauses", methods=["GET"])
def get_document_clauses(doc_id):
    doc = documents.get(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404
    clauses = doc.get("clauses") or ml_engine.classify_clauses(doc.get("text", ""))
    return jsonify({"success": True, "doc_id": doc_id, "clauses": clauses})


@app.route("/api/risk/analyze", methods=["POST"])
def analyze_risk_text():
    """Score arbitrary legal text with the ML risk ensemble (+ optional LLM notes)."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    use_llm = bool(data.get("use_llm", False))

    if not text:
        return jsonify({"error": "Text is required"}), 400

    risk_analysis = ml_engine.predict_risk(text)
    clauses = ml_engine.classify_clauses(text)
    result = {
        "success": True,
        "risk_analysis": risk_analysis,
        "clauses": clauses,
        "legal_terms": ml_engine.extract_legal_terms(text),
    }

    if use_llm:
        llm_resp = analyze_with_llm(text, "risks", model=data.get("model"))
        result["llm_risks"] = llm_resp

    return jsonify(result)


@app.route("/api/documents/compare", methods=["POST"])
def compare_documents():
    """Compare two uploaded documents via ML cosine similarity + clause diff + LLM."""
    data = request.get_json(silent=True) or {}
    doc_id_a = data.get("doc_id_a")
    doc_id_b = data.get("doc_id_b")

    if doc_id_a not in documents or doc_id_b not in documents:
        return jsonify({"error": "Both doc_id_a and doc_id_b must reference valid uploaded documents"}), 400

    doc_a = documents[doc_id_a]
    doc_b = documents[doc_id_b]
    ml_comp = ml_engine.compare_documents(
        doc_a.get("text", ""),
        doc_b.get("text", ""),
        doc_a["filename"],
        doc_b["filename"],
    )

    llm_summary = None
    prompt = (
        f"Compare these two legal documents concisely:\n"
        f"1. {doc_a['filename']}:\n{doc_a.get('text', '')[:6000]}\n\n"
        f"2. {doc_b['filename']}:\n{doc_b.get('text', '')[:6000]}\n\n"
        f"ML cosine similarity: {ml_comp['similarity_score']}%. "
        f"Highlight structure, risk differences, missing clauses, and which is safer."
    )
    resp = llm_service.generate(prompt, model=data.get("model"), system_instruction=LEGAL_SYSTEM_INSTRUCTION)
    if resp.get("success"):
        llm_summary = resp["text"]

    return jsonify({
        "success": True,
        "comparison": ml_comp,
        "llm_analysis": llm_summary,
        "model": resp.get("model", "ml-fallback"),
    })


@app.route("/api/embeddings", methods=["POST"])
def create_embeddings():
    """Generate text embeddings via Gemini embedding model."""
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    model = data.get("model") or "gemini-embedding-001"
    if not text:
        return jsonify({"error": "Text is required"}), 400
    emb = llm_service.embed(text, model=model)
    status = 200 if emb.get("success") else 503
    return jsonify(emb), status


@app.route("/static/<path:path>")
def serve_static(path):
    return send_from_directory(app.static_folder, path)


if __name__ == "__main__":
    llm_info = llm_service.get_health()
    ml_info = ml_engine.get_status()
    print("=" * 70)
    print("🚀 LEGAL DOCUMENT ANALYZER (MULTI-LLM + ML RISK ENGINE)")
    print("=" * 70)
    print(f"\n🌐 URL: http://localhost:5000")
    print(f"🤖 LLM Default: {llm_info['default_model']} (SDK: {llm_info['sdk']})")
    print(f"   Active Providers: {', '.join(llm_info['active_providers']) or 'local ML fallback only'}")
    print(f"🧠 ML Engine: {ml_info['status']} ({ml_info['models'].get('risk_ensemble')})")
    print("=" * 70)
    app.run(debug=True, host="0.0.0.0", port=5000)
