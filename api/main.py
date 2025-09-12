import os
from typing import Any, Dict, List, Optional

from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.document_ingestion.data_ingestion import (
    DocumentHandler,
    DocumentComparator,
    ChatIngestion,
    FaissManager,
)
from src.document_analyser.data_analysis import DocumentAnalyzer
from src.document_compare.document_compare import DocumentComparisonLLM
from src.document_chat.retrieval import ConversationalRAG
from logger.custom_logger import CustomLogger

log = CustomLogger().get_logger(__name__)


FAISS_BASE = os.getenv("FAISS_BASE", "faiss_index")
UPLOAD_BASE = os.getenv("UPLOAD_BASE", "data")
FAISS_INDEX_NAME = os.getenv("FAISS_INDEX_NAME", "index")


class FastAPIFileAdapter:
    """Adapt FastAPI UploadFile -> .name + .getbuffer() API"""

    def __init__(self, uf: UploadFile):
        self._uf = uf
        self.name = uf.filename

    def getbuffer(self) -> bytes:
        self._uf.file.seek(0)
        return self._uf.file.read()


def _read_pdf_via_handler(handler, path: str) -> str:
    if hasattr(handler, "read_pdf"):
        return handler.read_pdf(path)
    if hasattr(handler, "read_"):
        return handler.read_(path)

    raise RuntimeError("Handler does not have either read_pdf or read_ method")


app = FastAPI(title="Document Portal API", version="0.1")
BASE_DIR = Path(__file__).resolve().parent.parent
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
async def serve_ui(request: Request):
    response = templates.TemplateResponse("index.html", {"request": request})
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
async def health_check() -> Dict[str, str]:
    return JSONResponse(content={"status": "healthy"})


@app.post("/analyze")
async def analyze_document(file: UploadFile = File(...)) -> Any:
    try:
        document_handler = DocumentHandler()
        saved_path = document_handler.save_pdf(FastAPIFileAdapter(file))
        text = _read_pdf_via_handler(document_handler, saved_path)

        analyzer = DocumentAnalyzer()
        result = analyzer.analyze_document(text)

        return JSONResponse(content=result)

    except HTTPException as http_exc:
        raise http_exc

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@app.post("/compare")
async def compare_documents(
    reference: UploadFile = File(...), actual: UploadFile = File(...)
) -> Any:
    try:
        log.info("Starting document comparison")
        document_compare = DocumentComparator()
        ref_path, act_path = document_compare.save_uploaded_files(
            FastAPIFileAdapter(reference), FastAPIFileAdapter(actual)
        )
        log.info(
            "Files saved for comparison", reference_path=ref_path, actual_path=act_path
        )
        _ = ref_path, act_path
        combined_text = document_compare.combine_documents()
        log.info("Documents combined successfully", combined_length=len(combined_text))
        comparer = DocumentComparisonLLM()
        comparison_df = comparer.compare_documents(combined_text)

        return {
            "rows": comparison_df.to_dict(orient="records"),
            "session_id": document_compare.session_id,
        }

    except HTTPException as http_exc:
        raise http_exc

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison failed: {e}")


@app.post("/chat/index")
async def chat_build_index(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Form(None),
    use_session_dirs: bool = Form(True),
    chunk_size: int = Form(1024),
    chunk_overlap: int = Form(200),
    k: int = Form(5),
) -> Any:
    try:
        wrapped = [FastAPIFileAdapter(f) for f in files]
        chat_ingestion = ChatIngestion(
            temp_base=UPLOAD_BASE,
            faiss_base=FAISS_BASE,
            use_session_dirs=use_session_dirs,
            session_id=session_id or None,
        )
        chat_ingestion.build_retriever(
            wrapped, chunk_size=chunk_size, chunk_overlap=chunk_overlap, k=k
        )

        return {
            "session_id": chat_ingestion.session_id,
            "k": k,
            "use_session_dirs": use_session_dirs,
        }

    except HTTPException as http_exc:
        raise http_exc

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e}")


@app.post("/chat/query")
async def chat_query_index(
    question: str = Form(...),
    session_id: Optional[str] = Form(None),
    use_session_dirs: bool = Form(True),
    k: int = Form(5),
) -> Any:
    try:
        if use_session_dirs and not session_id:
            raise HTTPException(
                status_code=400,
                detail="session_id is required when use_session_dirs is True",
            )

        # Prepare the FAISS index path
        index_dir = (
            os.path.join(FAISS_BASE, session_id) if use_session_dirs else FAISS_BASE
        )
        if not os.path.exists(index_dir):
            raise HTTPException(
                status_code=404, detail="FAISS index not found for the given session_id"
            )

        # Initialize LCEL-style RAG pipeline
        rag = ConversationalRAG(session_id=session_id)
        rag.load_retriever_from_faiss(index_dir)

        # Optional: For now we pass empty chat history
        response = rag.invoke(user_input=question, chat_history=[])

        return {
            "answer": response,
            "session_id": session_id,
            "k": k,
            "engine": "LCEL-RAG",
        }

    except HTTPException as http_exc:
        raise http_exc

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")


# command for executing the fast api
# uvicorn api.main:app --port 8080 --reload
# uvicorn api.main:app --host 0.0.0.0 --port 8080 --reloa
