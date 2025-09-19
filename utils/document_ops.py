from __future__ import annotations
from pathlib import Path
import re
from typing import Iterable, List

from fastapi import UploadFile

from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader

from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

log = CustomLogger().get_logger(__name__)


def load_documents(file_paths: Iterable[Path]) -> List[Document]:
    documents: List[Document] = []
    try:
        for path in file_paths:
            extension = path.suffix.lower()
            if extension == ".pdf":
                loader = PyPDFLoader(str(path))
            elif extension == ".docx":
                loader = Docx2txtLoader(str(path))
            elif extension == ".txt":
                loader = TextLoader(str(path), encoding="utf-8")
            else:
                log.warning(
                    "Unsupported file type skipped", extension=extension, file=str(path)
                )
                continue
            documents.extend(loader.load())

        log.info("Document loaded", file=str(path), num_pages=len(documents))

        return documents

    except Exception as e:
        log.error("Error loading documents", error=str(e))
        raise DocumentPortalException("Failed to load documents") from e


def concat_for_analysis(docs: List[Document]) -> str:
    """Concatenate document contents for analysis.

    Args:
        docs (List[Document]): The list of documents to concatenate.

    Returns:
        str: The concatenated document contents.
    """
    parts = []
    for doc in docs:
        src = doc.metadata.get("source") or doc.metadata.get("file_path") or "unknown"
        parts.append(f"\n--- SOURCE: {src} ---- \n Content:\n{doc.page_content}")

    return "\n".join(parts)


def concat_for_comparison(ref_docs: List[Document], act_docs: List[Document]) -> str:
    left = concat_for_analysis(ref_docs)
    right = concat_for_analysis(act_docs)

    return f"<<<REFERENCE>>>\n{left}\n<<<ACTUAL>>>\n{right}\n<<<END>>>"


class FastAPIFileAdapter:
    """Adapt FastAPI UploadFile -> .name + .getbuffer() API"""

    def __init__(self, uf: UploadFile):
        self._uf = uf
        self.name = uf.filename

    def getbuffer(self) -> bytes:
        self._uf.file.seek(0)
        return self._uf.file.read()


def read_pdf_via_handler(handler, path: str) -> str:
    if hasattr(handler, "read_pdf"):
        return handler.read_pdf(path)
    if hasattr(handler, "read_"):
        return handler.read_(path)

    raise RuntimeError("Handler does not have either read_pdf or read_ method")
