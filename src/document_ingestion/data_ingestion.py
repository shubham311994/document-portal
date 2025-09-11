from __future__ import annotations
import os
from pydoc import text
import sys
import json
import uuid
import hashlib
import shutil
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Iterable

import fitz
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import (
    Docx2txtLoader,
    TextLoader,
)
from langchain_community.vectorstores import FAISS

from utils.model_loader import ModelLoader
from utils.file_io import _generate_session_id, save_uploaded_files
from utils.document_ops import (
    load_documents,
    concat_for_analysis,
    concat_for_comparison,
)
from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# FAISS Manager to handle vector store operations


class FaissManager:
    """
    FAISS Manager to handle vector store operations
    """

    def __init__(self, index_dir: Path, model_loader: Optional[ModelLoader] = None):
        """Initialize the FAISS Manager.

        Args:
            index_dir (Path): The directory where the FAISS index is stored.
            model_loader (Optional[ModelLoader], optional): A ModelLoader instance to load embeddings. Defaults to None.
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_path = self.index_dir / "ingested_metadata.json"
        self._meta: Dict[str, Any] = {"rows": {}}

        if self.metadata_path.exists():
            try:
                self._meta = json.loads(
                    self.metadata_path.read_text(encoding="utf-8") or {"rows": {}}
                )
            except Exception as e:
                self._meta = {"rows": {}}

        self.model_loader = model_loader or ModelLoader()
        self.embedding_model = self.model_loader.load_embeddings()

        self.vector_store: Optional[FAISS] = None

    def _exists(self) -> bool:
        """Check if the FAISS index exists.

        Returns:
            bool: True if the index exists, False otherwise.
        """
        return (self.index_dir / "index.faiss").exists() and (
            self.index_dir / "index.pkl"
        ).exists()

    @staticmethod
    def _fingerprint(text: str, meta_data: Dict[str, Any]) -> str:
        """Generate a unique fingerprint for a document.

        Args:
            text (str): The content of the document.
            meta_data (Dict[str, Any]): Metadata associated with the document.

        Returns:
            str: A unique fingerprint for the document.
        """
        src = meta_data.get("source") or meta_data.get("file_path")
        rid = meta_data.get("row_id")

        if src is not None:
            return f"{src}::{'' if rid is None else rid}"

        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _save_metadata(self):
        """
        Save the metadata to a JSON file.
        """
        self.metadata_path.write_text(
            json.dumps(self._meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add_documents(self, documents: List[Document]) -> int:
        """Add documents to the FAISS index.

        Args:
            documents (List[Document]): The documents to add.

        Returns:
            int: The number of documents added.
        """
        if self.vector_store is None:
            return RuntimeError("Call load_or_create before add_documents_idempotent")

        new_docs: List[Document] = []

        for doc in documents:
            key = self._fingerprint(doc.page_content, doc.metadata or {})
            if key in self._meta["rows"]:
                continue
            self._meta["rows"][key] = True
            new_docs.append(doc)

        if new_docs:
            self.vector_store.add_documents(new_docs)
            self.vector_store.save_local(str(self.index_dir))
            self._save_metadata()

        return len(new_docs)

    def load_or_create(
        self, texts: List[str] = None, meta_data: List[Dict[str]] = None
    ):
        """Load or create the FAISS index."""

        if self._exists():
            self.vector_store = FAISS.load_local(
                str(self.index_dir),
                embeddings=self.embedding_model,
                allow_dangerous_deserialization=True,
            )

            return self.vector_store

        if not texts:
            raise DocumentPortalException(
                "No existing index found and no texts provided to create one.", sys
            )

        self.vector_store = FAISS.from_texts(
            texts=texts,
            embedding=self.embedding_model,
            metadatas=meta_data or [],
        )
        self.vector_store.save_local(str(self.index_dir))

        return self.vector_store


class ChatIngestion:
    def __init__(
        self,
        temp_base: str = "data",
        faiss_base: str = "faiss",
        use_session_dirs: bool = True,
        session_id: Optional[str] = None,
    ):
        try:
            self.log = CustomLogger().get_logger(__name__)
            self.model_loader = ModelLoader()

            self.use_session = use_session_dirs
            self.session_id = session_id or _generate_session_id()

            self.temp_base = Path(temp_base)
            self.temp_base.mkdir(parents=True, exist_ok=True)

            self.faiss_base = Path(faiss_base)
            self.faiss_base.mkdir(parents=True, exist_ok=True)

            self.temp_dir = self._resolve_dir(self.temp_base)
            self.faiss_dir = self._resolve_dir(self.faiss_base)

            self.log.info(
                "ChatIngestion initialized",
                temp_dir=str(self.temp_dir),
                faiss_dir=str(self.faiss_dir),
                session_id=session_id,
                sessionized=self.use_session,
            )

        except Exception as e:
            self.log.error("Error initializing ChatIngestion", error=str(e))
            raise DocumentPortalException(
                "Failed to initialize ChatIngestion", e
            ) from e

    def _resolve_dir(self, base: Path):
        if self.use_session:
            directory = base / self.session_id
            directory.mkdir(parents=True, exist_ok=True)

            return directory

        return base

    def _split(
        self,
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[Document]:
        """Split documents into smaller chunks.

        Args:
            documents (List[Document]): The documents to split.
            chunk_size (int, optional): The size of each chunk. Defaults to 1000.
            chunk_overlap (int, optional): The overlap between chunks. Defaults to 200.

        Returns:
            List[Document]: The list of split documents.
        """
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            split_docs = text_splitter.split_documents(documents)
            self.log.info(
                "Documents split successfully",
                original_count=len(documents),
                split_count=len(split_docs),
            )

            return split_docs

        except Exception as e:
            self.log.error("Error splitting documents", error=str(e))
            raise DocumentPortalException("Failed to split documents", e) from e

    def build_retriever(
        self,
        uploaded_files: Iterable,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        k: int = 5,
    ):
        try:
            paths = save_uploaded_files(uploaded_files, self.temp_dir)
            docs = load_documents(paths)
            if not docs:
                raise ValueError("No valid documents found for ingestion.")
            split_docs = self._split(docs, chunk_size, chunk_overlap)

            faiss_manager = FaissManager(self.faiss_dir, self.model_loader)

            texts = [c.page_content for c in split_docs]
            meta_data = [c.metadata for c in split_docs]

            try:
                vector_stores = faiss_manager.load_or_create(
                    texts=texts, meta_data=meta_data
                )
            except Exception as e:
                vector_stores = faiss_manager.load_or_create(
                    texts=texts, meta_data=meta_data
                )

            added = faiss_manager.add_documents(split_docs)
            self.log.info(
                "FAISS retriever built successfully",
                total_documents=len(split_docs),
                added_documents=added,
                faiss_dir=str(self.faiss_dir),
            )

            return vector_stores.as_retriever(
                search_type="similarity", search_kwargs={"k": k}
            )

        except Exception as e:
            self.log.error("Error building FAISS retriever", error=str(e))
            raise DocumentPortalException("Failed to build FAISS retriever", e) from e


class DocumentHandler:
    def __init__(
        self, data_dir: Optional[str] = None, session_id: Optional[str] = None
    ):
        self.log = CustomLogger().get_logger(__name__)
        self.data_dir = data_dir or os.getenv(
            "DATA_STORAGE_PATH", os.path.join(os.getcwd(), "data", "document_analysis")
        )
        self.session_id = session_id or _generate_session_id("session")
        self.session_path = os.path.join(self.data_dir, self.session_id)
        os.makedirs(self.session_path, exist_ok=True)

        self.log.info(
            "DocumentHandler initialized with session path",
            session_id=self.session_id,
            session_path=self.session_path,
        )

    def save_pdf(self, uploaded_file) -> str:
        try:
            filename = os.path.basename(uploaded_file.name)
            if not filename.lower().endswith(".pdf"):
                raise ValueError("Invalid file type. Only PDF files are supported.")
            save_path = os.path.join(self.session_path, filename)
            with open(save_path, "wb") as f:
                if hasattr(uploaded_file, "read"):
                    f.write(uploaded_file.read())
                else:
                    f.write(uploaded_file.getbuffer())
                self.log.info(
                    "PDF file saved successfully",
                    filename=filename,
                    save_path=save_path,
                    session_id=self.session_id,
                )

            return save_path

        except Exception as e:
            self.log.error(
                "Error saving PDF file", error=str(e), session_id=self.session_id
            )
            raise DocumentPortalException("Failed to save PDF file", e) from e

    def read_pdf(self, pdf_path: str) -> str:
        try:
            text_chunks = []
            with fitz.open(pdf_path) as doc:
                for page_num in range(doc.page_count):
                    page = doc.load_page(page_num)
                    text_chunks.append(
                        f"--- Page {page_num + 1} ---\n {page.get_text()}\n"
                    )
                text = "\n".join(text_chunks)
            self.log.info(
                "PDF file read successfully",
                pdf_path=pdf_path,
                session_id=self.session_id,
                pages=len(text_chunks),
            )

            return text

        except Exception as e:
            self.log.error(
                "Error reading PDF file", error=str(e), session_id=self.session_id
            )
            raise DocumentPortalException("Failed to read PDF file", sys) from e


class DocumentComparator:
    def __init__(
        self, base_dir: str = "data/document_compare", session_id: Optional[str] = None
    ):
        self.log = CustomLogger().get_logger(__name__)
        self.base_dir = Path(base_dir)
        self.session_id = session_id or _generate_session_id("session")
        self.session_path = self.base_dir / self.session_id
        self.session_path.mkdir(parents=True, exist_ok=True)

        self.log.info(
            "DocumentComparator initialized with session path",
            session_id=self.session_id,
            session_path=str(self.session_path),
        )

    def save_uploaded_files(self, reference_file, actual_file):
        try:
            ref_path = self.session_path / reference_file.name
            act_path = self.session_path / actual_file.name

            for f_obj, out in ((reference_file, ref_path), (actual_file, act_path)):
                if not f_obj.name.lower().endswith(".pdf"):
                    raise ValueError(
                        "Unsupported file type. Only PDF files are supported."
                    )
                with open(out, "wb") as f:
                    if hasattr(f_obj, "read"):
                        f.write(f_obj.read())
                    else:
                        f.write(f_obj.getbuffer())
            self.log.info(
                "Uploaded files saved successfully",
                reference_file=str(ref_path),
                actual_file=str(act_path),
                session_id=self.session_id,
            )

            return ref_path, act_path
        except Exception as e:
            self.log.error(
                "Error saving PDF files", error=str(e), session_id=self.session_id
            )
            raise DocumentPortalException("Error Saving Files", sys) from e

    def read_pdf(self, pdf_path: Path) -> str:
        try:
            with fitz.open(pdf_path) as doc:
                if doc.is_encrypted:
                    raise ValueError(
                        f"Encrypted PDF files are not supported: {pdf_path.name}"
                    )
                text_chunks = []
                for page_num in range(doc.page_count):
                    page = doc.load_page(page_num)
                    text_chunks.append(
                        f"--- Page {page_num + 1} ---\n {page.get_text()}\n"
                    )
                self.log.info(
                    "PDF file read successfully",
                    pdf_path=str(pdf_path),
                    session_id=self.session_id,
                    pages=len(text_chunks),
                )
                text = "\n".join(text_chunks)

            return text

        except Exception as e:
            self.log.error(
                "Error reading PDF file", error=str(e), session_id=self.session_id
            )
            raise DocumentPortalException("Failed to read PDF file", sys) from e

    def combine_documents(self):
        try:
            doc_parts = []
            for file in sorted(self.session_path.iterdir()):
                if file.is_file() and file.suffix.lower() == ".pdf":
                    content = self.read_pdf(file)
                    doc_parts.append(f"Document: {file.name}\n{content}")
            combined_text = "\n\n".join(doc_parts)
            self.log.info(
                "PDF files combined successfully",
                session_id=self.session_id,
                total_documents=len(doc_parts),
            )
            return combined_text
        except Exception as e:
            self.log.error(
                "Error combining PDF files", error=str(e), session_id=self.session_id
            )
            raise DocumentPortalException("Error Combining Files", sys) from e

    def clean_old_sessions(self, keep_days: int = 3):
        try:
            session = sorted(
                [f for f in self.base_dir.iterdir() if f.is_dir()], reverse=True
            )
            for folder in session[keep_days:]:
                shutil.rmtree(folder, ignore_errors=True)
                self.log.info(
                    "Old session folder removed",
                    folder=str(folder),
                    session_id=self.session_id,
                )

        except Exception as e:
            self.log.error(
                "Error cleaning old sessions", error=str(e), session_id=self.session_id
            )
            raise DocumentPortalException("Error Cleaning Sessions", sys) from e
