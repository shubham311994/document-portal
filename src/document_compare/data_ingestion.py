from datetime import datetime
import os
import sys
import uuid
from pathlib import Path

import fitz

from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException


class DocumentIngestion:
    def __init__(self, base_dir: str = "data\document_compare", session_id=None):
        self.log = CustomLogger().get_logger(__name__)
        self.base_dir = Path(base_dir)
        self.session_id = (
            session_id
            or f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        self.session_path = self.base_dir / self.session_id
        self.session_path.mkdir(parents=True, exist_ok=True)
        self.log.info(
            "DocumentIngestion initialized",
            session_id=self.session_id,
            session_path=str(self.session_path),
        )

    def save_uploaded_file(self, reference_file, actual_file):
        try:
            ref_path = self.session_path / reference_file.name
            act_path = self.session_path / actual_file.name

            if not str(ref_path).endswith(".pdf") or not str(act_path).endswith(".pdf"):
                raise TypeError("Invalid file type. Only PDF files are allowed.")

            with open(ref_path, "wb") as f:
                f.write(reference_file.getbuffer())

            with open(act_path, "wb") as f:
                f.write(actual_file.getbuffer())

            self.log.info(
                "Files saved successfully",
                ref_path=str(ref_path),
                act_path=str(act_path),
                session=self.session_id,
            )

            return ref_path, act_path
        except Exception as e:
            self.log.error("Error saving uploaded file", error=str(e))
            raise DocumentPortalException("Failed to save uploaded file", sys)

    def read_pdf(self, pdf_path: Path) -> str:
        try:
            self.log.info("Reading PDF file", pdf_path=str(pdf_path))
            with fitz.open(pdf_path) as doc:
                if doc.is_encrypted:
                    raise ValueError("PDF is encrypted and cannot be read.")

                text_chunks = []
                self.log.info("PDF opened successfully", page_count=doc.page_count)
                for page_num in range(doc.page_count):
                    page = doc.load_page(page_num)
                    text = page.get_text()
                    if text.strip():
                        text_chunks.append(f"\n-- Page {page_num + 1} ---\n{text}")
            self.log.info(
                "PDF read successfully",
                pdf_path=str(pdf_path),
                page_count=len(text_chunks),
            )
            return "\n".join(text_chunks)

        except Exception as e:
            self.log.error("Error reading PDF file", error=str(e))
            raise DocumentPortalException("Failed to read PDF file", sys)

    def combine_documents(self) -> str:
        """Combine the text of two documents into a single string."""
        try:
            doc_parts = []

            for filename in sorted(self.session_path.iterdir()):
                if filename.is_file() and filename.suffix.lower() == ".pdf":
                    content = self.read_pdf(filename)
                    doc_parts.append(f"Document: {filename}\n{content}")
            combined_document = "\n\n".join(doc_parts)
            self.log.info(
                "Documents combined successfully",
                count=len(doc_parts),
                session=self.session_id,
            )

            return combined_document

        except Exception as e:
            self.log.error("Error combining documents", error=str(e))
            raise DocumentPortalException("Failed to combine documents", sys)

    def clean_old_sessions(self, keep_latest: int = 3):
        """Delete session directories older than a specified number of days."""
        try:
            session_folders = sorted(
                [f for f in self.base_dir.iterdir() if f.is_dir()], reverse=True
            )
            for folder in session_folders[keep_latest:]:
                for file in folder.iterdir():
                    file.unlink()
                folder.rmdir()
                self.log.info("Old sessions folder deleted", path=str(folder))
            self.log.info("Old sessions cleaned successfully", kept=keep_latest)

        except Exception as e:
            self.log.error("Error cleaning old sessions", error=str(e))
            raise DocumentPortalException("Failed to clean old sessions", sys)
