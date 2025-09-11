import os
from pathlib import Path
from io import BytesIO
import fitz
import uuid
from datetime import datetime
from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException


class DocumentHandler:
    """Class to handle document operations such as reading and writing documents.
    Automatically logs all operations and supports session-based settings."""

    def __init__(self, data_dir=None, session_id=None):
        try:
            self.log = CustomLogger().get_logger(__name__)
            self.data_dir = data_dir or os.getenv(
                "DOCUMENT_STORAGE_PATH",
                os.path.join(os.getcwd(), "data", "document_analysis"),
            )
            self.session_id = (
                session_id
                or f"session_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{str(uuid.uuid4().hex[:8])}"
            )

            # create a base session directory if it doesn't exist
            self.session_path = os.path.join(self.data_dir, self.session_id)
            os.makedirs(self.session_path, exist_ok=True)

            self.log.info(
                "PDFHandler initialized",
                session_id=self.session_id,
                session_path=self.session_path,
            )
        except Exception as e:
            self.log.error("Error initializing DocumentHandler", error=str(e))
            raise DocumentPortalException("Failed to initialize DocumentHandler") from e

    def save_pdf(self, uploaded_file) -> str:
        """Save the uploaded PDF file to the session directory.

        Args:
            uploaded_file (_type_): File-like object containing the PDF data.

        Raises:
            DocumentPortalException: If the file is not a valid PDF or cannot be saved.

        Returns:
            str: Path to the saved PDF file.
        """
        try:
            filename = os.path.basename(uploaded_file.name)
            if not filename.lower().endswith(".pdf"):
                raise DocumentPortalException(
                    "Invalid file type. Only PDF files are allowed."
                )
            filename = f"document_{self.session_id}.pdf"
            save_path = os.path.join(self.session_path, filename)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            self.log.info("PDF saved successfully", filename=filename, path=save_path)
            return save_path
        except Exception as e:
            self.log.error("Error saving PDF", error=str(e))
            raise DocumentPortalException("Failed to save PDF", e) from e

    def read_pdf(self, pdf_path: str) -> str:
        """Read the content of a PDF file and return it as a string.

        Args:
            pdf_path (str): Path to the PDF file.

        Raises:
            DocumentPortalException: If the PDF cannot be read.

        Returns:
            str: Content of the PDF file as a string.
        """
        try:
            text_chunks = []
            with fitz.open(pdf_path) as doc:
                for page_num, page in enumerate(doc, start=1):
                    text_chunks.append(f"\n-- Page {page_num} ---\n{page.get_text()}")
            text = "\n".join(text_chunks)
            self.log.info(
                "PDF read successfully", pdf_path=pdf_path, session_id=self.session_id
            )
            return text
        except Exception as e:
            self.log.error("Error reading PDF", error=str(e))
            raise DocumentPortalException("Failed to read PDF", e) from e


if __name__ == "__main__":
    pdf_path = Path(
        "C:\\Workspace\\LLMOps\\document-portal\\data\\document_analysis\\NIPS-2017-attention-is-all-you-need-Paper.pdf"
    )

    class DummyFile:
        def __init__(self, file_path):
            self.name = Path(file_path).name
            self._file_path = file_path

        def getbuffer(self):
            return open(self._file_path, "rb").read()

    dummy_pdf = DummyFile(pdf_path)
    handler = DocumentHandler(session_id="test_session")

    try:
        saved_path = handler.save_pdf(dummy_pdf)
        print(f"PDF saved at: {saved_path}")

        content = handler.read_pdf(saved_path)
        print(f"PDF content read successfully, length: {len(content)} characters")
        print(content[:500])  # Print first 500 characters for brevity
    except Exception as e:
        print(f"Error: {e}")

    print(f"Session ID: {handler.session_id}")

    print(f"Session Path: {handler.session_path}")
