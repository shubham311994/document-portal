import sys
from pathlib import Path
from datetime import datetime, timezone
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader

from exceptions.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger
from utils.model_loader import ModelLoader


class DocumentIngestor:
    """Ingests documents from various file types into the system.

    Raises:
        DocumentPortalException: If an error occurs during ingestion.
        DocumentPortalException: If the document is invalid.
        DocumentPortalException: If the document is too large.
        DocumentPortalException: If the document type is unsupported.

    Returns:
        list: List of ingested documents.
    """

    SUPPORTED_FILE_TYPES = [".pdf", ".docx", ".txt", ".md"]

    def __init__(
        self,
        temp_dir: str = "C:\\Workspace\\LLMOps\\document-portal\\data\\multi_document_chat",
        faiss_dir: str = "faiss_index",
        session_id: str | None = None,
    ):
        """Document ingestion initialization.

        Args:
            temp_dir (str, optional): Temporary directory for storing uploaded files. Defaults to "C:\Workspace\LLMOps\document-portal\data\multi_document_chat".
            faiss_dir (str, optional): Directory for storing FAISS index files. Defaults to "faiss_index".
            session_id (Optional[str], optional): Unique identifier for the session. Defaults to None.

        Raises:
            DocumentPortalException: If initialization fails.
        """
        try:
            self.log = CustomLogger().get_logger(__name__)
            self.temp_dir = Path(temp_dir)
            self.faiss_dir = Path(faiss_dir)
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            self.faiss_dir.mkdir(parents=True, exist_ok=True)

            self.session_id = (
                session_id
                or f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
            )
            self.session_temp_dir = self.temp_dir / self.session_id
            self.session_faiss_dir = self.faiss_dir / self.session_id
            self.session_temp_dir.mkdir(parents=True, exist_ok=True)
            self.session_faiss_dir.mkdir(parents=True, exist_ok=True)

            self.model_loader = ModelLoader()

            self.log.info(
                "Initialized DocumentIngestor",
                temp_base=str(self.session_temp_dir),
                faiss_base=str(self.session_faiss_dir),
                session_id=self.session_id,
                temp_dir=str(self.temp_dir),
                faiss_dir=str(self.faiss_dir),
            )

        except Exception as e:
            self.log.error("Error initializing DocumentIngestor", error=str(e))
            raise DocumentPortalException("Failed to initialize DocumentIngestor", sys)

    def ingest_files(self, uploaded_files):
        """Ingest uploaded files into the document store.

        Args:
            uploaded_files (list): List of uploaded files.

        Raises:
            DocumentPortalException: If ingestion fails.
            DocumentPortalException: If no valid documents are found.

        Returns:
            list: List of ingested documents.
        """
        try:
            documents = []

            for uploaded_file in uploaded_files:
                ext = Path(uploaded_file.name).suffix.lower()
                if ext not in self.SUPPORTED_FILE_TYPES:
                    self.log.warning(
                        "Unsupported file type", file_name=uploaded_file.name
                    )
                    continue
                unique_filename = f"{uuid.uuid4().hex[:8]}{ext}"
                temp_path = self.session_temp_dir / unique_filename

                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.read())

                self.log.info(
                    "Ingested file",
                    file_name=uploaded_file.name,
                    saved_path=str(temp_path),
                    session_id=self.session_id,
                )
                if ext == ".pdf":
                    loader = PyPDFLoader(str(temp_path))
                elif ext == ".docx":
                    loader = Docx2txtLoader(str(temp_path))
                elif ext == ".txt":
                    loader = TextLoader(str(temp_path), encoding="utf-8")
                else:
                    self.log.warning(
                        "Unsupported file type", file_name=uploaded_file.name
                    )
                    continue

                document = loader.load()
                documents.extend(document)

            if not documents:
                self.log.warning("No content extracted", file_name=uploaded_file.name)
                raise DocumentPortalException("No valid documents", sys)

            self.log.info(
                "Ingestion completed successfully",
                session_id=self.session_id,
                total_documents=len(documents),
                documents=type(documents),
            )
            return self._create_retriever(documents)

        except Exception as e:
            self.log.error("Error ingesting files", error=str(e))
            raise DocumentPortalException("Failed to ingest files", sys)

    def _create_retriever(self, documents):
        """Create a retriever from the ingested documents.

        Args:
            documents (list): List of ingested documents.

        Raises:
            DocumentPortalException: If retriever creation fails.

        Returns:
            _type_: _description_
        """
        try:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=300
            )
            chunks = splitter.split_documents(documents)

            self.log.info(
                "Created document chunks",
                num_chunks=len(chunks),
                session_id=self.session_id,
            )

            embeddings = self.model_loader.load_embeddings()
            vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

            # save FAISS index under session folder
            vector_store.save_local(str(self.session_faiss_dir))
            self.log.info(
                "Saved FAISS index to disk",
                path=str(self.session_faiss_dir),
                session_id=self.session_id,
            )

            retriever = vector_store.as_retriever(
                search_type="similarity", search_kwargs={"k": 5}
            )
            self.log.info(
                "FAISS retriever created and ready to use",
                session_id=self.session_id,
                retriever_type=type(retriever),
            )

            return retriever

        except Exception as e:
            self.log.error("Error creating retriever", error=str(e))
            raise DocumentPortalException("Failed to create retriever", sys)
