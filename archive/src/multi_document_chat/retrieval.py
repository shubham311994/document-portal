import os
import sys
from operator import itemgetter
from typing import List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage

from utils.model_loader import ModelLoader
from exceptions.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger
from prompts.prompts_library import PROMPT_REGISTRY
from model.models import PromptType


class ConversationalRAG:
    def __init__(self, session_id: str, retriever=None):
        """Conversational RAG (Retrieval-Augmented Generation) initialization.

        Args:
            session_id (str): Unique identifier for the session.
            retriever (_type_, optional): Document retriever for fetching relevant context. Defaults to None.

        Raises:
            ValueError: If session_id is not provided.
            DocumentPortalException: If initialization fails.
        """
        try:
            self.log = CustomLogger().get_logger(__name__)
            self.session_id = session_id
            self.retriever = retriever
            self.llm = self._load_llm()
            self.contextualize_prompt: ChatPromptTemplate = PROMPT_REGISTRY[
                PromptType.CONTEXTUALIZE_QUESTION.value
            ]
            self.qa_prompt: ChatPromptTemplate = PROMPT_REGISTRY[
                PromptType.CONTEXT_QA.value
            ]
            if retriever is None:
                raise ValueError("Retriever is required and cannot be None")
            self.retriever = retriever
            self._build_lcel_chain()

            self.log.info(
                "ConversationalRAG initialized successfully.",
                session_id=self.session_id,
            )

        except Exception as e:
            self.log.error(f"Error initializing ConversationalRAG: {e}")
            raise DocumentPortalException("Failed to initialize ConversationalRAG", sys)

    def load_retriever_from_faiss(self, faiss_index_path: str):
        """Load a FAISS vector store from disk and convert it into a retriever.

        Raises:
            DocumentPortalException: If loading the retriever fails.
        """
        try:
            embedding_model = ModelLoader().load_embeddings()
            if not os.path.isdir(faiss_index_path):
                raise FileNotFoundError(
                    f"FAISS index path does not exist: {faiss_index_path}"
                )
            vector_store = FAISS.load_local(
                faiss_index_path, embedding_model, allow_dangerous_serialization=True
            )
            self.retriever = vector_store.as_retriever(
                search_type="similarity", search_kwargs={"k": 5}
            )
            self.log.info(
                "Loaded retriever from FAISS index",
                faiss_index_path=faiss_index_path,
                session_id=self.session_id,
            )

            return self.retriever

        except Exception as e:
            self.log.error(f"Error loading retriever from FAISS: {e}")
            raise DocumentPortalException("Failed to load retriever from FAISS", sys)

    def invoke(
        self, user_input: str, chat_history: Optional[List[BaseMessage]] = None
    ) -> str:
        """Invoke the ConversationalRAG chain.

        Args:
            user_input (str): The input question from the user.
            chat_history (Optional[list[BaseMessage]], optional): The chat history for context. Defaults to None.

        Raises:
            DocumentPortalException: If invocation fails.

        Returns:
            str: The response from the ConversationalRAG chain.
        """
        try:
            chat_history = chat_history or []
            payload = {"input": user_input, "chat_history": chat_history}
            answer = self.chain.invoke(payload)

            if not answer:
                self.log.warning(
                    "No answer returned from ConversationalRAG",
                    user_input=user_input,
                    session_id=self.session_id,
                )
                return "I'm sorry, but I couldn't find an answer to your question."
            self.log.info(
                "Chain invoked successfully",
                user_input=user_input,
                session_id=self.session_id,
                answer_preview=answer[:150],
            )

            return answer

        except Exception as e:
            self.log.error(f"Error invoking ConversationalRAG: {e}")
            raise DocumentPortalException("Failed to invoke ConversationalRAG", sys)

    def _load_llm(self):
        """Load the language model.

        Raises:
            ValueError: If LLM loading fails.
            DocumentPortalException: If LLM loading fails.
        """

        try:
            llm = ModelLoader().load_llm()
            if not llm:
                raise ValueError("Failed to load LLM", sys)
            self.log.info("Loaded LLM successfully", session_id=self.session_id)
            return llm
        except Exception as e:
            self.log.error(f"Error loading LLM: {e}")
            raise DocumentPortalException(
                "Failed to load LLM in ConversationalRAG", sys
            )

    @staticmethod
    def _format_documents(documents):
        return "\n\n".join(doc.page_content for doc in documents)

    def _build_lcel_chain(self):
        """Build the LCEL chain.

        Raises:
            DocumentPortalException: If chain building fails.
        """
        try:
            question_rewriter = (
                {
                    "input": itemgetter("input"),
                    "chat_history": itemgetter("chat_history"),
                }
                | self.contextualize_prompt
                | self.llm
                | StrOutputParser()
            )
            self.log.info(
                "Question rewriter built successfully",
                session_id=self.session_id,
                question_rewriter=question_rewriter,
                type_of_format=type(self._format_documents),
                type_of_retriever=type(self.retriever),
            )

            retrieve_docs = question_rewriter | self.retriever | self._format_documents

            self.log.info(
                "Document retrieval completed successfully",
                session_id=self.session_id,
                retrieved_docs=retrieve_docs,
            )

            self.chain = (
                {
                    "context": retrieve_docs,
                    "input": itemgetter("input"),
                    "chat_history": itemgetter("chat_history"),
                }
                | self.qa_prompt
                | self.llm
                | StrOutputParser()
            )
            self.log.info("LCEL graph built successfully", session_id=self.session_id)

        except Exception as e:
            self.log.error(f"Error building LLM chain: {e}")
            raise DocumentPortalException("Failed to build LLM chain", sys)
