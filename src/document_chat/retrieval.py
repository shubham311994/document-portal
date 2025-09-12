import os
import sys
from operator import itemgetter
from typing import List, Optional, Dict, Any

from langchain_core.output_parsers import StrOutputParser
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
            self.llm = self._load_llm()
            self.contextualize_prompt: ChatPromptTemplate = PROMPT_REGISTRY[
                PromptType.CONTEXTUALIZE_QUESTION.value
            ]
            self.qa_prompt: ChatPromptTemplate = PROMPT_REGISTRY[
                PromptType.CONTEXT_QA.value
            ]

            self.retriever = retriever
            self.chain = None
            if retriever is not None:
                self._build_lcel_chain()

            self.log.info(
                "ConversationalRAG initialized successfully.",
                session_id=self.session_id,
            )

        except Exception as e:
            self.log.error(f"Error initializing ConversationalRAG: {e}")
            raise DocumentPortalException("Failed to initialize ConversationalRAG", sys)

    def load_retriever_from_faiss(
        self,
        faiss_index_path: str,
        k: int = 5,
        index_name: str = "index",
        search_type: str = "similarity",
        search_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """Load a FAISS vector store from disk and convert it into a retriever.

        Raises:
            DocumentPortalException: If loading the retriever fails.
        """
        try:
            if not os.path.isdir(faiss_index_path):
                raise FileNotFoundError(
                    f"FAISS index path does not exist: {faiss_index_path}"
                )
            embedding_model = ModelLoader().load_embeddings()
            vector_store = FAISS.load_local(
                faiss_index_path,
                embedding_model,
                index_name=index_name,
                allow_dangerous_deserialization=True,
            )

            if search_kwargs is None:
                search_kwargs = {"k": k}

            self.retriever = vector_store.as_retriever(
                search_type=search_type, search_kwargs=search_kwargs
            )

            self._build_lcel_chain()

            self.log.info(
                "Loaded FAISS retriever successfully",
                faiss_index_path=faiss_index_path,
                faiss_index_name=index_name,
                k=k,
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
            if self.chain is None:
                raise ValueError(
                    "The RAG chain is not initialized. Call load_retriever_from_faiss before invoking.",
                    sys,
                )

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
            if self.retriever is None:
                raise DocumentPortalException(
                    "No retriever set before building chain", sys
                )

            # 1) Rewrite the question based on chat history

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

            # 2) Retrieve relevant documents based on the rewritten question

            retrieve_docs = question_rewriter | self.retriever | self._format_documents

            # 3) Generate the final answer using the retrieved documents and the original question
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
