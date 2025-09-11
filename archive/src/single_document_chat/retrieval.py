import sys
import os

from dotenv import load_dotenv
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
import streamlit as st

from utils.model_loader import ModelLoader
from exceptions.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger
from prompts.prompts_library import PROMPT_REGISTRY
from model.models import PromptType

load_dotenv()


class ConversationalRAG:
    def __init__(self, session_id: str, retriever):
        self.log = CustomLogger().get_logger(__name__)
        self.session_id = session_id
        self.retriever = retriever

        try:
            self.llm = self._load_llm()
            self.contextualize_prompt = PROMPT_REGISTRY[
                PromptType.CONTEXTUALIZE_QUESTION.value
            ]
            self.qa_prompt = PROMPT_REGISTRY[PromptType.CONTEXT_QA.value]
            self.history_aware_retriever = create_history_aware_retriever(
                self.llm, self.retriever, self.contextualize_prompt
            )
            self.log.info("Created history aware retriever", session=self.session_id)
            self.qa_chain = create_stuff_documents_chain(self.llm, self.qa_prompt)
            self.rag_chain = create_retrieval_chain(
                self.history_aware_retriever, self.qa_chain
            )
            self.log.info("Created RAG chain", session=self.session_id)

            self.chain = RunnableWithMessageHistory(
                self.rag_chain,
                self._get_session_history,
                input_messages_key="input",
                history_message_key="chat_history",
                output_messages_key="answer",
            )
            self.log.info("Created RunnableWithMessageHistory", session=self.session_id)

        except Exception as e:
            self.log.error(
                "Failed to initialize ConversationalRAG",
                error=str(e),
                session=self.session_id,
            )
            raise DocumentPortalException(
                "Initialization error in ConversationalRAG", sys
            )

    def _load_llm(self):
        try:
            llm = ModelLoader().load_llm()
            self.log.info("Loaded LLM Successfully", session=self.session_id)

            return llm
        except Exception as e:
            self.log.error("Failed to load LLM", error=str(e))
            raise DocumentPortalException("Error in loading LLM", sys)

    def _get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        try:
            if "store" not in st.session_state:
                st.session_state.store = {}

            if session_id not in st.session_state.store:
                st.session_state.store[session_id] = ChatMessageHistory()
                self.log.info("Created new session history", session=session_id)

            self.log.info(
                "Retrieved session history",
                session=session_id,
                type=type(st.session_state.store[session_id]),
            )
            return st.session_state.store[session_id]

        except Exception as e:
            self.log.error(
                "Failed to get session history", error=str(e), session=self.session_id
            )
            raise DocumentPortalException("Error in getting session history", sys)

    def load_retrieval_from_faiss(self, index_path: str):
        try:
            embedding = ModelLoader().load_embeddings()

            if not os.path.isdir(index_path):
                raise FileNotFoundError("FAISS index directory not found")

            vector_store = FAISS.load_local(index_path, embedding)
            self.log.info(
                "Loaded FAISS retriever Successfully", session=self.session_id
            )
            return vector_store.as_retriever(
                search_type="similarity", search_kwargs={"k": 5}
            )

        except Exception as e:
            self.log.error("Failed to load FAISS retriever", error=str(e))
            raise DocumentPortalException("Error in loading FAISS retriever", sys)

    def invoke(self, user_input_data: str) -> str:
        try:
            self.log.info(
                "Invoking RAG chain",
                input_data=user_input_data,
                session=self.session_id,
                type_of_data=type(user_input_data),
            )
            response = self.chain.invoke(
                {"input": user_input_data},
                config={"configurable": {"session_id": self.session_id}},
            )
            self.log.info(
                "Response received from RAG chain",
                session=self.session_id,
                response=response,
                type_of_response=type(response),
            )
            answer = response.get("answer", "No answer found")
            if not answer:
                self.log.warning("Empty answer received", session=self.session_id)

            self.log.info(
                "Chain invoked successfully",
                session=self.session_id,
                user_input=user_input_data,
                answer_preview=answer[:150],
            )

            return answer

        except Exception as e:
            self.log.error("Failed to invoke RAG chain", error=str(e))
            raise DocumentPortalException("Error in invoking RAG chain", sys)
