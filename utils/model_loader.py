import os
import sys
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.config_loader import load_config
from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException

# from langchain.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.vectorstores import FAISS
# from langchain.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq


log = CustomLogger().get_logger(__name__)


class ModelLoader:
    """Class to load and manage models for the document portal."""

    def __init__(self, config_file_path: str = "config/config.yaml"):
        """Initialise the ModelLoader class with configuration."""
        load_dotenv()
        self._validate_environment()
        self.config = load_config(config_file_path)
        log.info(
            "Configuration loaded successfully.", config_kyes=list(self.config.keys())
        )

    def _validate_environment(self):
        """Validate the necessary environment variables. Ensure the API keys are set."""
        required_keys = ["HUGGINGFACEHUB_API_TOKEN", "GROQ_API_KEY", "GOOGLE_API_KEY"]
        self.api_keys = {key: os.getenv(key) for key in required_keys}
        missing_keys = [key for key, value in self.api_keys.items() if not value]
        if missing_keys:
            log.error(
                "Missing required environment variables", missing_keys=missing_keys
            )
            raise DocumentPortalException(
                f"Missing required environment variables: {', '.join(missing_keys)}",
                sys,
            )
        log.info(
            "Environment variables validated successfully.",
            available_keys=[k for k in self.api_keys if self.api_keys[k]],
        )

    def load_embeddings(self):
        """Load and return the embeddings model."""
        # try:
        #     embedding_model_name = self.config["embedding_model"]["model_name"]
        #     embedding_model_object = HuggingFaceEmbeddings(
        #         model_name=embedding_model_name
        #     )
        #     return embedding_model_object
        try:
            log.info("Loading embedding model...")
            model_name = self.config["embedding_model"]["model_name"]
            return GoogleGenerativeAIEmbeddings(model=model_name)

        except Exception as e:
            log.error("Failed to load embeddings model", error=str(e))
            raise DocumentPortalException("Failed to load embeddings model", sys) from e

    def load_llm(self):
        """Load the LLM model dynamically based on the config."""
        llm_block = self.config["llm"]
        log.info("Loading LLM model", llm_block=llm_block)

        # default provider or choose using the environment variable
        provider_key = os.getenv("LLM_PROVIDER", "groq")  # default to Groq

        if provider_key not in llm_block:
            log.error(
                "LLM provider not found in configuration", provider_key=provider_key
            )
            raise ValueError(
                f"LLM provider '{provider_key}' not found in configuration", sys
            )
        llm_config = llm_block[provider_key]
        provider = llm_config.get("provider")
        model_name = llm_config.get("model_name")
        temperature = llm_config.get("temperature", 0.2)
        max_tokens = llm_config.get("max_tokens", 2048)
        log.info(
            "LLM configuration loaded",
            provider=provider,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        if provider == "google":
            return ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=self.api_keys["GOOGLE_API_KEY"],
                temperature=temperature,
                max_output_tokens=max_tokens,
            )

        if provider == "groq":
            return ChatGroq(
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=self.api_keys["GROQ_API_KEY"],
            )
        elif provider == "huggingface":
            return ChatHuggingFace(
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=self.api_keys["HUGGINGFACE_API_KEY"],
            )
        elif provider == "openai":
            return ChatOpenAI(
                model_name=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=self.api_keys["OPENAI_API_KEY"],
            )
        else:
            log.error("Unsupported LLM provider", provider=provider)
            raise ValueError(f"Unsupported LLM provider: {provider}", sys)


if __name__ == "__main__":
    loader = ModelLoader("C:\Workspace\LLMOps\document-portal\config\config.yaml")

    # testing the loading of LLM and embeddings
    embeddings = loader.load_embeddings()
    print(f"Embeddings model loaded successfully: {embeddings}")

    # testing the LLM loading based on the config
    llm = loader.load_llm()
    print(f"LLM model loaded successfully: {llm}")

    # testing the ModelLoader functionality
    result = llm.invoke("What is the capital of France?")
    print(f"LLM response: {result.content}")
