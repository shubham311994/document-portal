import os
import sys
from utils.model_loader import ModelLoader
from exceptions.custom_exception import DocumentPortalException
from logger.custom_logger import CustomLogger
from model.models import Metadata
from prompts.prompts_library import PROMPT_REGISTRY

from langchain_core.output_parsers import JsonOutputParser
from langchain.output_parsers import OutputFixingParser


class DocumentAnalyzer:
    """Class to handle document analysis operations such as metadata extraction and content analysis using pre-trained models.
    Automatically logs all operations and supports session-based settings."""

    def __init__(self):
        self.log = CustomLogger().get_logger(__name__)
        try:
            self.loader = ModelLoader(
                "C:\Workspace\LLMOps\document-portal\config\config.yaml"
            )
            self.llm = self.loader.load_llm()

            # prepare parsers
            self.parser = JsonOutputParser(pydantic_object=Metadata)
            self.fixing_parser = OutputFixingParser.from_llm(
                llm=self.llm, parser=self.parser
            )
            self.prompt = PROMPT_REGISTRY["document_analysis"]
            self.log.info("DocumentAnalyzer initialized successfully")

        except Exception as e:
            self.log.error("Error initializing DocumentAnalyzer", error=str(e))
            raise DocumentPortalException("Failed to initialize DocumentAnalyzer", sys)

    def analyze_metadata(self, document_text: str) -> dict:
        """Analyze the metadata of a document using the pre-trained model.

        Raises:
            DocumentPortalException: If the analysis fails or the model cannot be invoked.

        Returns:
            dict: Parsed metadata of the document in JSON format.
        """
        try:
            chain = self.prompt | self.llm | self.fixing_parser
            self.log.info("Starting metadata analysis")

            response = chain.invoke(
                {
                    "document_text": document_text,
                    "format_instructions": self.parser.get_format_instructions(),
                }
            )
            self.log.info(
                "Metadata analysis completed successfully", key=list(response.keys())
            )
            return response

        except Exception as e:
            self.log.error("Error analyzing metadata", error=str(e))
            raise DocumentPortalException("Failed to analyze metadata") from e
