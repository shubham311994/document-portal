import sys
from dotenv import load_dotenv

import pandas as pd
from langchain_core.output_parsers import JsonOutputParser
from langchain.output_parsers import OutputFixingParser

from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException
from utils.model_loader import ModelLoader
from model.models import SummaryResponse
from prompts.prompts_library import PROMPT_REGISTRY


class DocumentComparisonLLM:
    def __init__(self):
        load_dotenv()
        self.log = CustomLogger().get_logger(__name__)
        self.loader = ModelLoader()
        self.llm = self.loader.load_llm()
        self.parser = JsonOutputParser(pydantic_object=SummaryResponse)
        self.fixing_parser = OutputFixingParser.from_llm(
            parser=self.parser, llm=self.llm
        )

        self.prompt = PROMPT_REGISTRY["document_comparison"]
        self.chain = self.prompt | self.llm | self.fixing_parser

        self.log.info("DocumentComparisonLLM has been initialized successfully")

    def compare_documents(self, combined_document: str) -> pd.DataFrame:
        try:
            input = {
                "combined_document": combined_document,
                "format_instructions": self.parser.get_format_instructions(),
            }
            self.log.info("Starting document comparison")
            response = self.chain.invoke(input)
            self.log.info(
                "Chain invoked successfully", response_preview=str(response)[:200]
            )
            self.log.info("Document comparison completed successfully")
            return self._format_response(response)

        except Exception as e:
            self.log.error("Error during document comparison", error=str(e))
            raise DocumentPortalException("Failed to compare documents", sys) from e

    def _format_response(self, response: list[dict]) -> pd.DataFrame:
        try:
            df = pd.DataFrame(response)
            self.log.info("Response formatted successfully", dataframe=df)
            return df

        except Exception as e:
            self.log.error("Error formatting response", error=str(e))
            raise DocumentPortalException("Failed to format response", sys) from e
