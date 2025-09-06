from pydantic import BaseModel, RootModel, Field
from enum import Enum
from typing import Optional, List, Dict, Any, Union


class Metadata(BaseModel):
    """Metadata for a document.

    Args:
        BaseModel (_type_): Base class for Pydantic models.
    """

    Summary: List[str] = Field(
        default_factory=list, description="Summary of the document"
    )
    Title: str
    Author: str
    DateCreated: str
    LastDateModified: str
    Publisher: str
    Language: str
    PageCount: Union[int, str]
    SentimentTone: str


class ChangeFormat(BaseModel):
    """Change format for metadata extraction.

    Args:
        BaseModel (_type_): Base class for Pydantic models.
    """

    Page: str
    changes: str


class SummaryResponse(RootModel[list[ChangeFormat]]):
    """Summary response for document analysis.

    Args:
        RootModel: Base class for Pydantic models that wraps a list.
    """

    pass


class PromptType(str, Enum):
    """Prompt types for document analysis.

    Args:
        str (str): Base class for string enumeration.
        Enum (Enum): Base class for enumerations.
    """

    DOCUMENT_ANALYSIS = "document_analysis"
    DOCUMENT_COMPARISON = "document_comparison"
    CONTEXTUALIZE_QUESTION = "contextualize_question"
    CONTEXT_QA = "context_qa"
