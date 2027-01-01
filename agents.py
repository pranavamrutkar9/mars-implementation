from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from models import (
    CriticEvaluation,
    EvidenceAnalysisOutput,
    QueryDecompositionOutput,
)
from prompts.prompts import (
    CRITIC_PROMPT,
    EVIDENCE_SYNTHESIS_PROMPT,
    QUERY_DECOMPOSITION_PROMPT,
    READER_AGENT_PROMPT,
    REVISION_PROMPT,
    SEARCH_AGENT_PROMPT,
    WRITER_PROMPT,
)
from tools import scrape_url, web_search

load_dotenv()

DEFAULT_MODEL_NAME = "gemini-2.5-flash"


def get_llm(model_name: str = DEFAULT_MODEL_NAME, temperature: float = 0.2) -> ChatGoogleGenerativeAI:
    """Create a configured Gemini chat model instance."""
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


llm: ChatGoogleGenerativeAI | None = (
    get_llm() if (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")) else None
)


def _resolve_model(model: BaseChatModel | Any | None) -> Any:
    if model is not None:
        return model
    if llm is not None:
        return llm
    return get_llm()


def build_search_agent(model: BaseChatModel | Any | None = None):
    """Create the search agent configured with web_search."""
    return create_agent(
        model=_resolve_model(model),
        tools=[web_search],
        system_prompt=SEARCH_AGENT_PROMPT,
    )


def build_reader_agent(model: BaseChatModel | Any | None = None):
    """Create the reader agent configured with scrape_url."""
    return create_agent(
        model=_resolve_model(model),
        tools=[scrape_url],
        system_prompt=READER_AGENT_PROMPT,
    )


decomposer_prompt = ChatPromptTemplate.from_messages([
    ("system", QUERY_DECOMPOSITION_PROMPT),
    ("human", "Topic: {topic}"),
])

evidence_analyzer_prompt = ChatPromptTemplate.from_messages([
    ("system", EVIDENCE_SYNTHESIS_PROMPT),
    (
        "human",
        "<topic>{topic}</topic>\n\n"
        "<sub_questions>\n{sub_questions}\n</sub_questions>\n\n"
        "<sources>\n{sources}\n</sources>",
    ),
])

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", WRITER_PROMPT),
    (
        "human",
        "<topic>{topic}</topic>\n\n"
        "<evidence>\n{evidence}\n</evidence>\n\n"
        "<sources>\n{sources}\n</sources>",
    ),
])

revision_prompt = ChatPromptTemplate.from_messages([
    ("system", REVISION_PROMPT),
    (
        "human",
        "<topic>{topic}</topic>\n\n"
        "<draft_report>\n{report}\n</draft_report>\n\n"
        "<critic_feedback>\n{critic_feedback}\n</critic_feedback>\n\n"
        "<citation_warnings>\n{citation_warnings}\n</citation_warnings>\n\n"
        "<evidence>\n{evidence}\n</evidence>\n\n"
        "<sources>\n{sources}\n</sources>",
    ),
])

critic_prompt = ChatPromptTemplate.from_messages([
    ("system", CRITIC_PROMPT),
    (
        "human",
        "<topic>{topic}</topic>\n\n"
        "<evidence>\n{evidence}\n</evidence>\n\n"
        "<sources>\n{sources}\n</sources>\n\n"
        "<report>\n{report}\n</report>",
    ),
])


def build_decomposer_chain(model: BaseChatModel | Any | None = None):
    """Build the structured query decomposition chain."""
    return decomposer_prompt | _resolve_model(model).with_structured_output(QueryDecompositionOutput)


def build_evidence_analyzer_chain(model: BaseChatModel | Any | None = None):
    """Build the structured evidence synthesis and contradiction detection chain."""
    return evidence_analyzer_prompt | _resolve_model(model).with_structured_output(EvidenceAnalysisOutput)


def build_writer_chain(model: BaseChatModel | Any | None = None):
    """Build the Markdown report writer chain."""
    return writer_prompt | _resolve_model(model) | StrOutputParser()


def build_revision_chain(model: BaseChatModel | Any | None = None):
    """Build the report revision chain driven by critic feedback."""
    return revision_prompt | _resolve_model(model) | StrOutputParser()


def build_critic_chain(model: BaseChatModel | Any | None = None):
    """Build the structured critic evaluation chain."""
    return critic_prompt | _resolve_model(model).with_structured_output(CriticEvaluation)


writer_chain = build_writer_chain(llm) if llm is not None else None
critic_chain = build_critic_chain(llm) if llm is not None else None
