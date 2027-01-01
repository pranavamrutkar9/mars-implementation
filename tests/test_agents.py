from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

import agents
from models import (
    CriticEvaluation,
    EvidenceAnalysisOutput,
    QueryDecompositionOutput,
    ResearchFinding,
)


class DummyStructuredModel(BaseChatModel):
    """Minimal BaseChatModel stub supporting agents, chains, and structured outputs."""

    text_response: str = "Report [S1]"
    structured_map: dict[Any, Any] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "dummy-structured"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.text_response)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(self, schema: Any, **kwargs: Any):
        value = self.structured_map[schema]
        return RunnableLambda(lambda _: value)

    def bind_tools(self, tools: Any, **kwargs: Any):
        return RunnableLambda(lambda _: AIMessage(content=self.text_response))


def test_build_agents_with_mock_model():
    dummy = DummyStructuredModel(text_response="Agent response")
    search_agent = agents.build_search_agent(model=dummy)
    reader_agent = agents.build_reader_agent(model=dummy)

    s_out = search_agent.invoke({"messages": [("user", "Search Sensex")]})
    r_out = reader_agent.invoke({"messages": [("user", "Read URL")]})
    assert s_out["messages"][-1].content == "Agent response"
    assert r_out["messages"][-1].content == "Agent response"


def test_structured_and_text_chains():
    decomp_out = QueryDecompositionOutput(sub_questions=["Q1", "Q2"])
    evidence_out = EvidenceAnalysisOutput(
        findings=[
            ResearchFinding(
                claim="Sensex rose",
                evidence="Rose 1%.",
                supporting_source_ids=["S1"],
                confidence="High",
            )
        ],
        contradictions=[],
    )
    critic_out = CriticEvaluation(
        score=9,
        factual_accuracy_score=9,
        citation_quality_score=9,
        completeness_relevance_score=9,
        passed=True,
        strengths=["Well cited"],
        areas_to_improve=[],
        one_line_verdict="Passes all checks.",
    )
    dummy = DummyStructuredModel(
        text_response="## Executive Summary\nSensex gained [S1].",
        structured_map={
            QueryDecompositionOutput: decomp_out,
            EvidenceAnalysisOutput: evidence_out,
            CriticEvaluation: critic_out,
        },
    )

    assert agents.build_decomposer_chain(dummy).invoke({"topic": "Sensex", "max_sub_questions": 2}) == decomp_out
    assert agents.build_evidence_analyzer_chain(dummy).invoke(
        {"topic": "Sensex", "sub_questions": "- Q1", "sources": "[S1]"}
    ) == evidence_out
    assert "[S1]" in agents.build_writer_chain(dummy).invoke(
        {"topic": "Sensex", "evidence": "ev", "sources": "[S1]"}
    )
    assert "[S1]" in agents.build_revision_chain(dummy).invoke(
        {
            "topic": "Sensex",
            "report": "draft",
            "critic_feedback": "none",
            "citation_warnings": "none",
            "evidence": "ev",
            "sources": "[S1]",
        }
    )
    assert agents.build_critic_chain(dummy).invoke(
        {"topic": "Sensex", "evidence": "ev", "sources": "[S1]", "report": "rep"}
    ).passed is True
