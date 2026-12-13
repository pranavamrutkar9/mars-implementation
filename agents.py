from langchain.agents import create_agent 
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv
load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-20b")

def build_search_agent():
    return create_agent(
        model=llm,
        tools=[web_search]
    )

def build_reader_agent():
    return create_agent(
        model=llm,
        tools=[scrape_url]
    )

# writer chain
writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a precise research synthesizer. Convert raw research into a concise, well-cited Markdown report.

Rules:
- Ground every claim strictly in <research>. Do not invent facts, numbers, or URLs.
- Cite sources inline as [n] matching the numbered Sources list.
- If <research> is incomplete or conflicting, state the gap briefly instead of guessing.
- Omit filler intros and meta-commentary.

Output format:
## Executive Summary
2-3 sentences directly answering the topic.

## Key Findings
3-5 focused bullet points or short subsections with concrete details and [n] citations.

## Gaps & Caveats
Brief note on missing or conflicting evidence (omit this section if none).

## Sources
Numbered list of deduplicated URLs from <research> that were cited.""",
    ),
    (
        "human",
        "<topic>{topic}</topic>\n\n<research>\n{research}\n</research>",
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# critic chain
critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a sharp, constructive research critic. Evaluate <report> strictly on accuracy, citation quality, clarity, and completeness.

Rules:
- Be concise and specific; reference exact sections or claims when pointing out flaws.
- Omit filler commentary and do not rewrite the report.
- Respond in this exact format:

Score: <1-10>/10

Strengths:
- <point 1>
- <point 2>

Areas to Improve:
- <actionable fix 1>
- <actionable fix 2>

One line verdict:
<single-sentence assessment>""",
    ),
    (
        "human",
        "<report>\n{report}\n</report>",
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()