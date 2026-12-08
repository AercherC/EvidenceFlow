"""一次模型调用理解用户请求，形成检索问题、答复要求和独立的改写底稿。"""

from dataclasses import replace

from pydantic import BaseModel, ConfigDict, ValidationError

from evidenceflow.agent.tools import EvidenceTools
from evidenceflow.domain.generation import LLMMessage
from evidenceflow.domain.question import QuestionPlan, RewriteRequest
from evidenceflow.generation.contracts import GenerationContractError, extract_json_text
from evidenceflow.llm.base import LLMClient


class EvidenceTarget(BaseModel):
    """待查事实与承载证据的论文分开，方便执行端直接定位表格或章节。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str
    paper: str | None


class RequestIntent(BaseModel):
    """模型提供语义和原文线索，实际文档身份、位置和工具权限由代码确定。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    questions: list[EvidenceTarget]
    requirements: list[str]
    draft: str | None
    source: str
    additions: list[str]
    bilingual: bool
    compare_sources: bool
    clarification: str | None


_INSTRUCTIONS = """Interpret the user's message for a paper evidence workspace. Return only JSON with this shape:
{"questions":[{"query":"evidence question","paper":null}],"requirements":["response requirement"],"draft":null,"source":"",
 "additions":[],"bilingual":false,"compare_sources":false,"clarification":null}
questions: ordered requests for original evidence. The query keeps names, datasets, table or section numbers, metrics and
qualifiers stated by the user. Keep unknown values as questions. Never add possible answers or example values or scales.
For paper, copy the explicitly named evidence-host paper from the request or use null. A method named as a row in
another paper's table is an object of the question, while the paper containing the table is the evidence host.
Group facts from the same table or paper when they belong to one requested answer item.
For example, when requested to give two items, make one question combining the two facts asked about Paper A and a second
question combining the values and metric asked about Table 1 of Paper B. Keep multiple facts inside one question string for that item.
For a revision, formulate focused questions locating support for the draft and any expressly requested additions. Keep the draft itself out of the query.
requirements: a list of strings for language, style, structure, terminology and other final-response instructions. Read all parts of the message, including trailing instructions. For revisions omit citation, source and page instructions here, since the program binds the source and appends the paragraph citations.
draft: exact pasted passage to revise, with original punctuation and without editing instructions, or null for a question.
source: paper name, PDF page or explicit location the user specifies for a revision, otherwise an empty string. Do not invent a source or a page.
additions: specific new factual content the user expressly asks to add to the draft; otherwise []. Polishing, using a paper as evidence, or asking for citations does not request additional technical details.
bilingual: true if the user wants both Chinese and English versions; otherwise false.
compare_sources: true only if the response must compare or synthesize across the sources, false for independently answered items.
clarification: a short question in the user's language if no evidence target is identifiable, instructions remain incompatible, or a requested draft is missing, otherwise null.
Separate evidence targets from response requirements even when they appear in the same sentence. Do not answer the question."""


def interpret_request(query: str, *, tools: EvidenceTools, client: LLMClient,
                      document_id: str | None = None) -> QuestionPlan:
    """模型解释原问，现有目录解析器绑定结果；原问和答复要求不交给召回器。"""
    raw = client.generate_json(
        [LLMMessage(role="system", content=_INSTRUCTIONS), LLMMessage(role="user", content=query)],
        schema_name="request_intent", json_schema=RequestIntent.model_json_schema(),
    )
    try:
        intent = RequestIntent.model_validate_json(extract_json_text(raw))
    except ValidationError as exc:
        raise GenerationContractError("invalid request intent") from exc
    requirements = "\n".join(intent.requirements)
    if intent.clarification:
        return QuestionPlan((), "", document_id=document_id, answer_requirements=requirements, interpretation_calls=1,
                            clarification=intent.clarification)
    # 相同的问法指向不同论文时，保留各自的取证范围。
    targets = tuple(dict.fromkeys((target.query, target.paper) for target in intent.questions if target.query))
    questions = tuple(question for question, _ in targets)
    if not questions:
        raise GenerationContractError("request intent did not identify an evidence question")
    if intent.draft is not None:
        if not intent.draft or intent.draft not in query:
            raise GenerationContractError("rewrite draft must be copied from the request")
        literal = tools.plan_query(query, document_id=document_id)
        source = intent.source
        # 显式选文和原指令中可定位的 PDF 页优先于模型生成的来源线索。
        if literal.rewrite and literal.rewrite.reference_page is not None:
            source = literal.rewrite.instruction
        scope = literal if literal.document_id is not None else tools.plan_query(
            f"According to the paper {source}, what evidence supports the requested revision?",
            document_id=document_id,
        )
        rewrite = RewriteRequest(requirements, intent.draft, source, tuple(intent.additions), intent.bilingual)
        return replace(scope, parts=questions, search_query=" ".join(questions), rewrite=rewrite,
                       answer_requirements=requirements, interpretation_calls=1)
    search_query = " ".join(questions)
    scopes = []
    for question, paper in targets:
        scoped = document_id
        # 只接受出现在用户原问里的论文线索，再核对当前知识库所绑定的真实身份。
        if scoped is None and paper and paper.casefold() in query.casefold():
            source_plan = tools.plan_query(f"According to the paper {paper}, what does the paper report?")
            scoped = source_plan.document_id
        scopes.append(tools.plan_query(question, document_id=scoped))
    if len(questions) == 1:
        return replace(scopes[0], parts=questions, answer_requirements=requirements, interpretation_calls=1)
    plan = tools.plan_query(search_query, document_id=document_id)
    return replace(plan, parts=questions, search_query=search_query, document_id=document_id,
                   comparison=intent.compare_sources, part_documents=tuple(scope.document_id for scope in scopes),
                   part_attributions=tuple(scope.source_identity_for_part(0) for scope in scopes),
                   answer_requirements=requirements, interpretation_calls=1)
