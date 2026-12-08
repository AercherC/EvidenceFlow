"""不依赖本地模型、语料或其他测试文件的问答链路回归。"""
import json
from types import SimpleNamespace

import pytest

from evidenceflow.agent.adaptive import AdaptiveActionError, AdaptiveAgentService, parse_adaptive_decision
from evidenceflow.agent.tools import EvidenceTools
from evidenceflow.context import ContextBuilder
from evidenceflow.domain.chunk import DocumentChunk, RetrievedChunk
from evidenceflow.domain.evidence import EvidenceIndexIdentity
from evidenceflow.eval.e2e.gen_compare import status_summary
from evidenceflow.eval.quality import abstention_metrics
from evidenceflow.generation import Generator
from evidenceflow.retrieval.evidence_navigation import EvidenceNavigator


class Replies:
    """固定答文，保留真实的上下文装配、工具调用和引文核验。"""

    def __init__(self, *replies):
        self.replies = iter(replies)

    def generate_json(self, *args, **kwargs):
        return json.dumps(next(self.replies))


REFUSAL = {"status": "insufficient_context", "answer": "Assume Omega [S99]."}
def _part_verdict(request, excerpt, label, quote, *, complete=True):
    """构造结构有效的语义见证；答非所问时仍可确认其背景陈述有出处。"""
    return {"verdicts": [{"answers_outcome": complete, "supported": True, "facts": [{
        "requested_fact": request, "answer_excerpt": excerpt, "scope_checks": [],
        "evidence": [{"source_label": label, "quote": quote}] if excerpt else [],
    }]}]}


@pytest.mark.parametrize(
    "on_target,supported,citations,expected",
    [
        (False, True, [("[S1]", "generated clouds contain 2048 points")], False),
        (True, False, [], False),
        (True, True, [("[S1]", "Ground truth contains 2048 points")], True),
        (False, True, [], "invalid"),
        (True, True, [("[S2]", "Ground truth contains 2048 points")], "invalid"),
        (False, True, [("[S1]", "generated clouds contain 4096 points")], "invalid"),
        (True, False, [("[S1]", "Ground truth contains 2048 points")], "invalid"),
    ],
)
def test_candidate_evidence_review(on_target, supported, citations, expected):
    """即使决定为拒绝，声明“有据”的候选也须提供出自自己引用块的原文。"""
    from evidenceflow.generation.generator import GenerationContractError

    passage = "generated clouds contain 2048 points."
    if on_target and supported:
        passage = "Ground truth contains 2048 points."
    source = SimpleNamespace(source_label="[S1]", content=passage)
    question = "What is the ground truth size?"
    claim = "Ground truth contains 2048 points" if on_target else "generated clouds contain 2048 points"
    payload = _part_verdict(question, claim if on_target else None, "[S1]", claim, complete=on_target)
    verdict = payload["verdicts"][0]
    verdict.update(supported=supported, candidate_evidence=[{"source_label": label, "quote": text} for label, text in citations])
    if not supported:
        verdict["facts"][0]["evidence"] = []

    class Client(Replies):
        def generate_json(self, messages, *, schema_name, json_schema):
            assert "candidate_evidence" in messages[0].content
            assert "candidate_evidence" in json_schema["$defs"]["CandidateEvidenceVerdict"]["required"]
            return super().generate_json(messages)

    generator = Generator(Client(payload), candidate_evidence_review=True)
    if expected == "invalid":
        with pytest.raises(GenerationContractError, match="candidate evidence"):
            generator.review_part_revision(question, question, claim, [source])
    else:
        assert generator.review_part_revision(question, question, claim, [source]) is expected


@pytest.mark.parametrize("verdict_count", [0, 2])
def test_candidate_evidence_review_rejects_out_of_range_verdict_counts(verdict_count):
    """单项复核把条数约束交给解码器，后端返回越界时仍拒绝判定。"""
    from evidenceflow.generation.generator import GenerationContractError

    question = "What is the ground truth size?"
    claim = "Ground truth contains 2048 points"
    source = SimpleNamespace(source_label="[S1]", content=claim)
    payload = _part_verdict(question, claim, "[S1]", claim)
    payload["verdicts"][0]["candidate_evidence"] = [{"source_label": "[S1]", "quote": claim}]
    payload["verdicts"] *= verdict_count

    class Client(Replies):
        def generate_json(self, messages, *, schema_name, json_schema):
            limits = json_schema["properties"]["verdicts"]
            assert (limits.get("minItems"), limits.get("maxItems")) == (1, 1)
            return super().generate_json(messages)

    generator = Generator(Client(payload), candidate_evidence_review=True)
    with pytest.raises(GenerationContractError, match="invalid part completion review JSON"):
        generator.review_part_revision(question, question, claim, [source])


@pytest.mark.parametrize("deadline,dense_done", [(None, 24.0), (20.0, 16.5), (20.0, 21.0)])
def test_autonomous_search_with_optional_run_deadline(deadline, dense_done):
    """默认慢召回可继续，显式限时仍能保留召回证据或在到期时停止。"""
    from evidenceflow.agent.navigation import AutonomousNavigation
    from evidenceflow.agent.policy import DeadlineExceeded
    from evidenceflow.domain.generation import GeneratedAnswer
    from evidenceflow.llm.base import remaining_llm_time
    from evidenceflow.retrieval.reranker import DenseRerankerRetriever, LearnedReranker
    from evidenceflow.tracing import RunTraceRecorder

    query = "What score was reported?"
    clock = SimpleNamespace(now=0.0)
    chunk = DocumentChunk(chunk_id="table", document_id="paper", file_name="paper.pdf",
                          content="The reported score is 10.", token_count=6, chunk_index=0,
                          content_hash="test")

    def retrieve_dense(_query, top_k):
        clock.now = dense_done
        return [RetrievedChunk(chunk=chunk, rank=1, similarity_score=0.8)][:top_k]

    def score_pairs(_pairs):
        assert deadline is None
        return [0.8]

    class NavigationReply:
        def generate_json(self, *_args, **_kwargs):
            if clock.now == 0.0:
                return '{"action":"search","query":"reported score"}'
            assert clock.now == dense_done
            assert remaining_llm_time() == (deadline - dense_done if deadline is not None else None)
            return '{"action":"answer"}'

    class AnswerFromEvidence:
        def generate(self, _query, context):
            assert clock.now == dense_done
            assert remaining_llm_time() == (deadline - dense_done if deadline is not None else None)
            clock.now += 1
            (entry,) = context.entries
            return GeneratedAnswer(status="answered", answer_text=f"The score is 10 {entry.source_label}.")

    recorder = RunTraceRecorder()
    recorder.start_run(query)
    retrieval = DenseRerankerRetriever(
        SimpleNamespace(retrieve=retrieve_dense), LearnedReranker(SimpleNamespace(score_pairs=score_pairs)),
        candidate_pool_k=1, reranker_input_k=1, final_top_k=1, trace_recorder=recorder,
    )
    identity = EvidenceIndexIdentity(collection_name="test", index_signature="test-signature",
                                     chunk_count=1, governance="lifecycle_active")
    agent = AdaptiveAgentService(
        EvidenceTools(retrieval, EvidenceNavigator([chunk], identity)),
        ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 4096),
        AnswerFromEvidence(), decision_llm=NavigationReply(), navigation=AutonomousNavigation(None),
        clock=lambda: clock.now, trace_recorder=recorder,
    )

    limits = {"deadline_seconds": deadline} if deadline is not None else None
    if deadline is not None and dense_done >= deadline:
        with pytest.raises(DeadlineExceeded):
            agent.run(query, run_limits=limits)
        assert not any(event.name == "generation.started" for event in recorder.events)
        return

    answer = agent.run(query, run_limits=limits)

    assert answer.llm_calls == 3
    assert answer.answer.sources[0].chunk_id == "table"
    events = {event.name: event.payload for event in recorder.events}
    assert events["rerank.completed"]["results"][0]["reranker_score"] == (None if deadline is not None else 0.8)


@pytest.mark.parametrize('punctuation', ['?', ''])
def test_quantity_parts_allow_supported_explanation_instead_of_verbatim_value(punctuation):
    """数量问答允许解释监督对象；逐字查值不能把有原文支持的数量答案误判为缺证。"""
    from evidenceflow.domain.question import QuestionPlan

    passages = (
        "We supervise the coarse, intermediate and complete outputs at three stages.",
        "The sum of the four CD losses on the seed and three refined point clouds is the completion loss.",
    )
    chunks = [DocumentChunk(chunk_id=name, document_id=name, file_name=name+'.pdf', content=text,
                            token_count=30, chunk_index=0, content_hash='test')
              for name, text in zip(('alpha', 'beta'), passages, strict=True)]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(range(len(text.split())))), 1000).build(
        [RetrievedChunk(chunk=chunk, rank=index, similarity_score=1) for index, chunk in enumerate(chunks, 1)])
    plan = QuestionPlan(parts=(f'At how many outputs does Alpha apply supervision{punctuation}',
                               f'At how many outputs does Beta apply supervision{punctuation}'),
                        search_query='At how many outputs do Alpha and Beta each apply supervision?',
                        part_documents=('alpha', 'beta'))
    payload = {'parts': [
        {'answer': {'text': text, 'evidence': [{'source_label': f'[S{index}]', 'quote': quote}]}, 'purpose': None}
        for index, text, quote in [(1, 'Alpha supervises three outputs: coarse, intermediate and complete.', passages[0]),
                                   (2, 'Beta supervises four outputs: the seed and three refinements.', passages[1])]
    ]}
    answer = Generator(Replies(*({'parts': [part]} for part in payload['parts']))).generate(plan.search_query, context, plan=plan)
    assert answer.missing_parts == ()
    assert 'three outputs' in answer.answer_text and 'four outputs' in answer.answer_text


@pytest.mark.parametrize('shared', [False, True])
def test_scoped_generation_pairs_requests_with_original_sources_without_duplication(shared):
    """条件和原文同组展示；共享证据只出现一次，标签不重排，空范围仍显示待答题项。"""
    import re
    from evidenceflow.domain.question import QuestionPlan

    parts = ('除了合成物体数据，Alpha 还测了哪些真实扫描或场景数据？',
             '除了合成物体数据，Beta 还测了哪些真实扫描或场景数据？', 'Gamma 的数据是什么？')
    passages = ('Alpha evaluated real scans and indoor scenes.', 'Beta evaluated depth scans.', 'An unrelated paper.')
    chunks = [DocumentChunk(chunk_id=name, document_id=name, file_name=name+'.pdf', content=text,
                            token_count=20, chunk_index=0, content_hash='test')
              for name, text in zip(('alpha', 'beta', 'other'), passages, strict=True)]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 2000).build(
        [RetrievedChunk(chunk=chunk, rank=index, similarity_score=1) for index, chunk in enumerate(chunks, 1)])
    plan = QuestionPlan(parts=parts, search_query='Alpha、Beta 各自的数据是什么？')
    allowed = {0: ('alpha', 'beta') if shared else ('alpha',), 1: ('beta',), 2: ()}
    client = Replies({'parts': [{'answer': None, 'purpose': None} for _ in parts]})
    messages = []
    invoke = client.generate_json
    def capture(sent, **kwargs):
        messages.extend(sent)
        return invoke(sent, **kwargs)
    client.generate_json = capture
    generator = Generator(client)
    generator.generate(plan.search_query, context, plan=plan, part_chunks=allowed)
    prompt = messages[1].content
    groups = re.findall(r'<REQUEST_SCOPE>(.*?)</REQUEST_SCOPE>', prompt, re.S)
    assert groups, '题项白名单不能只作为全局正文末尾的独立数组'
    alpha = next(group for group in groups if passages[0] in group)
    beta = next(group for group in groups if passages[1] in group)
    assert parts[0] in alpha and parts[1] not in alpha
    assert parts[1] in beta and (parts[0] in beta) == shared
    assert '[S1]' in alpha and '[S2]' in beta
    assert any(parts[2] in group and 'No allowed sources' in group for group in groups)
    assert all(prompt.count(text) == 1 for text in passages[:2])
    assert passages[2] not in prompt
    assert generator.last_diagnostics['visible_chunk_ids'] == ('alpha', 'beta')


@pytest.mark.parametrize(("structured", "mode"), [(False, "json_schema"), (True, None), (True, "json_schema")])
def test_local_llm_request_options_reach_the_sdk_from_settings(monkeypatch, structured, mode):
    """本地验收使用的推理与采样参数必须经过正式装配，不能只在脚本里临时注入。"""
    from evidenceflow import runtime
    from evidenceflow.config import Settings
    from evidenceflow.domain.generation import LLMMessage

    requests = []
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))])
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr('evidenceflow.llm.openai_compatible.OpenAI', lambda **kwargs: sdk)
    monkeypatch.delenv("LLM_STRUCTURED_OUTPUT_MODE", raising=False)
    if mode is not None:
        monkeypatch.setenv("LLM_STRUCTURED_OUTPUT_MODE", mode)
    settings = Settings(_env_file=None, llm_api_key='local-placeholder', llm_thinking='auto',
                        llm_reasoning_effort='none', llm_presence_penalty=0.0)
    client = runtime.build_llm_client(settings)
    messages = [LLMMessage(role='user', content='Return JSON.')]
    if structured:
        client.generate_json(messages, schema_name='local', json_schema={'type': 'object'})
    else:
        client.generate(messages)
    assert requests[0]['reasoning_effort'] == 'none'
    assert requests[0]['presence_penalty'] == 0.0
    assert 'extra_body' not in requests[0]
    if not structured:
        assert 'response_format' not in requests[0]
    elif mode is None:
        assert requests[0]['response_format'] == {'type': 'json_object'}
    else:
        assert requests[0]['response_format'] == {
            'type': 'json_schema', 'json_schema': {'name': 'local', 'strict': True, 'schema': {'type': 'object'}},
        }


def test_local_request_does_not_mix_two_thinking_protocols():
    """两种协议同时配置无法确定服务行为，须在装配前明确选择。"""
    from pydantic import ValidationError
    from evidenceflow.config import Settings

    with pytest.raises(ValidationError, match='LLM_THINKING'):
        Settings(_env_file=None, llm_thinking='disabled', llm_reasoning_effort='none')


@pytest.mark.parametrize('invalid', ['Alpha uses reconstruction.', 'Alpha uses reconstruction [S99].'])
def test_default_agent_repairs_citations_inside_generation_reserve(invalid):
    """默认 Agent 与其他入口共用引文合同，缺引或越界引用只占一次修复额度。"""
    chunk = DocumentChunk(chunk_id='alpha', document_id='alpha', file_name='alpha.pdf',
                          content='Alpha uses reconstruction.', token_count=6, chunk_index=0, content_hash='test')
    tools = SimpleNamespace(search=lambda query: [RetrievedChunk(chunk=chunk, rank=1, similarity_score=1)])
    generator = Generator(Replies({'status': 'answered', 'answer': invalid},
                                  {'status': 'answered', 'answer': 'Alpha uses reconstruction [S1].'}))
    service = AdaptiveAgentService(tools, ContextBuilder(SimpleNamespace(encode=lambda s: list(map(ord, s))), 2000), generator,
                                   decision_llm=Replies({'action': 'answer'}), clock=lambda: 0, llm_calls_max=3)
    result = service.run('Explain Alpha.')
    assert result.llm_calls == 3
    assert result.answer.sources[0].chunk_id == 'alpha'
    assert generator.last_diagnostics['repair_succeeded']


def test_default_agent_charges_failed_citation_repair(monkeypatch):
    """修复请求失败仍计入共享预算，服务错误保持原类型并向调用方传播。"""
    from evidenceflow.llm import LLMError
    expected = LLMError('repair unavailable')
    class FailingRepair(Replies):
        def generate_json(self, *args, **kwargs):
            reply = next(self.replies)
            if isinstance(reply, Exception):
                raise reply
            return json.dumps(reply)

    chunk = DocumentChunk(chunk_id='alpha', document_id='alpha', file_name='alpha.pdf',
                          content='Alpha uses reconstruction.', token_count=6, chunk_index=0, content_hash='test')
    tools = SimpleNamespace(search=lambda query: [RetrievedChunk(chunk=chunk, rank=1, similarity_score=1)])
    service = AdaptiveAgentService(tools, ContextBuilder(SimpleNamespace(encode=lambda s: list(map(ord, s))), 2000),
                                   Generator(FailingRepair({'status':'answered','answer':'Missing citation.'}, expected)),
                                   decision_llm=Replies({'action':'answer'}), clock=lambda:0, llm_calls_max=3)
    charges = []
    charge = service._charge
    def observed(**changes):
        charge(**changes)
        charges.append(service._current_budget().llm_calls)
    monkeypatch.setattr(service, '_charge', observed)
    with pytest.raises(LLMError) as raised:
        service.run('Explain Alpha.')
    assert raised.value is expected and charges[-1] == 3


def _scoped_generation_service(*, missing=False, searches=2, calls=5, no_new=False):
    """构造两篇各自查值的真实来源合同，模型是否缺项决定有无同篇补搜。"""
    from dataclasses import replace
    from evidenceflow.domain.question import QuestionPlan

    chunks = [DocumentChunk(chunk_id=key, document_id=doc, file_name=doc+'.pdf', content=text,
                            token_count=6, chunk_index=index, content_hash='test')
              for key, doc, text, index in [('a', 'alpha', 'Alpha uses 3 layers.', 0),
                                             ('b', 'beta', 'Beta uses 4 layers.', 0),
                                             ('c', 'beta', 'The setting uses 4 layers.', 1)]]
    plan = QuestionPlan(parts=('How many layers does Alpha use?', 'How many layers does Beta use?'),
                        search_query='How many layers do Alpha and Beta each use?', part_documents=('alpha', 'beta'))
    requests = []
    class Tools(EvidenceTools):
        """保留正式证据工具身份；只替换检索结果，检查实际传入的补搜范围。"""
        def plan_query(self, query, *, document_id=None, **kwargs):
            return plan if document_id is None else replace(plan, parts=(query,), search_query=query,
                                                            document_id=document_id, part_documents=())

        def search_with_branches(self, query, *, plan=None, top_k=None):
            requests.append((query, plan.document_id))
            selected = chunks[:2] if len(requests) == 1 or no_new else [chunks[2]]
            hits = [RetrievedChunk(chunk=c, rank=i, similarity_score=1) for i,c in enumerate(selected, 1)]
            return hits, (), ('alpha', 'beta') if len(requests) == 1 else ()

    tools = Tools(SimpleNamespace(retrieve=lambda query: []), EvidenceNavigator(chunks, EvidenceIndexIdentity(
        collection_name='test', chunk_count=3, governance='settings_fallback')))
    def claim(text, label, quote):
        return {'answer': {'text': text, 'evidence': [{'source_label': label, 'quote': quote}]}, 'purpose': None}
    first = {'parts': [claim('3', '[S1]', chunks[0].content),
                       {'answer': None, 'purpose': None} if missing else claim('4', '[S2]', chunks[1].content)]}
    class PartGenerator(Generator):
        """让补搜答文引用实际装入的块，避免把 Context 标签顺序写死为测试条件。"""
        def generate(self, query, context, **kwargs):
            if len(requests) > 1:
                labels = {entry.chunk_id: entry.source_label for entry in context.entries}
                assert kwargs['retained_parts'] == {0: f"3 {labels['a']}"}
                # 只提供缺项回复；若误重生成首项，来源校验或迭代器会使测试失败。
                self._llm_client = Replies({'parts': [claim('4', labels['c'], chunks[2].content)]})
            return super().generate(query, context, **kwargs)

    generator = PartGenerator(Replies(*({'parts': [part]} for part in first['parts'])))
    service = AdaptiveAgentService(tools, ContextBuilder(SimpleNamespace(encode=lambda s: list(map(ord, s))), 4000), generator,
                                   decision_llm=Replies(), clock=lambda: 0, searches_max=searches, llm_calls_max=calls)
    return service, generator, requests, plan


def test_scoped_parts_generate_independently_without_duplicate_evidence_review():
    """证据齐全时直接逐项生成，来源白名单与逐字摘录仍经正式合同检查。"""
    service, generator, requests, plan = _scoped_generation_service()
    result = service.run(plan.search_query)
    assert result.llm_calls == 2 and result.searches == 1
    assert result.actions == ('search', 'answer') and result.answer.missing_parts == ()
    assert {s.document_id for s in result.answer.sources} == {'alpha', 'beta'}


def test_numbered_table_read_leaves_search_for_the_other_paper():
    """一篇直接读编号表，另一篇独立检索，答文引用真实的列、行与表题块。"""
    from evidenceflow.domain.question import QuestionPlan

    chunks = [DocumentChunk(chunk_id=key, document_id=doc, file_name=f'{doc}.pdf', content=text,
                            token_count=12, chunk_index=index, content_hash='test', page_start=page, page_end=page)
              for key, doc, index, page, text in [
                  ('a', 'alpha', 0, 3, 'The decoder predicts the missing tokens.'),
                  ('caption', 'beta', 0, 9, 'Table 1: Accuracy ×1000.'),
                  ('header', 'beta', 1, 9, 'Method\nAverage'),
                  ('rows', 'beta', 2, 9, 'Baseline\n8.38\nBeta\n6.74'),
                  ('other', 'beta', 3, 10, 'Table 10: Baseline\n1.23'),
              ]]
    parts = ('What does Alpha predict?', 'What are the two Average scores and metric in Beta Table 1?')
    plan = QuestionPlan(parts=parts, search_query=' '.join(parts), part_documents=('alpha', 'beta'))
    searches = []

    class Retriever:
        def retrieve(self, query, *, document_id):
            searches.append((query, document_id))
            return [RetrievedChunk(chunk=chunks[0], rank=1, similarity_score=1)]

    def reply(text, *quotes):
        return {'parts': [{'answer': {'text': text, 'evidence': [
            {'source_label': label, 'quote': quote} for label, quote in quotes]}, 'purpose': None}]}

    class ScopedReplies(Replies):
        """生成输入只包含当前请求，避免模型顺带回答另一项并生成错误的缺证提示。"""
        requests = iter(parts)

        def generate_json(self, messages, **kwargs):
            request = next(self.requests)
            other = next(part for part in parts if part != request)
            assert request in messages[-1].content and other not in messages[-1].content
            return super().generate_json(messages, **kwargs)

    identity = EvidenceIndexIdentity(collection_name='tables', chunk_count=len(chunks), governance='settings_fallback')
    tools = EvidenceTools(Retriever(), EvidenceNavigator(chunks, identity))
    service = AdaptiveAgentService(tools, ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 4000),
        Generator(ScopedReplies(reply('The decoder predicts missing tokens.', ('[S4]', chunks[0].content)),
                                reply('8.38 and 6.74, Accuracy ×1000.', ('[S1]', chunks[1].content),
                                      ('[S3]', chunks[3].content)))), decision_llm=Replies(), clock=lambda: 0)
    result = service.run(plan.search_query, question_plan=plan)
    assert searches == [(parts[0], 'alpha')]
    assert result.actions == ('open', 'search', 'answer') and result.answer.missing_parts == ()
    assert {source.chunk_id for source in result.answer.sources} == {'a', 'caption', 'rows'}
    assert result.generation_context_chunk_ids == ('caption', 'header', 'rows', 'a')


@pytest.mark.parametrize('limit', [None, 'searches', 'calls', 'no_new'])
def test_scoped_parts_recover_only_a_missing_part_within_existing_budget(limit):
    """缺项补证只查对应论文；无额度或无新原文时保留已有答案及其缺项标记。"""
    service, generator, requests, plan = _scoped_generation_service(
        missing=True, searches=1 if limit == 'searches' else 2,
        calls=2 if limit == 'calls' else 5, no_new=limit == 'no_new')
    result = service.run(plan.search_query)
    if limit in ('searches', 'calls'):
        assert len(requests) == 1 and result.llm_calls == 2
    else:
        assert requests[-1] == (plan.parts[1], 'beta') and result.searches == 2
        assert result.llm_calls == (2 if limit == 'no_new' else 3)
    assert result.answer.missing_parts == (() if limit is None else (2,))
    assert result.answer.sources[0].document_id == 'alpha'


@pytest.mark.parametrize("scenario", ["answer", "quote_prefix", "quote_prefix_rejected", "stitched_quote",
                                      "missing", "unverified", "timeout", "late", "bad_output",
                                      "cancel", "llm_budget", "other_snapshot", "semantic_reject", "review_timeout",
                                      "verification_budget", "bad_review", "review_config_error", "revision_config_error",
                                      "production_default"])
def test_adaptive_reuses_only_scored_same_paper_evidence_and_restores_the_first_answer(scenario, monkeypatch):
    """走正式分支检索和引用合同，按首答后的时间预算验证提交、回退和取消。"""
    from evidenceflow.agent.policy import RunCancelled
    from evidenceflow.domain.question import QuestionPlan
    from evidenceflow.llm.base import LLMConfigurationError, remaining_llm_time
    from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever
    from evidenceflow.retrieval.reranker import DenseRerankerRetriever, LearnedReranker

    first = "Alpha uses an F1 score for evaluation."
    beta_excerpt = "Beta compared batch sizes of 16 and 32."
    initial_beta = (beta_excerpt + " It also evaluated a batch size of 64." if scenario == "unverified"
                    else "Beta uses a two-stage classifier.")
    second = ("Beta predicts yes, no, and span labels." if scenario != "missing"
              else "Beta uses dropout during training.")
    beta_question = "Which batch sizes did Beta compare?" if scenario == "unverified" else "Which labels does Beta predict?"
    if scenario == "semantic_reject":
        beta_question = "Where in each document must the answer appear for training?"
        second = "Beta treats the answer as a substring of a source document."
    plan = QuestionPlan(parts=("Which metric does Alpha use?", beta_question),
                        search_query="Which metric does Alpha use? " + beta_question,
                        part_documents=("alpha", "beta"))
    chunks = [DocumentChunk(chunk_id=key, document_id=doc, file_name=doc + ".pdf", content=body,
                            token_count=8, chunk_index=index, page_start=page, page_end=page, content_hash="test")
              for key, doc, body, index, page in [("alpha-metric", "alpha", first, 0, 3),
                                                   ("beta-overview", "beta", initial_beta, 0, 4),
                                                   ("beta-detail", "beta", second, 1, 9)]]
    recall = []

    def retrieve(query, top_k, document_id=None):
        recall.append((query, document_id))
        eligible = [chunk for chunk in chunks if document_id is None or chunk.document_id == document_id]
        if scenario == "other_snapshot":
            eligible = [chunk.model_copy(update={"page_start": 10, "page_end": 10}) if chunk.chunk_id == "beta-detail"
                        else chunk for chunk in eligible]
        return [RetrievedChunk(chunk=chunk, rank=rank, similarity_score=1 / rank)
                for rank, chunk in enumerate(eligible[:top_k], 1)]

    def score(pairs):
        return [2.0 if body.endswith(first) or body.endswith(initial_beta) else 1.0 for _, body in pairs]

    def claim(answer=None, label=None, quote=None):
        content = {"text": answer, "evidence": [{"source_label": label, "quote": quote}]} if answer else None
        return json.dumps({"parts": [{"answer": content, "purpose": None}]})

    clock = SimpleNamespace(now=0.0, stopped=False)
    sent = []
    review_requests = []

    class Client:
        def generate_json(self, messages, **kwargs):
            prompt = messages[1].content
            sent.append(prompt)
            call = len(sent)
            if call == 1:
                assert first in prompt and second not in prompt
                return claim("F1 score", "[S1]", first)
            if call == 2:
                assert initial_beta in prompt and second not in prompt
                clock.now = 16.5
                if scenario == "unverified":
                    return claim("16, 32, and 64", "[S2]", beta_excerpt)
                return claim()
            if kwargs["schema_name"] == "part_completion_review":
                material = json.loads(prompt)
                assert material["question"] == plan.parts[0] and material["original_question"] == plan.search_query
                assert material["cited_sources"] == [{"source_label": "[S1]", "passage": first}]
                return json.dumps(_part_verdict("Alpha's metric", "F1 score", "[S1]", first))
            if scenario == "unverified":
                assert kwargs["schema_name"] == "quantity_evidence_review"
                assert beta_excerpt in prompt and second not in prompt
                return "{}"
            if kwargs["schema_name"] == "part_revision_review":
                material = json.loads(prompt)
                review_requests.append(material)
                assert material["question"] == beta_question and material["original_question"] == plan.search_query
                assert material["cited_sources"] == [{"source_label": "[S2]", "passage": second}]
                assert remaining_llm_time() > 0
                if scenario == "review_timeout":
                    clock.now = 20.0
                    remaining_llm_time()
                if scenario == "semantic_reject":
                    return json.dumps(_part_verdict("position of training answers in the document", None, "[S2]", second,
                                                    complete=False))
                if scenario == "quote_prefix_rejected":
                    return json.dumps(_part_verdict("Beta's supported answer types", None, "[S2]", second,
                                                    complete=False))
                if scenario == "bad_review":
                    return '{"verdicts":[{"answers_outcome":"yes","supported":true}]}'
                if scenario == "review_config_error":
                    raise LLMConfigurationError("test review transport configuration")
                return json.dumps(_part_verdict("Beta's supported answer types", "yes, no, and span", "[S2]", second))
            assert first not in prompt and initial_beta not in prompt and second in prompt
            assert remaining_llm_time() > 0
            if scenario == "timeout":
                clock.now = 20.0
                remaining_llm_time()
            if scenario == "late":
                clock.now = 20.1
            if scenario == "cancel":
                clock.stopped = True
            if scenario == "missing":
                return claim()
            if scenario == "revision_config_error":
                raise LLMConfigurationError("test revision transport configuration")
            if scenario == "bad_output":
                return "invalid JSON"
            if scenario == "verification_budget" and call == 4:
                return "invalid JSON"
            if scenario != "late":
                clock.now = 17.0
            if scenario == "semantic_reject":
                return claim("The answer must be a substring of a source document.", "[S2]", second)
            if scenario in {"quote_prefix", "quote_prefix_rejected"}:
                answer = "yes, no, and span" if scenario == "quote_prefix" else "yes, no, and span, restricted to training"
                return claim(answer, "[S2]", second + " This continuation is outside the displayed passage.")
            if scenario == "stitched_quote":
                return claim("yes, no, and span", "[S2]", "Beta predicts yes and span labels.")
            return claim("yes, no, and span", "[S2]", second)

    base = DenseRerankerRetriever(SimpleNamespace(retrieve=retrieve), LearnedReranker(SimpleNamespace(score_pairs=score)),
                                  candidate_pool_k=2, reranker_input_k=2, final_top_k=2)
    retriever = ClauseBranchRetriever(base, None, dense_depth=2, clause_pool_k=2, bm25_k=0, pair_budget=5, final_top_k=2)
    identity = EvidenceIndexIdentity(collection_name="test", chunk_count=len(chunks), governance="settings_fallback")
    tools = EvidenceTools(retriever, EvidenceNavigator(chunks, identity))
    builder = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 4000)
    if scenario == "production_default":
        from evidenceflow import runtime
        from evidenceflow.config import Settings

        # 保留正式装配入口，只替换依赖外部 I/O 的组件；默认首轮不能生成备用分支数据。
        retrieve_plan = retriever.retrieve_plan

        def ordinary_search(plan, top_k=None):
            result = retrieve_plan(plan, top_k)
            assert result.scored_clause_hits == ()
            assert result.original_candidate_ids == ()
            return result

        monkeypatch.setattr(retriever, "retrieve_plan", ordinary_search)
        monkeypatch.setattr(runtime, "build_evidence_tools", lambda *a, **kw: tools)
        monkeypatch.setattr(runtime, "build_context_builder", lambda *a, **kw: builder)
        monkeypatch.setattr(runtime, "build_generator", lambda *a, **kw: Generator(Client()))
        monkeypatch.setattr(runtime, "build_llm_client", lambda *a, **kw: Replies())
        service = runtime.build_agent_service(Settings(_env_file=None, agent_adaptive_searches_max=1))
        service.clock = lambda: clock.now
    else:
        service = AdaptiveAgentService(tools, builder, Generator(Client()), decision_llm=Replies(),
                                       clock=lambda: clock.now, searches_max=1, reuse_scored_clauses=True,
                                       deadline_seconds=20.0,
                                       llm_calls_max=4 if scenario == "llm_budget" else 5)
    if scenario == "cancel":
        with pytest.raises(RunCancelled):
            service.run(plan.search_query, question_plan=plan, cancelled=lambda: clock.stopped)
        return
    result = service.run(plan.search_query, question_plan=plan)

    assert recall == [(plan.parts[0], "alpha"), (plan.parts[1], "beta"), (plan.search_query, None)]
    assert result.searches == 1 and result.opens == 0
    assert result.evidence[0].chunk_id == "alpha-metric" and result.evidence[0].cited
    assert [hit.chunk.chunk_id for hit in result.answer.retrieved_chunks] == ["alpha-metric", "beta-overview"]
    expected_calls = {"llm_budget": 3, "other_snapshot": 3, "missing": 4, "unverified": 4, "timeout": 4, "late": 4,
                      "revision_config_error": 4, "production_default": 2, "verification_budget": 4,
                      "bad_output": 4, "stitched_quote": 4}
    assert result.llm_calls == len(sent) == expected_calls.get(scenario, 5)
    if scenario == "semantic_reject":
        assert review_requests[0]["proposed_answer"] == "The answer must be a substring of a source document. [S2]"
    assert len(review_requests) == int(scenario in {
        "answer", "quote_prefix", "quote_prefix_rejected", "semantic_reject", "review_timeout",
        "bad_review", "review_config_error",
    })
    if scenario in {"answer", "quote_prefix"}:
        assert result.answer.answer == "1. F1 score [S1]\n2. yes, no, and span [S2]"
        assert [(s.chunk_id, s.page_start) for s in result.answer.sources] == [("alpha-metric", 3), ("beta-detail", 9)]
        assert result.answer.missing_parts == ()
        assert result.generation_context_chunk_ids == ("alpha-metric", "beta-detail")
        assert result.supplemental_context_chunk_ids == ()
    else:
        marker = ("Evidence verification for this part is incomplete." if scenario == "unverified"
                  else "Insufficient evidence for this part.")
        assert result.answer.answer == "1. F1 score [S1]\n2. " + marker
        assert [(s.chunk_id, s.page_start) for s in result.answer.sources] == [("alpha-metric", 3)]
        assert result.answer.missing_parts == (() if scenario == "unverified" else (2,))
        assert result.answer.unverified_parts == ((2,) if scenario == "unverified" else ())
        assert result.generation_context_chunk_ids == ("alpha-metric", "beta-overview")
        assert all(item.chunk_id != "beta-detail" for item in result.evidence)


@pytest.mark.parametrize("failure", ["later_invalid", "both_invalid", "one_slot", "deadline"])
def test_adaptive_independent_review_keeps_only_verified_parts(failure):
    """两篇首答都有草稿，后续复核失败或没有额度时只交付已通过的题项。"""
    from evidenceflow.domain.question import QuestionPlan

    alpha = "Alpha uses dropout for regularization."
    beta = "Beta pools features with max pooling."
    plan = QuestionPlan(parts=("How does Alpha regularize?", "How does Beta pool features?"),
                        search_query="How does Alpha regularize? How does Beta pool features?",
                        part_documents=("alpha", "beta"))
    chunks = [
        DocumentChunk(chunk_id=doc, document_id=doc, file_name=doc + ".pdf", content=passage,
                      token_count=8, chunk_index=0, page_start=page, page_end=page, content_hash="test")
        for doc, passage, page in [("alpha", alpha, 3), ("beta", beta, 9)]
    ]
    hits = [RetrievedChunk(chunk=chunk, rank=rank, similarity_score=1 / rank)
            for rank, chunk in enumerate(chunks, 1)]
    clock = SimpleNamespace(now=0.0)
    calls = []

    class Client:
        def generate_json(self, messages, *, schema_name, json_schema):
            calls.append(schema_name)
            if schema_name == "grounded_parts":
                passage, label, answer = ((alpha, "[S1]", "dropout") if len(calls) == 1
                                          else (beta, "[S2]", "max pooling"))
                assert passage in messages[-1].content
                return json.dumps({"parts": [{"answer": {"text": answer, "evidence": [
                    {"source_label": label, "quote": passage}
                ]}, "purpose": None}]})
            material = json.loads(messages[-1].content)
            if failure == "deadline" and material.get("question") == plan.parts[1]:
                from evidenceflow.llm.base import remaining_llm_time

                clock.now = 19.8
                remaining_llm_time()
            if failure == "both_invalid" or material.get("question") != plan.parts[0]:
                return '{"verdicts":['
            assert material["cited_sources"] == [{"source_label": "[S1]", "passage": alpha}]
            return json.dumps(_part_verdict("Alpha's regularization", "dropout", "[S1]", alpha))

    def retrieve(query, top_k=None, document_id=None):
        return [hit for hit in hits if document_id is None or hit.chunk.document_id == document_id][:top_k]

    identity = EvidenceIndexIdentity(collection_name="test", chunk_count=len(chunks), governance="settings_fallback")
    tools = EvidenceTools(SimpleNamespace(retrieve=retrieve), EvidenceNavigator(chunks, identity))
    builder = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 4000)
    service = AdaptiveAgentService(tools, builder, Generator(Client()), decision_llm=Replies(),
                                   clock=lambda: clock.now, searches_max=1, reuse_scored_clauses=True,
                                   llm_calls_max=3 if failure == "one_slot" else 5)
    result = service.run(plan.search_query, question_plan=plan)
    assert calls == ["grounded_parts"] * 2 + ["part_completion_review"] * (
        1 if failure == "one_slot" else 2
    )
    assert result.llm_calls == len(calls)
    if failure == "both_invalid":
        assert result.answer.unverified_parts == (1, 2)
        assert not result.answer.sources
    else:
        assert "dropout [S1]" in result.answer.answer
        assert result.answer.unverified_parts == (2,)
        assert [(s.chunk_id, s.page_start) for s in result.answer.sources] == [("alpha", 3)]
    assert result.answer.missing_parts == ()


def test_part_revision_review_uses_the_production_json_object_protocol():
    """使用真实客户端的 JSON 请求组装，只在 SDK 发送边界提供本地回复。"""
    from evidenceflow.llm.openai_compatible import OpenAICompatibleLLMClient

    requests = []

    def complete(**kwargs):
        requests.append(kwargs)
        reply = SimpleNamespace(content=json.dumps(_part_verdict("Beta's method", "Dropout", "[S1]", "Beta uses dropout.")))
        return SimpleNamespace(choices=[SimpleNamespace(message=reply, finish_reason="stop")], usage=None)

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    client = OpenAICompatibleLLMClient(api_key="test-only", base_url="https://example.test/v1", model="test", _client=sdk)
    chunk = DocumentChunk(chunk_id="method", document_id="beta", file_name="beta.pdf", content="Beta uses dropout.",
                          token_count=3, chunk_index=0, content_hash="test")
    builder = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 1000)
    context = builder.build([RetrievedChunk(chunk=chunk, rank=1, similarity_score=1)])

    assert Generator(client).review_part_revision("What does each use?", "What does Beta use?", "Dropout [S1]", context.entries)
    request, = requests
    assert request["response_format"] == {"type": "json_object"}
    assert '"verdicts"' in request["messages"][0]["content"]


def test_cached_part_reserves_one_slot_for_the_highest_eligible_original_hit(monkeypatch):
    """换证保留重排首块，再交叉选整题排名中篇内已评分且首答未见的块。"""
    from evidenceflow.domain.chunk import RerankedRetrievedChunk
    from evidenceflow.domain.question import QuestionPlan
    from evidenceflow.retrieval.clause_branch import ClauseSearchResult

    rows = {
        "alpha": ("alpha", "Alpha uses 3 layers."),
        "seen-one": ("beta", "Beta uses the document collection for training."),
        "seen-two": ("beta", "Each answer appears somewhere in a document."),
        "rerank-head": ("beta", "The documents have different lengths."),
        "dense-head": ("beta", "The test set measures answer recall."),
        "answer": ("beta", "Beta trains only on documents containing the answer in the first 400 tokens."),
        "unscored": ("beta", "For related experiments, a formal threshold may apply."),
    }
    chunks = {key: DocumentChunk(chunk_id=key, document_id=paper, file_name=paper + ".pdf", content=text,
                                 chunk_index=i, token_count=10, content_hash="test")
              for i, (key, (paper, text)) in enumerate(rows.items())}

    def rank(key, order, dense, *, scored=True):
        return RerankedRetrievedChunk(chunk=chunks[key], rank=order, candidate_rank=dense,
                                     similarity_score=1 / dense, reranker_score=1 / order if scored else None)

    alpha, old_one, old_two = rank("alpha", 1, 1), rank("seen-one", 1, 3), rank("seen-two", 2, 4)
    beta = (old_one, old_two, rank("rerank-head", 3, 1), rank("dense-head", 4, 2),
            rank("answer", 9, 6), rank("unscored", 10, 5, scored=False))
    hits = [alpha, old_one.model_copy(update={"rank": 2}), old_two.model_copy(update={"rank": 3})]
    result = ClauseSearchResult(hits, (("alpha",), ("seen-one", "seen-two")), ("alpha", "beta"), ((alpha,), beta),
                                ("alpha", "seen-one", "unscored", "answer", "dense-head"))
    retriever = _catalog_scope_retriever()
    monkeypatch.setattr(retriever, "retrieve_plan", lambda *args, **kwargs: result)
    tools = EvidenceTools(retriever, EvidenceNavigator(list(chunks.values()), EvidenceIndexIdentity(
        collection_name="test", chunk_count=len(chunks), governance="settings_fallback")))
    parts = ("How many layers does Alpha use?", "Where in a document must Beta's training answer appear?")
    plan = QuestionPlan(parts=parts, search_query=" ".join(parts), part_documents=("alpha", "beta"))

    def claim(text, label, key):
        return {"parts": [{"purpose": None, "answer": {"text": text, "evidence": [
            {"source_label": label, "quote": chunks[key].content}]}}]}

    class Client(Replies):
        def generate_json(self, messages, **kwargs):
            if "first 400 tokens" in messages[1].content and kwargs["schema_name"] == "grounded_parts":
                assert all(chunks[key].content not in messages[1].content
                           for key in ("seen-one", "seen-two", "unscored", "dense-head"))
                assert chunks["rerank-head"].content in messages[1].content
            return super().generate_json(messages, **kwargs)

    llm = Client(claim("3", "[S1]", "alpha"), {"parts": [{"answer": None, "purpose": None}]},
                 claim("Within the first 400 tokens.", "[S3]", "answer"),
                 _part_verdict("training answer position", "first 400 tokens", "[S3]", chunks["answer"].content))
    builder = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 2000)
    service = AdaptiveAgentService(tools, builder, Generator(llm), decision_llm=Replies(), reuse_scored_clauses=True,
                                   searches_max=1, clock=lambda: 0.0)
    answer = service.run(plan.search_query, question_plan=plan)
    assert answer.searches == 1 and answer.llm_calls == 4
    assert answer.generation_context_chunk_ids == ("alpha", "rerank-head", "answer")
    assert [source.chunk_id for source in answer.answer.sources] == ["alpha", "answer"]


def test_independent_generation_cannot_send_a_call_beyond_agent_budget():
    """首项用完两次额度后，第二项不能先发出再补记超额；错误路径仍计入已发调用。"""
    from evidenceflow.agent.policy import BudgetExceeded

    service, generator, _, plan = _scoped_generation_service(calls=2)
    class RepairFirst:
        calls = 0
        def generate_json(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return 'invalid JSON'
            return json.dumps({'parts': [{'answer': {'text': '3', 'evidence': [
                {'source_label': '[S1]', 'quote': 'Alpha uses 3 layers.'}]}, 'purpose': None}]})
    client = RepairFirst()
    generator._llm_client = client
    charges = []
    original = service._charge
    def charge(**changes):
        original(**changes)
        charges.append(service._current_budget().llm_calls)
    service._charge = charge
    with pytest.raises(BudgetExceeded, match='before generation'):
        service.run(plan.search_query)
    assert client.calls == charges[-1] == 2

TRAINING_QUERY = (
    "Alpha adds an extra training task for its decoder, and the earlier network also trains a discriminator. "
    "What does each of these additions consist of?"
)


@pytest.mark.parametrize('conflict', [None, 'catalog', 'file_alias'])
def test_training_source_is_planned_once_and_keeps_name_conflicts(conflict):
    """训练主语在计划中绑定唯一来源；目录或文件别名重名时不在执行阶段重新猜测。"""
    from evidenceflow.tracing import RunTraceRecorder, trace_scope

    options = {'exact_paper_names': {'alpha': 'target'}}
    if conflict == 'catalog':
        options['catalog_names'] = {'alpha': {'other'}}
    elif conflict == 'file_alias':
        options['paper_aliases'] = {'alpha': 'other'}
    retriever = _catalog_scope_retriever(**options)
    plan = retriever.plan_query(TRAINING_QUERY)
    expected = 'target' if conflict is None else None
    assert plan.part_documents == (expected, None)
    recorder = RunTraceRecorder(tool_details=True)
    recorder.start_run(TRAINING_QUERY)
    with trace_scope(recorder):
        retriever.retrieve_plan(plan, top_k=3)
    planned = next(e.payload for e in recorder.events if e.name == 'retrieval.branch.planned')
    assert planned['queries'][0]['document_id'] == expected
    assert retriever.plan_query(TRAINING_QUERY, document_id='target').document_id == 'target'


def test_unbound_training_plan_stays_unbound_during_execution():
    """调用方提供的未定向计划不能在检索内部被悄悄补成另一份来源合同。"""
    from evidenceflow.domain.question import plan_question
    from evidenceflow.tracing import RunTraceRecorder, trace_scope

    retriever = _catalog_scope_retriever(exact_paper_names={'alpha': 'target'})
    recorder = RunTraceRecorder(tool_details=True)
    recorder.start_run(TRAINING_QUERY)
    with trace_scope(recorder):
        retriever.retrieve_plan(plan_question(TRAINING_QUERY), top_k=3)
    planned = next(e.payload for e in recorder.events if e.name == 'retrieval.branch.planned')
    assert all(branch['document_id'] is None for branch in planned['queries'])


@pytest.mark.parametrize('entry', ['rag', 'agent'])
@pytest.mark.parametrize('query', [TRAINING_QUERY, 'Which tasks do Alpha and Beta each use?'])
def test_planned_filename_scope_reaches_answer_contract(entry, query):
    """训练主语和共同属性题均贯通来源合同，两个问答入口都不能把 Beta 事实归给 Alpha。"""
    from evidenceflow.rag.service import RAGService
    from evidenceflow.retrieval.catalog import resolve_paper_aliases
    from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever
    from evidenceflow.retrieval.exact_dense import ExactDenseIndex
    from evidenceflow.retrieval.retriever import DenseRetriever
    from evidenceflow.retrieval.reranker import DenseRerankerRetriever, LearnedReranker

    chunks = [DocumentChunk(chunk_id=doc, document_id=doc, file_name=doc+'.pdf', content=text,
                            token_count=10, chunk_index=0, content_hash='test')
              for doc, text in [('beta', 'Beta uses masked token prediction.'), ('alpha', 'Alpha uses reconstruction.')]]
    dense = DenseRetriever(SimpleNamespace(embed_query=lambda query: [1., 0.]),
                           ExactDenseIndex(chunks, [[1., 0.], [.6, .8]]))
    base = DenseRerankerRetriever(dense, LearnedReranker(SimpleNamespace(score_pairs=lambda pairs: [0.] * len(pairs))),
                                 candidate_pool_k=2, reranker_input_k=2, final_top_k=2)
    files, aliases, catalog = resolve_paper_aliases(chunks, {})
    retriever = ClauseBranchRetriever(base, None, dense_depth=2, clause_pool_k=1, bm25_k=0, pair_budget=4,
                                     final_top_k=2, fusion_order='rank_aware', exact_paper_names=files,
                                     paper_aliases=aliases, catalog_names=catalog)
    builder = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 4000)
    def reply(text, label, quote):
        """首答故意借用 Beta，修复答文只引用 Alpha 的原句。"""
        return {'parts': [
            {'answer': {'text': text, 'evidence': [{'source_label': label, 'quote': quote}]}, 'purpose': None},
            {'answer': None, 'purpose': None},
        ]}
    class SourceRepliesGenerator(Generator):
        """按实际 Context 标签模拟答文，避免 Agent 取证顺序变化使测试替身引用错块。"""

        def generate(self, question, context, **kwargs):
            labels = {entry.source_reference.document_id: entry.source_reference.source_label
                      for entry in context.entries}
            initial = reply('masked token prediction', labels['beta'], chunks[0].content)
            repaired = reply('reconstruction', labels['alpha'], chunks[1].content)
            if all(kwargs['plan'].part_documents):
                self._llm_client = Replies({'parts': initial['parts'][:1]}, {'parts': repaired['parts'][:1]},
                                           {'parts': [{'answer': None, 'purpose': None}]})
            else:
                self._llm_client = Replies(initial, repaired)
            return super().generate(question, context, **kwargs)

    generator = SourceRepliesGenerator(Replies())
    if entry == 'rag':
        answer = RAGService(retriever, builder, generator).answer(query)
    else:
        identity = EvidenceIndexIdentity(collection_name='training', chunk_count=2, governance='settings_fallback')
        tools = EvidenceTools(retriever, EvidenceNavigator(chunks, identity))
        decision = ({'parts': [{'evidence': {'chunk_id': c.chunk_id, 'quote': c.content}, 'query': None}
                                for c in reversed(chunks)]}
                    if all(retriever.plan_query(query).part_documents) else {'action': 'answer'})
        agent = AdaptiveAgentService(tools, builder, generator, decision_llm=Replies(decision),
                                     search_pair_upper_bound=4, clock=lambda: 0)
        answer = agent.run(query).answer
    assert 'masked token prediction' not in answer.answer and 'reconstruction [S' in answer.answer
    assert [source.document_id for source in answer.sources] == ['alpha']
    assert generator.last_diagnostics['repair_succeeded']


@pytest.mark.parametrize('thinking,configured,override,expected_deadline', [
    ('medium', None, None, None), ('medium', None, 35.0, 35.0), (None, 20.0, None, 20.0),
])
def test_webui_keeps_deadline_independent_of_thinking(thinking, configured, override, expected_deadline):
    """仅显式设置时才启用整轮截止时间，调整思考档位不新增时限。"""
    from evidenceflow.config import Settings
    from evidenceflow.domain.answer import RAGAnswer
    from evidenceflow.webui.preferences import AgentPreferences, ModelPreferences
    from evidenceflow.webui.service import RuntimeSnapshot, ask_question

    settings = Settings(_env_file=None, llm_base_url='https://api.deepseek.com', llm_model='deepseek-flash',
                        agent_adaptive_deadline_seconds=configured)
    captured = []

    def run(query, *, run_limits=None):
        """模拟生产 Agent 消费 WebUI 传入的本轮预算。"""
        captured.append((run_limits or {}).get('deadline_seconds', configured))
        return SimpleNamespace(answer=RAGAnswer(query=query, status='answered', answer='已回答。',
                                                sources=[], retrieved_chunks=[]))

    snapshot = RuntimeSnapshot(SimpleNamespace(tools=None, run=run), None, 'version-1')
    services = SimpleNamespace(settings=settings, snapshot=lambda: snapshot)
    options = ModelPreferences(model='deepseek-flash', thinking=thinking).resolve(settings)
    result = ask_question(services, 'PoinTr 如何表示点云？', model_options=options,
                          preferences=AgentPreferences(deadline_seconds=override))
    assert result.error is None and result.answer is not None
    assert captured == [expected_deadline]
    assert result.limits['deadline_seconds'] == expected_deadline


@pytest.mark.parametrize('missing,unverified,clarify,legacy', [
    (None, (), False, False), ((), (), False, False), ((2,), (), True, False),
    ((), (2,), False, False), (None, (), False, True),
])
def test_conversation_cache_preserves_answer_state(missing, unverified, clarify, legacy):
    """缓存和公开响应均区分缺证与核验未完成；旧检查点继续兼容。"""
    pytest.importorskip('langgraph.checkpoint.sqlite')
    pytest.importorskip('fastapi')
    from pathlib import Path
    from evidenceflow.api.app import CitedAnswer
    from evidenceflow.config import Settings
    from evidenceflow.domain.answer import RAGAnswer, SourceReference
    from evidenceflow.webui.memory import ConversationMemory
    from evidenceflow.webui.preferences import AgentPreferences
    from evidenceflow.webui.service import RuntimeSnapshot, WebUIResult, ask_question

    chunk = DocumentChunk(chunk_id='memory', document_id='alpha', file_name='alpha.pdf',
                          content='Alpha uses reconstruction.', token_count=8, chunk_index=0, content_hash='test')
    identity = EvidenceIndexIdentity(collection_name='memory', chunk_count=1, governance='settings_fallback')
    navigator = EvidenceNavigator([chunk], identity)
    # 只提供原文回读接口；缓存未命中而尝试重新问答时，用例直接失败。
    snapshot = RuntimeSnapshot(SimpleNamespace(tools=SimpleNamespace(open=navigator.neighborhood)), None, 'version-1')
    settings = Settings(_env_file=None)
    services = SimpleNamespace(settings=settings, snapshot=lambda: snapshot)
    question = 'What does Alpha do? What does Beta do?'
    first = WebUIResult(question=question, snapshot=snapshot.token, limits=AgentPreferences().effective(settings),
                        answer=RAGAnswer(query=question, status='answered', answer='Reconstruction [S1].',
                            missing_parts=missing, unverified_parts=unverified, clarification_required=clarify,
                            retrieved_chunks=[],
                            sources=[SourceReference(source_label='[S1]', document_id='alpha',
                                                     file_name='alpha.pdf', chunk_id='memory')]))
    memory = ConversationMemory(Path(':memory:'))
    try:
        memory.run('thread', 'first', lambda recent: first)
        def repeat(recent):
            """移除新字段模拟升级前已存在的会话，不重写正式检查点。"""
            if legacy:
                recent[-1].pop('missing_parts', None)
                recent[-1].pop('unverified_parts', None)
                recent[-1].pop('clarification_required', None)
            return ask_question(services, question, recent=recent)
        repeated = memory.run('thread', 'repeat', repeat)
        assert repeated.error is None and repeated.answer is not None
        assert any(event.name == 'agent.memory.reused' for event in repeated.events)
        assert repeated.answer.missing_parts == missing
        assert repeated.answer.unverified_parts == unverified
        payload = CitedAnswer.model_validate(repeated.answer).model_dump(mode="json")
        assert payload.get("unverified_parts") == (list(unverified) if unverified else None)
        assert repeated.answer.clarification_required is clarify
        assert repeated.answer.answer == first.answer.answer and repeated.answer.sources == first.answer.sources
    finally:
        memory.close()


@pytest.mark.parametrize('branch,weight', [(False,0.5), (True,0.5), (False,1.0)])
def test_rank_fusion_retains_model_first_at_output_boundary(branch, weight):
    """只补回被融合排除的模型首位，保留前七席、原分数和同一次评分的追踪排序。"""
    from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever
    from evidenceflow.retrieval.reranker import DenseRerankerRetriever, LearnedReranker
    from evidenceflow.tracing import RunTraceRecorder, trace_scope
    chunks = [DocumentChunk(chunk_id=str(i), document_id='doc', content=str(i), chunk_index=i,
                            file_name='source.pdf', token_count=1, content_hash='test') for i in range(50)]
    pool = [RetrievedChunk(chunk=c, rank=i+1, similarity_score=1-i/100) for i,c in enumerate(chunks)]
    batches = []
    def score(pairs):
        batches.append(pairs)
        return [100.0 if text=='48' else 50-float(text) for _,text in pairs]
    dense = SimpleNamespace(retrieve=lambda query,top_k: pool[:top_k])
    base = DenseRerankerRetriever(dense, LearnedReranker(SimpleNamespace(score_pairs=score)),
                                 candidate_pool_k=50, reranker_input_k=50, final_top_k=8, dense_rrf_weight=weight)
    # 较小总预算触发题项检索器自己的单问评分路径，不能只验证转发到 base 的路径。
    retriever = (ClauseBranchRetriever(base,None,dense_depth=50,bm25_k=0,pair_budget=49,final_top_k=8)
                 if branch else base)
    recorder = RunTraceRecorder(full_ranking=True)
    recorder.start_run('query')
    with trace_scope(recorder):
        hits = retriever.retrieve('query')
    expected = ['0','1','2','3','4','5','6', '7' if weight==1 else '48']
    assert [h.chunk.chunk_id for h in hits] == expected
    assert [h.rank for h in hits] == list(range(1,9))
    if weight<1:
        assert hits[-1].candidate_rank == 49 and hits[-1].reranker_score == 100.0
    else:
        assert hits[-1].candidate_rank == 8 and hits[-1].reranker_score == 43.0
    assert sum(map(len,batches)) == (49 if branch else 50)
    completed = next(e for e in reversed(recorder.events)
                     if e.name in ('retrieval.branch.completed','rerank.completed'))
    assert [r['chunk_id'] for r in completed.payload['ranking'][:8]] == expected


def test_answer_layout_does_not_become_a_retrieval_part():
    """末尾的分项与引用要求不占检索分支，附加的新事实请求仍可检索。"""
    from evidenceflow.domain.question import plan_question

    first = 'PoinTr 原论文中，point proxies 表示什么，Transformer 解码器预测什么？'
    second = 'SeedFormer 原论文 Table 1 中，PoinTr 和 SeedFormer 在 PCN 上的 Average 分别是多少，表格用的是什么指标和缩放口径？'
    layout = '分两项回答，每项引用实际提供该证据的论文。'
    request = first + second + layout
    plan = plan_question(request)
    assert plan.parts == (first, second)
    assert plan.search_query == first + second

    # 目录同时包含同名 PCN 论文时，“在 PCN 上”仍描述评测条件。
    retriever = _catalog_scope_retriever(catalog_names={'pointr': {'target'}, 'seedformer': {'other'}, 'pcn': {'benchmark'}})
    assert retriever.plan_query(request).part_documents == ('target', 'other')

    additional = '分两项回答，分别说明训练数据和评价指标。'
    assert plan_question(first + second + additional).parts == (first, second, additional)


@pytest.mark.parametrize('prefix', ['', 'Alpha 用了什么损失？'])
def test_same_subject_continuation_keeps_its_source(prefix):
    """同主语补充问题保留来源描述，不能把一个目标拆成两个不完整题项。"""
    from evidenceflow.domain.question import plan_question, split_clauses
    part = '那篇把父点逐层分裂为子点的方法，又额外用了什么损失？'
    expected = (prefix, part) if prefix else (part,)
    assert plan_question(prefix + part).parts == expected
    assert (split_clauses(prefix + part) or [prefix + part]) == list(expected)


@pytest.mark.parametrize('common,documents', [(None, ('target', 'other')), ('target', ())])
def test_training_rewrite_is_independent_of_scope_completeness(common, documents):
    """来源确定方式不改变训练待查属性；完整绑定与部分绑定共用改写语义。"""
    from evidenceflow.domain.question import QuestionPlan
    retriever = _catalog_scope_retriever()
    pairs = []
    def score(batch):
        pairs.extend(batch)
        return [0.0] * len(batch)
    retriever.reranker.scorer = SimpleNamespace(score_pairs=score)
    plan = QuestionPlan(('Alpha adds an extra training task for its decoder', 'What does the other method use?'),
                        'Explain the additions', coordinated=True, document_id=common, part_documents=documents)
    result = retriever.retrieve_plan(plan, top_k=3)
    assert ('What is the additional task used when training the decoder?', 'target\n原文') in pairs
    assert result.clause_hits[0] == ('2',)
    if common:
        assert {hit.chunk.document_id for hit in result.hits} == {'target'}


@pytest.mark.parametrize('documents,balanced', [
    (('target', None), False),
    (('target', None), True),
    (('target', None, None), True),
    (('target', 'target', None), False),
])
def test_partial_part_scopes_survive_question_count_and_budget_policy(documents, balanced):
    """来源绑定始终约束实际证据，两题配额优化只改变数量，不决定是否遵守范围。"""
    from evidenceflow.domain.question import QuestionPlan
    retriever = _catalog_scope_retriever(balance_two_part_queries=balanced)
    parts = ('Alpha 的样本量是多少？', 'How does the decoder work?', 'What loss is used?')[:len(documents)]
    plan = QuestionPlan(parts, 'Answer the questions', part_documents=documents)
    result = retriever.retrieve_plan(plan, top_k=2)
    for index, document in enumerate(documents):
        if document is not None:
            assert result.clause_hits[index] == ('2',)
    assert {hit.chunk.document_id for hit in result.hits} == {'target', 'other'}


def test_rewritten_training_question_keeps_source_in_scoring_text():
    """训练问题改写省略论文名后，评分正文仍携带来源，返回的证据正文保持原样。"""
    retriever = _catalog_scope_retriever(exact_paper_names={'alpha': 'target'})
    pairs = []
    def score(batch):
        pairs.extend(batch)
        return [0.0] * len(batch)
    retriever.reranker.scorer = SimpleNamespace(score_pairs=score)
    result = retriever.retrieve(TRAINING_QUERY)
    assert ('What is the additional task used when training the decoder?', 'target\n原文') in pairs
    assert all(hit.chunk.content == '原文' for hit in result)


def test_partial_part_scopes_override_filename_aliases():
    """执行已绑定的训练题项时，不得用不同文件别名覆盖调用方来源。"""
    from evidenceflow.domain.question import QuestionPlan
    retriever = _catalog_scope_retriever(exact_paper_names={'alpha': 'other'})
    plan = QuestionPlan(('Alpha adds an extra training task for its decoder', 'What does the other method use?'),
                        'Explain the two additions', coordinated=True, part_documents=('target', None))
    result = retriever.retrieve_plan(plan)
    assert result.clause_hits[0] == ('2',)


def _catalog_scope_retriever(**kwargs):
    """用两个全库前排块和一个篇内块验证硬范围对可见证据的实际影响。"""
    from evidenceflow.retrieval.exact_dense import ExactDenseIndex
    from evidenceflow.retrieval.retriever import DenseRetriever
    from evidenceflow.retrieval.reranker import DenseRerankerRetriever, LearnedReranker
    from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever

    chunks = [DocumentChunk(chunk_id=str(i), document_id=doc, file_name=doc+'.pdf',
                            content='原文', token_count=2, chunk_index=i, content_hash='test')
              for i, doc in enumerate(('other', 'other', 'target'))]
    dense = DenseRetriever(SimpleNamespace(embed_query=lambda query: [1.0, 0.0]),
                           ExactDenseIndex(chunks, [[1, 0], [.8, .6], [.6, .8]]))
    scorer = SimpleNamespace(score_pairs=lambda pairs: [0.0] * len(pairs))
    base = DenseRerankerRetriever(dense, LearnedReranker(scorer), candidate_pool_k=2,
                                 reranker_input_k=2, final_top_k=1)
    return ClauseBranchRetriever(base, None, dense_depth=2, clause_pool_k=1, bm25_k=0,
                                 pair_budget=4, final_top_k=1, **kwargs)


@pytest.mark.parametrize("subject,expected", [
    ("the Alpha baseline classifier", "other"),
    ("the Alpha dataset", None),
    ("the Alpha score of an unnamed model", None),
])
def test_article_before_named_method_preserves_the_evidence_scope(subject, expected):
    """只将明确的方法主语绑定至所属论文；数据集或评测分数不指定来源。"""
    ret = _catalog_scope_retriever(catalog_names={"alpha": {"other"}})
    assert ret.plan_query(f"Which answers does {subject} distinguish?").document_id == expected


@pytest.mark.parametrize("scoped, third_query", [(True, "first"), (False, "both")])
def test_limited_clause_reranking_scores_both_questions_before_returning_to_first(scoped, third_query):
    """两项均取到自己的支持段；整题在来源开放时同轮评分，在逐项选篇时才让位。"""
    from evidenceflow.domain.question import QuestionPlan
    from evidenceflow.retrieval.clause_branch import ClauseBranchRetriever
    from evidenceflow.retrieval.reranker import DenseRerankerRetriever, LearnedReranker, rerank_deadline

    clock = SimpleNamespace(now=0.0)
    calls = []

    def score(pairs):
        calls.append(pairs[0][0])
        clock.now += 4
        return [1.0 if text.endswith("answer") else 0.0 for _, text in pairs]

    def retrieve(query, top_k, document_id=None):
        hits = []
        for i, text in enumerate(("intro", "answer", "other"), 1):
            chunk = DocumentChunk(chunk_id=f"{query}-{text}", document_id=query, file_name=query+".pdf",
                                  content=text, token_count=1, chunk_index=i, content_hash="test")
            hits.append(RetrievedChunk(chunk=chunk, rank=i, similarity_score=1/i))
        return hits[:top_k]

    base = DenseRerankerRetriever(SimpleNamespace(retrieve=retrieve),
                                  LearnedReranker(SimpleNamespace(score_pairs=score), batch_size=2),
                                  candidate_pool_k=3, reranker_input_k=3, final_top_k=2)
    ret = ClauseBranchRetriever(base, None, dense_depth=3, clause_pool_k=3, bm25_k=0, pair_budget=9, final_top_k=2)
    plan = QuestionPlan(parts=("first", "second"), search_query="both",
                        part_documents=("first", "second") if scoped else ())
    with rerank_deadline(13, clock=lambda: clock.now):
        result = ret.retrieve_plan(plan, include_scored_clauses=True)
    assert calls == ["first", "second", third_query]
    assert [hit.chunk.chunk_id for hit in result.hits] == ["first-answer", "second-answer"]
    if scoped:
        assert [hit.chunk.chunk_id for hit in result.scored_clause_hits[1]] == ["second-answer", "second-intro"]
    else:
        assert not result.scored_clause_hits

    # 充足时限下各路分数全部返回，批次调度不能改变完整融合及题项与来源的绑定。
    with rerank_deadline(80, clock=lambda: clock.now):
        ample = ret.retrieve_plan(plan)
    assert ample == ret.retrieve_plan(plan)


@pytest.mark.parametrize('query', [
    'Which method was implemented alongside PCN, TopNet, PFNet, and GRNet on the authors’ benchmark?',
    '作者还实现了哪个与 PCN、TopNet、PFNet 和 GRNet 一起评测的方法？',
    'Which method outperforms PFNet on this benchmark?',
])
def test_catalog_mentions_do_not_filter_out_the_answer_source(query):
    """基线列表或比较对象中的唯一已知别名，不等于用户选定的论文。"""
    retriever = _catalog_scope_retriever(catalog_names={'pfnet': {'target'}})
    plan = retriever.plan_query(query)
    assert plan.document_id is None
    result = retriever.retrieve_plan(plan)
    assert result.hits[0].chunk.document_id == 'other'


@pytest.mark.parametrize('query', [
    'In the PFNet paper, how many samples were used?',
    'According to PFNet, how many samples were used?',
    'PFNet 论文表1中 Ours 的 Recall 是多少？',
    'PFNet 的编码器叫什么？',
    'What loss does PFNet use?',
    'PFNet uses which loss?',
    'When PFNet joins the two parts, what does it concatenate?',
    '表3在另一个数据集上对PFNet各部件进行了哪种研究？',
])
def test_catalog_source_intent_keeps_scoped_retrieval(query):
    """明确来源、所属关系或主语仍绑定目录身份，即使别名不在旧文件名规则中。"""
    retriever = _catalog_scope_retriever(catalog_names={'pfnet': {'target'}})
    assert retriever.plan_query(query).document_id == 'target'
    assert retriever.retrieve(query)[0].chunk.document_id == 'target'


def test_explicit_scope_wins_over_incidental_catalog_mentions():
    """用户已选来源时，问题中提及外篇方法不能改变用户范围。"""
    retriever = _catalog_scope_retriever(catalog_names={'pfnet': {'target'}})
    plan = retriever.plan_query('Which method outperforms PFNet?', document_id='other')
    assert plan.document_id == 'other'
    assert retriever.retrieve_plan(plan).hits[0].chunk.document_id == 'other'


@pytest.mark.parametrize('query,expected', [
    ('参考文献 [27] 所列的 PFNet 论文在 CVPR 论文集中的起始页码是多少？', None),
    ('What is the starting page of PFNet listed in the references?', None),
    ('在 Alpha 中，参考文献 [27] 所列的 PFNet 论文起始页码是多少？', 'other'),
    ('In Alpha, what is the starting page of PFNet listed in the references?', 'other'),
    ('What is the starting page of PFNet in the references of Alpha?', 'other'),
    ('In Alpha, what loss does PFNet use?', None),
    ('Alpha 是否也像 PFNet 一样训练判别器？', None),
    ('Does Alpha, like PFNet, use adversarial training?', None),
    ('Does Alpha train a discriminator the way PFNet does?', None),
])
def test_source_roles_distinguish_reference_object_and_host(query, expected):
    """被引论文是查询对象；只有明确的宿主来源才能约束取证，两个真来源仍保持开放。"""
    retriever = _catalog_scope_retriever(catalog_names={'alpha': {'other'}, 'pfnet': {'target'}})
    plan = retriever.plan_query(query)
    assert plan.document_id == expected
    if expected is not None:
        assert {hit.chunk.document_id for hit in retriever.retrieve_plan(plan).hits} == {expected}


@pytest.mark.parametrize('query,parts', [
    ('除了合成数据，Alpha 和 Beta 各自还在哪些真实数据上测试？',
     ('除了合成数据，Alpha 还在哪些真实数据上测试？', '除了合成数据，Beta 还在哪些真实数据上测试？')),
    ('Which models do Alpha and Beta each use?',
     ('Which models do Alpha use?', 'Which models do Beta use?')),
])
def test_distributed_paper_questions_become_bound_answer_parts(query, parts):
    """各自查同一属性要成为两个待答目标，题项范围同时提供给检索和生成。"""
    retriever = _catalog_scope_retriever(catalog_names={'alpha': {'other'}, 'beta': {'target'}})
    plan = retriever.plan_query(query)
    assert plan.parts == parts
    assert plan.part_documents == ('other', 'target')
    assert plan.document_id is None and plan.search_query == query
    result = retriever.retrieve_plan(plan, top_k=2)
    assert result.document_scopes == ('other', 'target')
    assert {hit.chunk.document_id for hit in result.hits} == {'other', 'target'}


@pytest.mark.parametrize('query', [
    "Does Alpha, like Beta, compute attention within each point's neighborhood?",
    'Alpha and Beta datasets each contain how many samples?',
])
def test_distributed_paper_planning_requires_shared_paper_subjects(query):
    """each 的点或数据集对象不授权拆成两个论文来源。"""
    retriever = _catalog_scope_retriever(catalog_names={'alpha': {'other'}, 'beta': {'target'}})
    plan = retriever.plan_query(query)
    assert len(plan.parts) == 1 and plan.part_documents == ()


@pytest.mark.parametrize('prefix,connector,ending', [
    ('比较 ', ' 与 ', '，分别是多少？'),
    ('', '和', '，各自为多少？'),
])
def test_respective_table_values_keep_independent_requests(prefix, connector, ending):
    """分别查两表的值应拆为两个查值目标，避免把 Ours 当作跨论文的同一方法。"""
    from evidenceflow.domain.question import plan_question
    left = 'Alpha 论文表1中 Ours 的 Recall'
    right = 'Beta 论文表3中 Ours 的 Precision'
    query = prefix + left + connector + right + ending
    plan = plan_question(query)
    assert plan.parts == (left + '是多少？', right + '是多少？')
    assert plan.search_query == query


@pytest.mark.parametrize('query', [
    '比较 Alpha 表1与 Beta 表3的结果，哪个更好？',
    'Alpha 表1与 Beta 表3的平均值是多少？',
    '表1中 Alpha 与 Beta 的 Recall 分别是多少？',
    '比较 Alpha 论文与 Beta 论文，分别是什么方法？',
])
def test_respective_table_values_do_not_invent_shared_attributes(query):
    """相对优劣、聚合和省略目标属性的问法不改写为两个独立单元格查询。"""
    from evidenceflow.domain.question import plan_question
    assert len(plan_question(query).parts) == 1


@pytest.mark.parametrize("left", ["ResNet", "Networks and Optimization"])
def test_english_numbered_table_values_keep_each_catalog_scope(left):
    """英文双表问句保留完整论文名与表号，目录标题内的 and 不参与拆分。"""
    retriever = _catalog_scope_retriever(catalog_names={left.lower(): {"target"}, "bahdanau nmt": {"other"}})
    first = f"the ImageNet validation top-5 error of ResNet-101 in {left} Table 3"
    second = "the all-sentences BLEU of RNNsearch-30 in Bahdanau NMT Table 1"
    query = f"What are {first} and {second}?"
    plan = retriever.plan_query(query)
    assert plan.parts == (f"What is {first}?", f"What is {second}?")
    assert plan.part_documents == ("target", "other")
    assert plan.document_id is None and plan.search_query == query


@pytest.mark.parametrize("query", [
    "What are the top-1 and top-5 errors of ResNet-101 in ResNet Table 3?",
    "What are the top-5 error in ResNet Table 3 and the BLEU in Bahdanau NMT?",
    "What are the averages of errors in ResNet Table 3 and scores in Bahdanau NMT Table 1?",
    "What are the top-5 error in ResNet Table 3 and the same error in ResNet Table 3?",
])
def test_english_numbered_table_values_require_two_independent_requests(query):
    """单表多列、缺少另一表号、聚合和同表复述保留原题。"""
    retriever = _catalog_scope_retriever(catalog_names={"resnet": {"target"}, "bahdanau nmt": {"other"}})
    assert retriever.plan_query(query).parts == (query,)


@pytest.mark.parametrize('boundary', ['complete', 'missing_source', 'missing_metric', 'not_allowed', 'explicit_scope'])
def test_table_parts_bind_each_value_to_its_own_source(boundary):
    """同名 Ours 只能从题项指定来源取值，缺失来源/指标/白名单资格时不能借其他表。"""
    from dataclasses import replace
    from evidenceflow.domain.question import QuestionPlan

    chunks = [DocumentChunk(chunk_id=doc, document_id=doc, file_name=doc+'.pdf',
              content=f'Table {number}:\nMethod\tRecall\nOurs\t{value}', chunk_index=0,
              content_hash='test', token_count=25, page_start=page, page_end=page,
              metadata={'table_id': 'table-'+doc})
              for doc, number, value, page in [('alpha', 1, '11.2', 2), ('noise', 1, '99.0', 4), ('beta', 3, '23.4', 8)]]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 2000).build([
        RetrievedChunk(chunk=c, rank=i, similarity_score=1) for i,c in enumerate(chunks, 1)])
    parts = ('Alpha 论文表1中 Ours 的 Recall 是多少？', 'Beta 论文表3中 Ours 的 Recall 是多少？')
    plan = QuestionPlan(parts, '分别查两篇的 Recall', part_documents=('alpha', 'beta'))
    allowed = None
    if boundary == 'missing_source':
        plan = replace(plan, part_documents=('alpha', 'missing'))
    elif boundary == 'explicit_scope':
        plan = replace(plan, document_id='alpha')
    elif boundary == 'missing_metric':
        plan = replace(plan, parts=tuple(p.replace('Recall', 'BLEU') for p in parts))
    elif boundary == 'not_allowed':
        allowed = {0: ('alpha',), 1: ()}
    generator = Generator(Replies())
    answer = generator.generate(plan.search_query, context, plan=plan, part_chunks=allowed)
    assert not generator.last_diagnostics['llm_called']
    assert '99.0' not in answer.answer_text
    if boundary == 'missing_metric':
        assert answer.status == 'insufficient_context'
        assert '11.2' not in answer.answer_text and '23.4' not in answer.answer_text
    else:
        assert answer.status == 'answered' and '11.2 [S1]' in answer.answer_text
        if boundary == 'complete':
            assert '23.4 [S3]' in answer.answer_text and not answer.missing_parts
        else:
            assert '23.4' not in answer.answer_text and answer.missing_parts == (2,)


@pytest.mark.parametrize("table_scope", ["unique", "ambiguous", "wrong_source"])
def test_table_parts_with_a_flattened_table_row_keep_scoped_generation(table_scope):
    """跨篇混合表示只提前交付来源正确的唯一查表结果，平铺行继续原文生成。"""
    from evidenceflow.domain.question import QuestionPlan

    native = "Table 3:\nModel\tTop-5 err.\nA\t6.05\n\nTable 3. Error rates (%, 10-crop testing)."
    if table_scope == "ambiguous":
        native = native.replace("A\t6.05", "A (first)\t6.05\nA (second)\t9.15")
    rows = (native, "RNNencdec-30\n13.93\n24.19\nRNNsearch-30\n21.50\n31.44")
    documents = ("noise" if table_scope == "wrong_source" else "alpha", "beta")
    chunks = [DocumentChunk(chunk_id=str(i), document_id=doc, file_name=f"{doc}.pdf", content=text,
                            chunk_index=0, content_hash="test", token_count=20, page_start=page, page_end=page,
                            metadata={"table_id": "alpha3"} if i == 1 else {})
              for i, (doc, text, page) in enumerate(zip(documents, rows, (6, 7), strict=True), 1)]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 1000).build(
        [RetrievedChunk(chunk=chunk, rank=i, similarity_score=1) for i, chunk in enumerate(chunks, 1)])
    parts = ("What is the top-5 error of A in Alpha Table 3?", "What is the BLEU of RNNsearch-30 in Beta Table 1?")
    plan = QuestionPlan(parts, " ".join(parts), part_documents=("alpha", "beta"))
    flat = {"parts": [{"answer": {"text": "21.50", "evidence": [
        {"source_label": "[S2]", "quote": "RNNsearch-30\n21.50"}]}, "purpose": None}]}
    native_draft = {"parts": [{"answer": None, "purpose": None}]}
    if table_scope == "unique":
        native_draft["parts"][0]["answer"] = {"text": "6.05", "evidence": [
            {"source_label": "[S1]", "quote": "A\t6.05"}]}

    class MixedReplies:
        def generate_json(self, messages, **kwargs):
            """复现模型从原生表中只输出裸值；扁平题项仍给出原文及引用。"""
            return json.dumps(native_draft if "File: alpha.pdf" in messages[-1].content else flat)

    generator = Generator(MixedReplies())
    answer = generator.generate(plan.search_query, context, plan=plan, part_chunks={0: ("1",), 1: ("2",)})

    assert answer.answer_text.endswith("2. 21.50 [S2]")
    if table_scope == "unique":
        assert answer.answer_text.startswith("1. 6.05% [S1]") and not answer.missing_parts
    else:
        assert "6.05" not in answer.answer_text and "[S1]" not in answer.answer_text and answer.missing_parts == (1,)
    assert len(generator.last_diagnostics["usages"]) == (2 if table_scope == "ambiguous" else 1)


@pytest.mark.parametrize('caller_limits', [False, True])
def test_multipart_generation_cannot_borrow_evidence_from_another_scope(caller_limits):
    """一个题项来源明确时，即使另一项未定向，也须拒绝该项借用外篇原文并修复引用。"""
    from evidenceflow.domain.question import QuestionPlan
    texts = ['Alpha has 12 samples.', 'The threshold is 49.', 'The threshold is 7.']
    chunks = [DocumentChunk(chunk_id=doc, document_id=doc, file_name=doc+'.pdf', content=text,
                            content_hash='test', chunk_index=0, token_count=8)
              for doc, text in zip(['alpha', 'noise', 'beta'], texts)]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 2000).build([
        RetrievedChunk(chunk=c, rank=i, similarity_score=1) for i,c in enumerate(chunks, 1)])
    plan = QuestionPlan(('How many samples are in Alpha?', 'What is the threshold in Beta?'),
                        'Answer both questions', part_documents=(None, 'beta'))
    def reply(label, text):
        return {'parts': [
            {'answer': {'text': '12 samples', 'evidence': [{'source_label': 'S1', 'quote': texts[0]}]}, 'purpose': None},
            {'answer': {'text': text, 'evidence': [{'source_label': label, 'quote': texts[int(label[1:])-1]}]}, 'purpose': None},
        ]}
    generator = Generator(Replies(reply('S2', '49'), reply('S3', '7')))
    allowed = {0: ('alpha',), 1: ('noise', 'beta')} if caller_limits else None
    answer = generator.generate(plan.search_query, context, plan=plan, part_chunks=allowed)
    assert '49' not in answer.answer_text and '7 [S3]' in answer.answer_text
    assert generator.last_diagnostics['repair_succeeded']


def test_long_explanation_does_not_change_tool_arguments():
    """模型附带说明时，搜索与回读按实际参数执行，工具参数错误仍须拒绝。"""
    action = {"action": "search", "reason": "Need the score. " * 30, "query": "Beta recall"}
    parsed = parse_adaptive_decision(json.dumps(action))
    assert parsed.model_dump() == {"action": "search", "chunk_id": None, "query": "Beta recall"}
    assert parse_adaptive_decision(json.dumps({"action": "open", "chunk_id": "0", "reason": "Read the results"})).clean_chunk_id == "0"
    with pytest.raises(AdaptiveActionError):
        parse_adaptive_decision(json.dumps(dict(action, chunk_id="0")))


def run(question, passages, replies, *, hits=1, opens=1, searches=2, llm_calls=5, decisions=None):
    """只返回前 hits 块，其余原文必须经邻读获得。"""
    chunks = [DocumentChunk(chunk_id=str(i), document_id="paper", content=body, chunk_index=i,
                            file_name="paper.pdf", content_hash="test", token_count=len(body),
                            page_start=1, page_end=1, metadata=heading if isinstance(heading, dict) else {"heading_path": heading})
              for i, (heading, body) in enumerate(passages)]
    class Retriever:
        def retrieve(self, query, **kwargs):
            return [RetrievedChunk(chunk=c, rank=i, similarity_score=1)
                    for i, c in enumerate(chunks[:hits], 1)]
    identity = EvidenceIndexIdentity(collection_name="tables", chunk_count=len(chunks), governance="settings_fallback")
    tools = EvidenceTools(Retriever(), EvidenceNavigator(chunks, identity))
    builder = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 1000)
    agent = AdaptiveAgentService(tools, builder, Generator(Replies(*replies)),
                                 decision_llm=Replies(*([{"action": "answer"}] if decisions is None else decisions)),
                                 clock=lambda: 0, opens_max=opens, searches_max=searches, llm_calls_max=llm_calls)
    return agent.run(question, document_id="paper")


def test_repeated_search_stops_without_executing_again():
    """修复仍提议同一个搜索时，保留已取回证据；无效动作仍报告错误。"""
    search = {"action": "search", "query": "other scores", "reason": "Check the scores"}
    args = ("What is the BLEU score?", [("Results", "Only accuracy was reported.")], [REFUSAL])
    result = run(*args, decisions=[search] * 3)
    assert result.searches == 2 and result.answer.status == "insufficient_context"
    assert result.generation_context_chunk_ids == ("0",)
    with pytest.raises(AdaptiveActionError):
        run(*args, decisions=[search, search, {"action": "invalid"}])


def test_distinct_searches_with_same_results_can_continue_to_open():
    """不同检索返回同一证据仍可回读；实际重复查询继续走既有去重。"""
    question = "What score did the experiment obtain?"
    passages = [("Results", "The score is described on the following line."), ("Results", "The score was 10.")]
    actions = [{"action": "search", "query": query, "reason": "Find the experiment"}
               for query in ("reported score", "experiment results")]
    actions.extend(({"action": "open", "chunk_id": "0"}, {"action": "answer"}))
    result = run(question, passages, [{"status": "answered", "answer": "The score was 10 [S2]."}],
                 searches=3, llm_calls=6, decisions=actions)
    assert result.actions == ("search", "search", "search", "open", "answer")
    assert result.answer.sources[0].chunk_id == "1"


@pytest.mark.parametrize("llm_limit,expected_opens", [(None, 2), (5, 0)])
def test_tool_budget_controls_navigation_unless_model_budget_is_explicit(llm_limit, expected_opens):
    """合法工具动作可超过旧的三次决策，显式模型上限仍给答案留出额度。"""
    passages = [("Results", "An experiment reported the score."), ("Results", "The value follows."),
                ("Results", "The score was 10.")]
    actions = [{"action": "search", "query": query} for query in ("score", "experiment", "reported value")]
    actions.extend(({"action": "open", "chunk_id": "0"}, {"action": "open", "chunk_id": "1"}))
    reply = {"status": "answered", "answer": "The score was 10 [S2]."} if expected_opens else REFUSAL
    result = run("What score did the experiment obtain?", passages, [reply], hits=2,
                 opens=2, searches=4, llm_calls=llm_limit, decisions=actions)
    assert (result.searches, result.opens) == (4, expected_opens)
    assert result.llm_calls == (6 if expected_opens else 4)
    assert result.termination_reason == "budget_exhausted"
    if expected_opens:
        assert result.answer.sources[0].chunk_id == "2"
    else:
        assert result.answer.status == "insufficient_context"


def test_metric_names_do_not_look_like_subtraction():
    """带连字符的指标可作为表头，连续减法仍识别为公式。"""
    from evidenceflow.ingestion.structure import _classify_block_text

    assert _classify_block_text("Model\nABC-x\nDEF-2\nGHI-R") == "paragraph"
    assert _classify_block_text("a-b-c-d") == "equation"
    assert _classify_block_text("Model\n-\n-\n-\n33", infer_equations=False) == "paragraph"
    assert _classify_block_text("a-b-c-d\n(12)", infer_equations=False) == "equation"


def grid(text, identity="table2"):
    """构造已经入库的制表符行；未标记的正文不能用作查分依据。"""
    return {"table_id": identity}, text


@pytest.mark.parametrize("has_ground_truth", [False, True])
def test_quantity_review_cannot_approve_a_number_bound_to_the_wrong_object(has_ground_truth):
    """重放历史草稿临场错引和错误复核；同一句明确报告两个对象时保留有据的数值。"""
    question = ("How many ground-truth points per cloud does ShapeNet contain? "
                "How many ground-truth points per cloud does Completion3D contain, excluding training sample counts?")
    shapenet = "The ground truth point clouds containing 16,384 points are uniformly sampled on mesh surfaces."
    generated = "Then, random subsampling is applied to the generated point clouds to obtain 2,048 points for benchmark evaluation."
    completion = ("Completion3D has 2,048 points in the ground truth point clouds and 2,048 model-generated points."
                  if has_ground_truth else generated)
    result = run(question, [("Datasets", f"ShapeNet. {shapenet}"), ("Evaluation", completion)], [
        {"parts": [
            {"answer": {"text": "16,384", "evidence": [{"source_label": "[S1]", "quote": shapenet}]}, "purpose": None},
            {"answer": {"text": "2,048", "evidence": [{"source_label": "[S2]", "quote": completion}]}, "purpose": None},
        ]},
        {"verdicts": [{"answers_outcome": True, "supported": True, "evidence_indices": [1]}]},
    ], hits=2)
    assert result.answer.answer.startswith("1. 16,384 [S1]")
    if has_ground_truth:
        assert result.answer.answer.endswith("2. 2,048 [S2]") and not result.answer.missing_parts
    else:
        assert "2,048" not in result.answer.answer and result.answer.missing_parts == (2,)
        assert [source.source_label for source in result.answer.sources] == ["[S1]"]
        assert result.llm_calls == 3
    assert not result.answer.unverified_parts


def test_quantity_evidence_review_uses_existing_context_and_budget():
    """正式 Agent 用一次复核绑定原表，保留真正缺证的项；不为漏摘表行再发检索。"""
    table = "Table 2:\nBatch size\tScore\n16\t0.7\n32\t0.8\n64\t0.9\n\nTable 2. We trained with 16 and 32."
    question = "Which batch sizes were compared? How many validation batches were retained?"
    draft = {"parts": [
        {"answer": {"text": "16, 32, 64", "evidence": [
            {"source_label": "[S1]", "quote": "We trained with 16 and 32."}]}, "purpose": None},
        {"answer": None, "purpose": None},
    ]}
    verdict = {"verdicts": [{"answers_outcome": True, "supported": True}]}
    result = run(question, [grid(table)], [draft, verdict])
    assert result.answer.answer.startswith("1. 16, 32, 64 [S1]")
    assert result.answer.missing_parts == (2,) and result.answer.sources[0].file_name == "paper.pdf"
    assert result.searches == 1 and result.llm_calls == 3  # 导航、草稿和一次证据复核。


@pytest.mark.parametrize(("quote", "expected"), [
    ("This model has 3.8 billion FLOPs.", "3.8 billion FLOPs"),
    ("3.8", "3.8"),
    ("This model has 3.8 billion MACs.", "3.8"),
    ("This model has 3.8 billion FLOPs/s.", "3.8"),
])
def test_reviewed_quantity_retains_explicit_scale_and_unit_from_its_quote(quote, expected):
    """已核验裸值只有在选中摘录直接使用题面的数量级与单位时才保留完整短语。"""
    passages = [
        ("Attention", "The Transformer uses 8 parallel attention heads."),
        ("Architecture", "ResNet-50 summary. " + (quote if quote != "3.8" else "This model has 3.8 billion FLOPs.")),
    ]
    query = "How many parallel attention heads does the Transformer use? How many billion FLOPs does ResNet-50 use?"
    draft = {"parts": [
        {"answer": {"text": "8", "evidence": [
            {"source_label": "[S1]", "quote": passages[0][1]}]}, "purpose": None},
        {"answer": {"text": "3.8", "evidence": [{"source_label": "[S2]", "quote": quote}]}, "purpose": None},
    ]}
    verdict = {"verdicts": [{"answers_outcome": True, "supported": True, "evidence_indices": [1]}]}
    result = run(query, passages, [draft, verdict], hits=2)
    assert result.answer.answer == f"1. 8 [S1]\n2. {expected} [S2]"
    assert result.llm_calls == 3


@pytest.mark.parametrize("query", [
    "What is the Recall@100 score of Beta (fast) in Table 2?",
    "What is Beta (fast)'s Recall@100 in Table 2?",
    "表2中 Beta (fast) 的 Recall@100 是多少？",
])
def test_table_lookup_uses_schema_instead_of_one_english_template(query):
    """同一行列在不同语言和语序中指向同一单元格，不让模型重新猜列。"""
    table = "Table 2:\nModel\tRecall@100\tRecall@1000\nBeta (fast)\t71.2\t91.4\nBeta (full)\t82.3\t96.1"
    answer = run(query, [grid(table)], [{"status": "answered", "answer": "91.4 [S1]"}]).answer
    assert answer.answer == "71.2 [S1]"


@pytest.mark.parametrize(("metric", "caption", "expected"), [
    ("top-5 error", "Table 3. Error rates (%, 10-crop testing) on ImageNet validation.", "6.05% [S1]"),
    ("top-1 error", "Table 3. Error rates (%, 10-crop testing) on ImageNet validation.", "21.75% [S1]"),
    ("top-5 error", "Table 3. Top-1 and top-5 results.", "6.05 [S1]"),
    ("top-5 accuracy", "Table 3. Error rates (%, 10-crop testing) on ImageNet validation.", None),
])
def test_numbered_table_error_header_and_percent_scale(metric, caption, expected):
    """原表表头和百分比表注共同支持答案；不同指标或未注明的单位不互相推断。"""
    from evidenceflow.generation.table_lookup import table_result

    source = _value_binding_source(
        f"Table 3:\nModel\ttop-1 err.\ttop-5 err.\nResNet-101\t21.75\t6.05\n\n{caption}", table_id="resnet3",
    )
    query = f"In Table 3 of Deep Residual Learning for Image Recognition, what is the ImageNet validation {metric} of ResNet-101?"
    answer = table_result(query, [source], refused=False)
    if expected is None:
        assert answer.status == "insufficient_context"
    else:
        assert answer.answer_text == expected


def test_adaptive_unique_native_cell_needs_no_navigation():
    """已定向的唯一单格使用同一首搜、Context、原页引用和预算，模型调用为零。"""
    table = ("Table 3:\nModel\ttop-1 err.\ttop-5 err.\nResNet-101\t21.75\t6.05\n\n"
             "Table 3. Error rates (%, 10-crop testing) on ImageNet validation.")
    query = "In Table 3, what is the ImageNet validation top-5 error of ResNet-101?"
    result = run(query, [grid(table)], [], decisions=[])
    assert result.answer.answer == "6.05% [S1]"
    assert result.termination_reason == "answered" and result.actions == ("search", "answer")
    assert (result.searches, result.opens, result.llm_calls) == (1, 0, 0)
    assert result.answer.sources[0].chunk_id == "0" and result.generation_context_chunk_ids == ("0",)
    assert result.evidence[0].in_generation_context and result.evidence[0].cited


def test_adaptive_table_missing_a_cell_still_allows_navigation():
    """首搜只有表注时继续既有补证链，补到明确单位的表体才回答。"""
    table = "Table 3:\nModel\ttop-5 err. (%)\nResNet-101\t6.05"
    query = "In Table 3, what is the ImageNet validation top-5 error of ResNet-101?"
    result = run(query, [("Results", "Table 3. ImageNet validation results."), grid(table)], [REFUSAL])
    assert result.answer.answer == "6.05% [S2]"
    assert result.actions == ("search", "answer", "open", "answer")
    assert (result.searches, result.opens, result.llm_calls) == (1, 1, 2)


def test_table_cell_route_does_not_replace_aggregation():
    """题面要求聚合时，不能把某一单元格的值冒充计算结果。"""
    from evidenceflow.generation.table_lookup import table_result
    table = DocumentChunk(chunk_id="aggregate", document_id="paper", file_name="paper.pdf", content_hash="test",
                          chunk_index=0, token_count=20, content="Table 2:\nModel\tRecall\nBeta\t20\nGamma\t40",
                          metadata={"table_id": "table2"})
    context = ContextBuilder(SimpleNamespace(encode=lambda s: list(map(ord, s))), 1000).build(
        [RetrievedChunk(chunk=table, rank=1, similarity_score=1)])
    assert table_result("What is the average Recall score of Beta and Gamma in Table 2?", context.entries, refused=False) is None


def test_multilevel_table_keeps_column_paths_and_row_dimensions():
    """分组表头同名子列按路径区分，同块内的合并行组名向后续行继承。"""
    from evidenceflow.ingestion.tables import table_rows

    def element(index, lines):
        words = []
        for line, (y, cells) in enumerate(lines):
            for x, text in cells:
                words.append((x, y, x+15, y+8, text, index, line*20+len(words), 0))
        return dict(block_index=index, table_words=words)

    header = element(0, [(0, [(0, "Training"), (30, "Model"), (75, "Top-20"), (135, "Top-100")]),
                         (10, [(60, "NQ"), (90, "WQ"), (120, "NQ"), (150, "WQ")])])
    body = element(1, [(25, [(0, "Single"), (30, "Beta"), (60, "11"), (90, "22"), (120, "33"), (150, "44")]),
                       (35, [(30, "Gamma"), (60, "55"), (90, "66"), (120, "77"), (150, "88")])])
    rows = table_rows([header, body])
    assert rows == [["Training / Model", "Top-20 / NQ", "Top-20 / WQ", "Top-100 / NQ", "Top-100 / WQ"],
                    ["Single-Beta", "11", "22", "33", "44"], ["Single-Gamma", "55", "66", "77", "88"]]


def test_shared_row_alias_survives_chunking_without_discarding_table(tmp_path):
    """完整版本可取值；简称歧义随每块传播，未检索到另一版本也不能误答。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured

    path = tmp_path / "variants.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for y, cells in [(90, ("Model", "Recall", "F1")), (115, ("Beta (fast)", "71.2", "90.3")),
                         (130, ("Beta (full)", "82.3", "96.1"))]:
            for x, text in zip((72, 220, 320), cells):
                page.insert_text((x, y), text)
        page.insert_text((72, 160), "Table 2: Model variants.")
        pdf.save(path)
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda s: list(map(ord, s)))
    chunks = chunk_document_structured(doc, parse_structured_document(doc, path).elements, tokenizer, 60)
    tables = [c for c in chunks if c.metadata.get("table_id")]
    assert len(tables) == 2
    assert all("beta" in c.metadata["table_ambiguous_rows"] for c in tables)
    context = ContextBuilder(tokenizer, 1000).build([RetrievedChunk(chunk=tables[0], rank=1, similarity_score=1)])
    generator = Generator(Replies())
    assert generator.generate("What is the Recall score of Beta (fast) in Table 2?", context).answer_text == "71.2 [S1]"
    for query in ["What is the Recall score of Beta in Table 2?", "表2中 Beta 的 Recall 是多少？"]:
        assert generator.generate(query, context).clarification_required


@pytest.mark.parametrize("conflict", [False, True])
def test_table_scope_uses_candidates_not_all_context_documents(conflict):
    """无关文档不影响唯一表格；另一篇同号表必须澄清来源。"""
    table = "Table 1:\nModel\tRecall\nBeta\t45.5"
    chunks = [DocumentChunk(chunk_id=str(i), document_id=str(i), content=text,
                            chunk_index=0, file_name=f"paper{i}.pdf", content_hash="test",
                            token_count=len(text), metadata={"table_id": str(i)} if i == 0 or conflict else {})
              for i, text in enumerate([table, table.replace("45.5", "91.0") if conflict else "Unrelated background."])]
    builder = ContextBuilder(SimpleNamespace(encode=lambda s: list(map(ord, s))), 2000)
    context = builder.build([RetrievedChunk(chunk=c, rank=i, similarity_score=1) for i, c in enumerate(chunks, 1)])
    answer = Generator(Replies()).generate("What is the Recall score of Beta in Table 1?", context)
    if conflict:
        assert answer.clarification_required and "45.5" not in answer.answer_text
    else:
        assert answer.answer_text == "45.5 [S1]"


@pytest.mark.parametrize("above", [True, False])
def test_table_regions_keep_multiline_groups_and_mixed_captions(tmp_path, above):
    """真实坐标下组名不打断表体，同页上下置表题不互相影响。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured

    path = tmp_path / "regions.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for number, top, upper in [(1, 100, above), (2, 300, not above)]:
            page.insert_text((72, top - 20 if upper else top + 90), f"Table {number}: Scores.")
            for x, label in [(120, "Model"), (230, "Recall"), (330, "F1")]:
                page.insert_text((x, top), label)
            page.insert_text((420, top+12), "Other column text.", fontsize=8)
            page.insert_text((72, top+25), "Open\nBook", fontsize=8)
            for y, name, score in [(top+25, "Beta", str(number*10+1)), (top+37, "Gamma", str(number*10+2))]:
                for x, value in [(120, name), (230, score), (330, "9")]:
                    page.insert_text((x, y), value, fontsize=8)
        pdf.save(path)
    doc = load_document(path, tmp_path)
    chunks = chunk_document_structured(doc, parse_structured_document(doc, path).elements,
                                       SimpleNamespace(encode=lambda s: list(map(ord, s))), 500)
    tables = [c for c in chunks if c.metadata.get("table_id")]
    assert len(tables) == 2
    assert sum("Other column text." in c.content for c in chunks) == 2
    for number in (1, 2):
        table = next(c for c in tables if c.content.startswith(f"Table {number}:"))
        assert f"Open Book-Beta\t{number*10+1}\t9" in table.content
        assert f"Open Book-Gamma\t{number*10+2}\t9" in table.content


def test_caption_continuation_preserves_span_and_stops_at_body():
    """同宽且行距连续的题注保持原文跨度，跨栏、分段和表体不能并入。"""
    from evidenceflow.ingestion.structure import _extend_caption

    caption = dict(element_type="table_caption", text="Table 2: We compare\n",
                   char_end=20, bbox=[70, 60, 320, 70])
    line = dict(raw_text="several different systems.\n", char_start=20,
                char_end=47, bbox=[71, 72, 319, 82])
    for different in (dict(bbox=[325, 72, 575, 82]), dict(bbox=[70, 92, 320, 102]),
                      dict(raw_text="Model\nScore\nAccuracy\n")):
        assert not _extend_caption(caption, {**line, **different})
    assert _extend_caption(caption, line)
    assert caption["char_end"] == 47 and caption["text"].endswith("systems.\n")


def test_table_chunks_cite_only_the_matching_body(tmp_path):
    """真实 PDF 超预算后各块仍含表号和表头。错列即使带合法引文也不能交付。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured

    path = tmp_path / "scores.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for i, cells in enumerate([("", "Size", "Recall", "F1"),
                                   ("Alpha (ours)", "2M", "33.1", "29.4"),
                                   ("Beta (ours)", "", "51.2", "30.5")]):
            for j, cell in enumerate(cells):
                page.insert_text((72+j*105, (90, 114, 126)[i]), cell)
        page.insert_text((72, 160), "Table 2: Model scores.")
        pdf.save(path)
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda s: list(map(ord, s)))
    elements = parse_structured_document(doc, path).elements
    chunks = chunk_document_structured(doc, elements, tokenizer, 65)
    bodies = [(c.metadata, c.content) for c in chunks if "table_id" in c.metadata]
    assert len(bodies) == 2 and all(c.token_count <= 65 for c in chunks)
    assert all("Recall" in text and "Table 2:" in text for _, text in bodies)
    q = "What is the Recall score of Beta in Table 2?"
    wrong = {"status": "answered", "answer": "30.5 [S2]"}
    r = run(q, bodies, [], hits=2, decisions=[])
    assert r.answer.answer == "51.2 [S2]" and r.llm_calls == 0
    assert run(q.replace("Recall", "Size"), bodies, [wrong], hits=2).answer.status == "insufficient_context"
    assert run(q, bodies[:1], [wrong]).answer.status == "insufficient_context"
    assert run(q, [("Legacy", bodies[1][1])], [wrong], opens=0).answer.status == "insufficient_context"
    assert run(q, [bodies[0], grid(bodies[1][1], "different")], [wrong], hits=2).answer.status == "insufficient_context"


def test_group_and_version_are_part_of_row_identity():
    """同规格跨组须澄清，版本号中的数字分隔符不能删除。"""
    text = "Table 2:\nModel\tSize\tRecall\nAlpha-base\t2M\t33.1\nBeta-base\t4M\t51.2"
    q = "What is the Recall score of Beta-base in Table 2?"
    assert run(q, [grid(text)], []).answer.answer == "51.2 [S1]"
    assert run(q.replace("Beta-", ""), [grid(text)], []).answer.clarification_required
    versions = text.replace("Alpha-base", "Suite-1-2").replace("Beta-base", "Suite-12")
    assert run(q.replace("Beta-base", "Suite-12"), [grid(versions)], []).answer.answer == "51.2 [S1]"


def test_clarification_separate_from_refusal():
    """核对原表候选，并验证兼容状态、终止原因及拒答统计。"""
    from evidenceflow.api.app import CitedAnswer
    from evidenceflow.webui.service import WebUIResult, render_answer

    table = "Table 2:\nModel\tRecall\nBeta\t22.4\nGamma\t39.7"
    result = run("What is the baseline recall?", [grid(table)], [REFUSAL])
    answer = result.answer
    assert answer.status == "insufficient_context" and answer.clarification_required
    assert result.termination_reason == "clarification_required"
    assert "Beta, Gamma [S1]" in answer.answer and "Omega" not in answer.answer
    assert result.opens == 0 and result.llm_calls == 2
    assert CitedAnswer.model_validate(answer).model_dump(mode="json")["clarification_required"]
    assert "需要澄清" in render_answer(WebUIResult(question=answer.query, answer=answer))
    summary = status_summary(SimpleNamespace(observations={"q": answer}, diagnoses={}),
                             {"q": SimpleNamespace(expected_status="answered")})
    assert summary["clarification_required"] == ["q"] and not summary["answerable_abstained"]
    stats = abstention_metrics([("answerable", "CLARIFICATION_REQUIRED"), ("answerable", "INSUFFICIENT_CONTEXT")])
    assert stats["clarification_count"] == 1 and stats["answerable_false_abstention_rate"] == 0.5


def test_model_clarification_stops_agent_without_evidence_retry():
    """显式澄清沿用Agent等待用户的终止路径，不把歧义当成缺证继续补搜。"""
    text = "请指定论文及实验设置。"
    reply = {"status": "insufficient_context", "answer": text, "clarification_required": True}
    result = run("这些方法的平均 CD 是多少？", [("Results", "Several experimental settings are reported.")], [reply])
    assert result.termination_reason == "clarification_required"
    assert result.answer.clarification_required and result.answer.answer == text
    assert result.opens == 0


def test_score_uses_named_column_and_requires_unique_model():
    """按唯一列和行直接取值；基线有歧义时仍走原来的澄清处理。"""
    table = "Table 2:\nModel\tOverall\tRecall\nBeta\t42.1\t31.0\nGamma\t22.4\t19.5"
    query = "What is the Recall score of Beta in Table 2?"
    wrong = {"status": "answered", "answer": "42.1 [S1]"}
    result = run(query, [grid(table)], [], decisions=[])
    assert result.answer.answer == "31.0 [S1]" and result.llm_calls == 0
    passages = [grid(table), ("Notes", "Results\nin\nTable2\nare official.")]
    ambiguous = run(query.replace("Beta", "the baseline model"), passages, [wrong], hits=2)
    assert ambiguous.answer.clarification_required and "42.1" not in ambiguous.answer.answer
    assert ambiguous.llm_calls == 1
    for incomplete in (table.replace("42.1\t", ""), table.replace("Recall", "Precision"), table.replace("Overall", "Recall")):
        assert run(query, [grid(incomplete)], [REFUSAL]).answer.status == "insufficient_context"


def test_numeric_score_next_to_text_columns():
    """计算量、硬件和分数并列时只取数值列，训练进度不同的行保持独立。"""
    table = ("Table 3:\nModel\tCost\tHardware\tRecall\nBeta\t1.2e6 / 2e3\t4 GPUs\t82.4\n"
             "30% trained\t3e5 / 2e3\t2 GPUs\t71.9")
    query = "What is the Recall score of Beta in Table 3?"
    assert run(query, [grid(table)], [REFUSAL]).answer.answer == "82.4 [S1]"
    assert run(query, [grid(table.replace("71.9", "-"))], []).answer.answer == "82.4 [S1]"
    assert run(query, [grid(table.replace("82.4", "-"))], []).answer.status == "insufficient_context"


@pytest.mark.parametrize("case", ["rows", "no_neighbor", "no_budget"])
def test_explicit_table_refusal_reads_once_only_with_budget(case):
    """有新表体才重生成，无读取额度或无邻块仍记缺证。"""
    passages = [("Results", "Table 2: Recall.")]
    if case != "no_neighbor":
        passages.append(("Results", "Beta recall 82.3"))
    result = run("What is Beta recall in Table 2?", passages,
                 [REFUSAL, {"status": "answered", "answer": "82.3 [S2]"}], opens=int(case != "no_budget"))
    assert result.opens == int(case != "no_budget") and not result.answer.clarification_required
    if case == "rows":
        assert result.answer.sources[0].chunk_id == "1" and result.llm_calls == 3
        assert result.supplemental_context_chunk_ids == ("1",)
    else:
        assert result.termination_reason == "insufficient_evidence" and result.llm_calls == 2


def test_visible_evidence_retains_original_label():
    """筛掉相关工作后，候选仍可审计，但只有实际入模的块参与覆盖统计。"""
    quote = "Our corpus has 30 records."
    claim = {"text": "30", "evidence": [{"source_label": "[S2]", "quote": quote}]}
    result = run("How many records are in the corpus?", [("Related Work", "90 records"), ("Data", quote)],
                 [{"parts": [{"answer": claim, "purpose": None}]}], hits=2)
    assert result.answer.answer == "30 [S2]" and result.generation_context_chunk_ids == ("1",)
    assert [(e.chunk_id, e.in_generation_context) for e in result.evidence] == [("0", False), ("1", True)]


@pytest.mark.parametrize("above", [True, False])
def test_adjacent_tables_do_not_steal_each_others_rows(tmp_path, above):
    """上置表题间的末行不能配给下一表，下置表题之后的完整表格属于下一表。"""
    import pymupdf
    from evidenceflow.ingestion import structure
    from evidenceflow.ingestion.loader import load_document

    path = tmp_path / "adjacent.pdf"
    c1, c2 = "Table 1: First results.", "Table 2: Other results."
    one, two = "A\n10\n20\n30", "B\n4e10\n5.1E-3\n60"
    blocks = [c1, "Method\nAccuracy\nRecall", one, c2, two] if above else [one, c1, two, c2]
    positions = [70, 95, 145, 230, 255] if above else [70, 145, 210, 285]
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for i, block in enumerate(blocks):
            page.insert_text((72, positions[i]), block)
        pdf.save(path)
    elements = structure.parse_structured_document(load_document(path, tmp_path), path).elements
    by_text = {e["text"].strip(): e for e in elements}
    assert by_text[one]["parent_id"] != by_text[c2]["element_id"]
    assert by_text[two]["parent_id"] == by_text[c2]["element_id"]


def test_header_and_data_belong_to_same_upper_caption(tmp_path):
    """上置表题、表头和数值块在预算内共用一个引文，下一张表不能混入。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured

    path = tmp_path / "scores.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for i, text in enumerate(["Table 1: Scores.", "Model\nOverall\nRecall", "Beta\n42.1\n31.0",
                                  "Table 2: Timing.", "Model\nTime\nMemory"]):
            page.insert_text((72, [70, 95, 145, 230, 255][i]), text)
        pdf.save(path)
    doc = load_document(path, tmp_path)
    chunks = chunk_document_structured(doc, parse_structured_document(doc, path).elements,
                                       SimpleNamespace(encode=lambda s: list(map(ord, s))), 500)
    first = chunks[0]
    assert len(first.metadata["element_ids"]) == 3 and "Table 2" not in first.content
    assert "Recall" in first.content and "31.0" in first.content


@pytest.mark.parametrize("style", ["full", "short", "new_table", "different_header"])
def test_cross_page_table_identity_and_citation(tmp_path, style):
    """显式续表复用身份、重复表头逐页保留；同号新表不合并，答案引用实际数据页。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured
    from evidenceflow.citation import assemble_rag_answer

    path = tmp_path / "continued.pdf"
    continued = style in {"full", "short"}
    with pymupdf.open() as pdf:
        for n, (name, value) in enumerate([("Beta (base)", "31.0"), ("Beta (large)", "47.2")]):
            page = pdf.new_page()
            caption = "Table 1: Scores." if n == 0 else {
                "full": "Table 1: Scores (continued).", "short": "Table 1 (continued)",
                "new_table": "Table 1: Other scores.", "different_header": "Table 1 (continued)",
            }[style]
            page.insert_text((72, 70), caption)
            metric = "Precision" if n == 1 and style == "different_header" else "Recall"
            for y, cells in [(100, ("Model", metric, "F1")), (125, (name, value, "22.0"))]:
                for x, cell in zip((72, 230, 330), cells):
                    page.insert_text((x, y), cell)
        pdf.save(path)
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text: list(map(ord, text)))
    chunks = chunk_document_structured(doc, parse_structured_document(doc, path).elements, tokenizer, 500)
    tables = [c for c in chunks if c.metadata.get("table_id")]
    assert len(tables) == 2
    assert len({c.metadata["table_id"] for c in tables}) == (1 if continued else 2)
    assert [(c.page_start, c.page_end) for c in tables] == [(1, 1), (2, 2)]
    if continued:
        hits = [RetrievedChunk(chunk=c, rank=i, similarity_score=1) for i, c in enumerate(tables, 1)]
        context = ContextBuilder(tokenizer, 2000).build(hits)
        query = "What is the Recall score of Beta (large) in Table 1?"
        generated = Generator(Replies()).generate(query, context)
        answer = assemble_rag_answer(query=query, generated_answer=generated, built_context=context, retrieved_chunks=hits)
        assert answer.answer == "47.2 [S2]" and answer.sources[0].page_start == 2
        # 只检索到一页时，整表中的简称冲突也不能消失。
        context = ContextBuilder(tokenizer, 2000).build(hits[1:])
        assert Generator(Replies()).generate(query.replace(" (large)", ""), context).clarification_required


def test_figure_labels_below_numeric_table_remain_separate(tmp_path):
    """表下紧邻的可视化标签没有沿用表格列，不能污染已完整的数值表。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured

    path = tmp_path / "table_and_figure.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 70), "Table 1: Scores.")
        for y, cells in [(100, ("Model", "Recall", "F1")), (125, ("Beta", "31.0", "22.0"))]:
            for x, cell in zip((72, 230, 330), cells):
                page.insert_text((x, y), cell)
        for x, text in [(110, "Input"), (270, "Prediction"), (430, "GT")]:
            page.insert_text((x, 150), text)
        page.insert_text((72, 300), "Figure 1: Visual comparison.")
        pdf.save(path)
    doc = load_document(path, tmp_path)
    chunks = chunk_document_structured(doc, parse_structured_document(doc, path).elements,
                                       SimpleNamespace(encode=lambda text: list(map(ord, text))), 500)
    tables = [c for c in chunks if c.metadata.get("table_id")]
    assert len(tables) == 1 and "Beta\t31.0\t22.0" in tables[0].content
    assert "Prediction" not in tables[0].content
    assert any("Prediction" in c.content for c in chunks)


def test_cross_page_incomplete_row_is_not_joined_by_position(tmp_path):
    """跨页缺行名/缺值不按位置拼接；续页的完整行仍可查，缺格返回缺证。"""
    import pymupdf
    from evidenceflow.ingestion.service import load_document, parse_structured_document, chunk_document_structured

    path = tmp_path / "split_row.pdf"
    with pymupdf.open() as pdf:
        for n, rows in enumerate([[("Beta", "", "22", "3")], [("", "47.2", "21", "4"), ("Gamma", "52", "24", "5")]]):
            page = pdf.new_page()
            page.insert_text((72, 70), "Table 1: Scores." if n == 0 else "Table 1 (continued)")
            for i, row in enumerate([("Model", "Recall", "F1", "Cost"), *rows]):
                for x, cell in zip((72, 230, 330, 430), row):
                    if cell:
                        page.insert_text((x, 100 + 25*i), cell)
        pdf.save(path)
    doc = load_document(path, tmp_path)
    tokenizer = SimpleNamespace(encode=lambda text: list(map(ord, text)))
    chunks = chunk_document_structured(doc, parse_structured_document(doc, path).elements, tokenizer, 500)
    hits = [RetrievedChunk(chunk=c, rank=i, similarity_score=1) for i, c in enumerate(chunks, 1)]
    context = ContextBuilder(tokenizer, 2000).build(hits)
    generator = Generator(Replies())
    assert generator.generate("What is the Recall score of Beta in Table 1?", context).status == "insufficient_context"
    assert generator.generate("What is the Recall score of Gamma in Table 1?", context).answer_text == "52 [S2]"


@pytest.mark.parametrize("variant", ["unique", "duplicate", "plain", "wrong_page"])
def test_structured_table_maps_only_unique_original_caption(variant):
    """表体重排后按完整原文表注定位，重复表注、无结构身份及错页均不得借短锚点命中。"""
    from evidenceflow.domain.evaluation_v2 import EvidenceAlternative
    from evidenceflow.domain.document import Document, DocumentSegment
    from evidenceflow.eval.stable_mapping import validate_source, map_source_to_chunks

    caption = "Table 1: Scores on Dataset A."
    source = "Intro. " + caption + " Model Recall Beta 31.0."
    if variant == "duplicate":
        source += " Other section. " + caption + " Model Recall Beta 55.0."
    doc = Document(document_id="doc", content_hash="hash", source_path="p.pdf", file_name="p.pdf",
                   file_type="pdf", segments=[DocumentSegment(content=source, page_number=1)])
    evidence = EvidenceAlternative.model_validate({
        "document_id": "doc", "content_version": "hash", "evidence_anchor": "Scores on Dataset A.",
        "locator": {"page_start": 1, "page_end": 1, "occurrence": 1,
                    "left_context": "Intro. Table 1:", "right_context": "Model Recall"},
    })
    table = DocumentChunk(chunk_id="table", document_id="doc", content_hash="hash", file_name="p.pdf",
                          content="Table 1:\nModel\tRecall\nBeta\t31.0\n\n" + caption,
                          token_count=40, chunk_index=0).model_copy(update={
        "metadata": {} if variant == "plain" else {"table_id": "caption"},
        "page_start": 2 if variant == "wrong_page" else 1,
        "page_end": 2 if variant == "wrong_page" else 1,
    })
    validation = validate_source(evidence, doc)
    assert validation["source_valid"]
    status, bundles, _ = map_source_to_chunks(evidence, doc, [table], validation)
    assert status == ("FULLY_MAPPED" if variant == "unique" else "UNMAPPED")
    assert bundles == ([["table"]] if variant == "unique" else [])


def _value_binding_source(passage, *, table_id=None):
    """构造与正常生成上下文同形的单个已引用原文块。"""
    from evidenceflow.domain.answer import SourceReference
    from evidenceflow.domain.context import ContextEntry

    source = SourceReference(source_label="[S1]", chunk_id="paper-chunk", document_id="paper", file_name="paper.pdf")
    return ContextEntry(source_label="[S1]", chunk_id=source.chunk_id, content=passage,
                        source_reference=source, retrieval_rank=1, token_count=20, table_id=table_id)


def _review_value_binding(question, answer, source, quote, *, enabled=True, candidate_evidence=True, fact_quote=None):
    """让复核模型固定误放行，检查实际入口的加固行为和调用次数。"""
    excerpt = {"source_label": source.source_label, "quote": quote}
    payload = _part_verdict(question, answer, source.source_label, fact_quote or quote)
    if candidate_evidence:
        payload["verdicts"][0]["candidate_evidence"] = [excerpt]
    calls = []

    class AcceptingClient(Replies):
        """按现有协议给出单一判定，并记录复核所用的模型请求。"""

        def generate_json(self, messages, *, schema_name, json_schema):
            calls.append(schema_name)
            return super().generate_json(messages)

    generator = Generator(AcceptingClient(payload), **({"verify_value_bindings": True} if enabled else {}),
                          candidate_evidence_review=candidate_evidence)
    accepted = generator.review_part_revision(question, question, f"{answer} {source.source_label}", [source])
    assert calls == ["part_revision_review"]
    return accepted


@pytest.mark.parametrize(("enabled", "candidate_evidence", "value", "accepted"), [
    (False, True, "13", True),
    (True, True, "13", False),
    (True, False, "13", False),
    (True, True, "28", True),
])
def test_value_bindings_ordered_storage_binds_the_value_to_the_requested_condition(enabled, candidate_evidence, value, accepted):
    """摘录包含正确原文时仍需检查两组值的位置，默认采纳路径保持原样。"""
    question = "How much storage does Atlas require when embeddings are compressed to three bits per dimension?"
    quote = "13 GiB or 28 GiB when compressing embeddings to 1 or 3 bit(s) per dimension, respectively"
    source = _value_binding_source(f"Atlas only requires {quote}.")
    assert _review_value_binding(question, f"At three bits per dimension, Atlas requires {value} GiB.", source, quote,
                   enabled=enabled, candidate_evidence=candidate_evidence) is accepted


@pytest.mark.parametrize(("relation", "answer", "relation_quoted"), [
    ("The latency of Atlas was 7 and 11 ms at 1, 2, and 3 threads, respectively.", "7 ms", True),
    ("The latency of Atlas was 7 and 11 ms at 1 and 3 threads.", "7 ms", True),
    ("The latency of Atlas was 7 and 11 ms at 1 and 3 threads, respectively.", "0.007 seconds", True),
    ("The latency of Atlas was 7 and 11 ms at 1 and 3 threads, respectively.", "7 and 11 ms", True),
    ("The latency of Atlas was 7 and 11 ms at 1 and 3 threads, respectively.", "7 ms", False),
    ("The latency of Nova was 7 and 11 ms at 1 and 3 threads, respectively.", "7 ms", True),
    ("The peak latency of Atlas was 7 and 11 ms at 1 and 3 threads, respectively.", "7 ms", True),
])
def test_value_bindings_ordered_values_leave_ambiguous_or_unrelated_numeric_evidence_to_review(relation, answer, relation_quoted):
    """不同对象和指标、截短摘录、单位转换及非一一对应都保留语义复核。"""
    question = "What was the latency of Atlas at three threads?"
    direct = "The latency of Atlas at three threads was 7 ms."
    source = _value_binding_source(f"{direct} {relation}")
    quote = relation if relation_quoted else "7 ms"
    assert _review_value_binding(question, answer, source, quote)


def test_value_bindings_ordered_latency_uses_only_the_unique_quoted_relation():
    """同一指标在多个对应关系中出现，或另一个摘录提供直接支持时不覆盖判定。"""
    question = "What was the latency of Atlas at three threads?"
    relation = "The latency of Atlas was 7 and 11 ms at 1 and 3 threads, respectively."
    conflicting = "The latency of Atlas was 4 and 7 ms at 1 and 3 threads, respectively."
    assert not _review_value_binding(question, "7 ms", _value_binding_source(relation), relation)
    assert _review_value_binding(question, "11 ms", _value_binding_source(relation), relation)
    assert _review_value_binding(question, "7 ms", _value_binding_source(f"{relation} {conflicting}"), relation)
    direct = "The latency of Atlas at three threads was 7 ms."
    assert _review_value_binding(question, "7 ms", _value_binding_source(f"{relation} {direct}"), relation, fact_quote=direct)


def test_value_bindings_ordered_storage_does_not_confuse_local_condition_order():
    """同单位同位数的关系若交换了局部实验对象，不能据此改判。"""
    question = "How much storage does Atlas require when embeddings are compressed on CPU not GPU to three bits per dimension?"
    relation = "Atlas requires 13 and 28 GiB when compressing embeddings on GPU not CPU to 1 and 3 bits per dimension, respectively."
    direct = "Atlas requires 13 GiB when compressing embeddings on CPU not GPU to three bits per dimension."
    assert _review_value_binding(question, "13 GiB", _value_binding_source(f"{direct} {relation}"), relation)


@pytest.mark.parametrize(("table_id", "delimiter", "answer", "accepted"), [
    ("benchmark", "\t", "32%", False),
    ("benchmark", "\t", "76%", True),
    ("benchmark", "\t", "0.76", True),
    (None, "\t", "32%", True),
    ("benchmark", " ", "32%", True),
])
def test_value_bindings_table_value_review_uses_structured_single_cell_lookup(table_id, delimiter, answer, accepted):
    """已有表体结构和相同单位才用查格结果，对照旧抽取和转换场景。"""
    question = "What is the Recall score of Atlas in Table 4?"
    quote = f"Nova{delimiter}32%"
    passage = f"Table 4:\nMethod{delimiter}Recall\nAtlas{delimiter}76%\n{quote}"
    assert _review_value_binding(question, answer, _value_binding_source(passage, table_id=table_id), quote) is accepted


def test_value_bindings_table_value_review_preserves_aggregate_and_ratio_paths():
    """聚合题继续交给语义复核，复合单元格不当成单一表值。"""
    from evidenceflow.generation.table_lookup import table_result

    passage = "Table 4:\nMethod\tRecall\nAtlas\t76/100\nNova\t32"
    source = _value_binding_source(passage, table_id="benchmark")
    aggregate = "What is the average Recall score of Atlas and Nova in Table 4?"
    assert table_result(aggregate, [source], refused=False) is None
    assert _review_value_binding(aggregate, "32", source, "Nova\t32")
    assert _review_value_binding("What is the Recall score of Atlas in Table 4?", "32", source, "Nova\t32")


@pytest.mark.parametrize(("subject", "scope", "answer", "accepted"), [
    ("Atlas encoder", "input lengths", "12 ms", False),
    ("Atlas encoder", "input lengths", "19 ms", True),
    ("Nova encoder", "input lengths", "12 ms", True),
    ("Atlas encoder peak", "input lengths", "12 ms", True),
    ("Atlas encoder", "output lengths", "12 ms", True),
])
def test_value_bindings_subject_first_latency_binds_the_input_length(subject, scope, answer, accepted):
    """识别主体在前的指标短语，输入长度的冠词和单复数不改变绑定对象。"""
    question = "What was the Atlas encoder latency for an input length of 256 tokens?"
    quote = f"The {subject} latency was 12 and 19 ms for {scope} of 128 and 256 tokens, respectively."
    assert _review_value_binding(question, answer, _value_binding_source(quote), quote) is accepted


def test_value_bindings_table_number_first_uses_the_existing_unique_cell():
    """表号前置仍用同一行列定位，正例与跨行错误用相同表体核验。"""
    question = "In Table 7, what is the Recall value for Cobalt?"
    correct_row = "Cobalt\t81.4\t85.3"
    other_row = "Amber\t78.2\t83.1"
    passage = f"Table 7: Encoder retrieval scores.\nEncoder\tRecall\tPrecision\n{correct_row}\n{other_row}"
    source = _value_binding_source(passage, table_id="encoder-scores")
    assert _review_value_binding(question, "81.4", source, correct_row)
    assert not _review_value_binding(question, "78.2", source, other_row)


@pytest.mark.parametrize(("question", "grid", "correct", "wrong", "quote", "value", "page"), [
    ("At 5,000 samples, what inlier ratio does GeoTransformer report on 3DLoMatch?",
     "# Samples\t3DMatch / 5000\t3DLoMatch / 5000\n"
     "Inlier Ratio (%) ↑ / GeoTransformer (ours)\t71.9\t43.5\n"
     "Registration Recall (%) ↑ / GeoTransformer (ours)\t92.0\t75.0",
     "The inlier ratio on 3DLoMatch at 5,000 samples is 43.5%.",
     "The inlier ratio on 3DLoMatch at 5,000 samples is 71.9%.",
     "GeoTransformer (ours)\t71.9\t43.5", "43.5%", 6),
    ("How many test queries does ArguAna contain?",
     "Dataset\tLicense\t# Passages\t# Test Queries\nArguAna (Wachsmuth et al., 2018)\tCC BY 4.0\t8674\t1406",
     "ArguAna contains 1406 test queries.", "ArguAna contains 8674 test queries.", "CC BY 4.0\t8674\t1406",
     "1406 test queries", 18),
    ("What STS-B score is listed under p = 0.5?",
     "p\t0.05\t0.5\tFixed 0.1\nSTS-B\t81.1\t71.0\t43.6",
     "The STS-B score is 71.0.", "The STS-B score is 43.6.", "STS-B\t81.1\t71.0\t43.6", "71.0", 4),
])
def test_value_bindings_table_natural_question_uses_the_unique_cited_cell(question, grid, correct, wrong, quote, value, page):
    """无表号的原问以引用内唯一表确定行列，复述条件中的数字不当作答案。"""
    from evidenceflow.citation import assemble_rag_answer

    structured = _value_binding_source(f"Table 1:\n{grid}", table_id="table")
    assert _review_value_binding(question, correct, structured, quote)
    assert not _review_value_binding(question, wrong, structured, quote)
    assert _review_value_binding(question, wrong, structured, quote, enabled=False)

    chunks = [
        DocumentChunk(chunk_id="other", document_id="paper", content_hash="hash", file_name="paper.pdf",
                      content="Table 2:\nMethod\tOther score\nAtlas\t88", token_count=12, chunk_index=0,
                      page_start=page, page_end=page, metadata={"table_id": "other-table"}),
        DocumentChunk(chunk_id="matching", document_id="paper", content_hash="hash", file_name="paper.pdf",
                      content=structured.content, token_count=40, chunk_index=1, page_start=page, page_end=page,
                      metadata={"table_id": "table"}),
    ]
    hits = [RetrievedChunk(chunk=chunk, rank=index, similarity_score=1) for index, chunk in enumerate(chunks, 1)]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 2000).build(hits)
    generator = Generator(Replies(), verify_value_bindings=True)
    generated = generator.generate(question, context)
    answer = assemble_rag_answer(query=question, generated_answer=generated, built_context=context, retrieved_chunks=hits)
    assert answer.answer == f"{value} [S2]"
    assert [source.page_start for source in answer.sources] == [page]
    assert not generator.last_diagnostics["llm_called"]


@pytest.mark.parametrize("candidate_evidence", [False, True], ids=["part-completion", "candidate-evidence"])
@pytest.mark.parametrize(("value", "quote", "enabled", "accepted"), [
    ("8674", "1406", True, False),
    ("1406", "1406", True, True),
    ("1,406", "1406", True, True),
    ("8674", "1406", False, True),
    ("8674", "The benchmark contains 1406 examples.", True, True),
    ("8674", "Other\tNot reported\t1406\t1535", True, True),
])
def test_value_bindings_table_rejects_wrong_count_when_only_correct_cell_is_cited(
    candidate_evidence, value, quote, enabled, accepted,
):
    """复现模型错把 passages 当 test queries，却只引正确单元格的正判。"""
    question = "How many test queries does ArguAna contain?"
    source = _value_binding_source(
        "Table 8:\nDataset\tLicense\t# Passages\t# Test Queries\n"
        "ArguAna (Wachsmuth et al., 2018)\tCC BY 4.0\t8674\t1406\n"
        "Climate-FEVER\tNot reported\t5416593\t1535\n"
        "Other\tNot reported\t1406\t1535\n\nThe benchmark contains 1406 examples.",
        table_id="colbertv2-beir",
    )
    assert _review_value_binding(question, f"ArguAna contains {value} test queries.", source, quote,
                                 enabled=enabled, candidate_evidence=candidate_evidence) is accepted


@pytest.mark.parametrize(("overrides", "accepted"), [({}, False), ({"generation_verify_value_bindings": False}, True)],
                         ids=["production-default", "explicit-control"])
def test_runtime_default_value_bindings_rejects_wrong_table_count(monkeypatch, overrides, accepted):
    """验证正式生成器默认启用数值绑定，显式关闭仍可运行旧对照。"""
    from evidenceflow import runtime
    from evidenceflow.config import Settings

    monkeypatch.delenv("GENERATION_VERIFY_VALUE_BINDINGS", raising=False)
    question = "How many test queries does ArguAna contain?"
    source = _value_binding_source(
        "Table 8:\nDataset\t# Passages\t# Test Queries\nArguAna\t8674\t1406",
        table_id="colbertv2-beir",
    )
    claim = "ArguAna contains 8674 test queries."
    payload = _part_verdict(question, claim, source.source_label, "1406")
    monkeypatch.setattr(runtime, "build_llm_client", lambda _settings: Replies(payload))
    generator = runtime.build_generator(Settings(_env_file=None, **overrides))
    assert generator.review_part_revision(question, question, f"{claim} [S1]", [source]) is accepted


@pytest.mark.parametrize("restriction", ["document", "allowed_chunks", "duplicate_table", "disabled"])
def test_value_bindings_unnumbered_table_respects_scope_and_unique_match(restriction):
    """另一篇、白名单外、同篇多张匹配表和关闭开关时，走原生成入口。"""
    from evidenceflow.domain.question import QuestionPlan

    question = "What STS-B score is listed under p = 0.5?"
    chunks = [
        DocumentChunk(chunk_id="unrelated", document_id="target", content_hash="hash", file_name="target.pdf",
                      content="The reported experiment is on STS-B.", token_count=20, chunk_index=0),
        DocumentChunk(chunk_id="matching", document_id="other" if restriction == "document" else "target",
                      content_hash="hash", file_name="table.pdf", content="Table 3:\np\t0.5\nSTS-B\t71.0",
                      token_count=20, chunk_index=1, metadata={"table_id": "dropout"}),
    ]
    if restriction == "duplicate_table":
        chunks.append(chunks[-1].model_copy(update={"chunk_id": "duplicate", "chunk_index": 2,
            "content": "Table 4:\np\t0.5\nSTS-B\t43.6", "metadata": {"table_id": "another-dropout"}}))
    hits = [RetrievedChunk(chunk=chunk, rank=index, similarity_score=1) for index, chunk in enumerate(chunks, 1)]
    context = ContextBuilder(SimpleNamespace(encode=lambda text: list(map(ord, text))), 2000).build(hits)
    response = ({"parts": [{"answer": None, "purpose": None}]} if restriction in ("document", "allowed_chunks")
                else {"status": "insufficient_context", "answer": "The score is missing."})
    generator = Generator(Replies(response), verify_value_bindings=restriction != "disabled")
    assert generator.generate(question, context, plan=QuestionPlan((question,), question, document_id="target"),
                              part_chunks={0: ("unrelated",)} if restriction == "allowed_chunks" else None
                              ).status == "insufficient_context"
    assert generator.last_diagnostics["llm_called"]
    if restriction in ("document", "allowed_chunks"):
        assert generator.last_diagnostics["visible_chunk_ids"] == ("unrelated",)


@pytest.mark.parametrize(("value", "extra", "short_quote", "accepted"), [
    ("20.1", "", False, True),
    ("10.1", "", False, False),
    ("10.1", "", True, True),
    ("10.1", " The average sentence lengths of NatResNLI's premise and hypothesis are 10.1 and 20.1, respectively.",
     False, True),
    ("10.1", " The average sentence length of a NatResNLI premise is 10.1.", False, True),
])
@pytest.mark.parametrize("candidate_evidence", [False, True])
def test_value_bindings_parallel_subjects_use_only_an_unambiguous_quoted_relation(value, extra, short_quote, accepted,
                                                                                candidate_evidence):
    """只有同句的明确主体和值都能定位时，才拒绝从另一个主体挪用数值。"""
    question = "What is the average sentence length of a NatResNLI premise?"
    relation = "The average sentence lengths of NatResNLI’s premise and hypothesis are 20.1 and 10.1, respectively."
    source = _value_binding_source(f"The dataset consists of 76 premises and 608 hypotheses. {relation}{extra}")
    claim = f"The average sentence length of a NatResNLI premise is {value}."
    assert _review_value_binding(question, claim, source, "20.1 and 10.1" if short_quote else relation,
                                 candidate_evidence=candidate_evidence) is accepted


def test_part_review_uses_catalog_attribution_and_still_checks_validation_split():
    """题面的论文名由目录提供，实引正文仍须独立证明 ONCE 验证集数量。"""
    query = "How many annotated ONCE point clouds are in the validation split, according to Point2Seq?"
    fact_question = "How many annotated ONCE point clouds are in the validation split?"
    retriever = _catalog_scope_retriever(catalog_names={"point2seq": {"paper"}})
    identity = retriever.plan_query(query).source_identity_for_part(0)
    assert identity == ("paper", "Point2Seq")
    assert retriever.plan_query(query, document_id="other").source_identity_for_part(0) == ("other", None)
    file_only = _catalog_scope_retriever(exact_paper_names={"point2seq": "paper"})
    assert file_only.plan_query(query).source_identity_for_part(0) == ("paper", None)
    quote = "5k, 3k, 8k point clouds are annotated as the training, validation, testing split, respectively."
    source = _value_binding_source(f"The ONCE dataset contains one million point clouds, in which {quote}")
    claim = "The validation split contains 3k annotated ONCE point clouds."
    payload = _part_verdict(fact_question, claim, "[S1]", quote)
    scope = {"question_excerpt": "validation split", "established": True,
             "evidence": [{"source_label": "[S1]", "quote": quote}]}
    payload["verdicts"][0]["facts"][0]["scope_checks"] = [scope]

    class ReviewValidationSplit(Replies):
        """验证模型所见的题面仍要求正文提供验证集的划分。"""

        def generate_json(self, messages, *, schema_name, json_schema):
            material = json.loads(messages[-1].content)
            assert material["question"] == material["original_question"] == fact_question
            return super().generate_json(messages)

    generator = Generator(ReviewValidationSplit(payload, payload), verify_value_bindings=True)
    assert generator.review_part_revision(query, query, f"{claim} [S1]", [source], source_identity=identity)
    scope.update(established=False, evidence=[])
    assert not generator.review_part_revision(query, query, f"{claim} [S1]", [source], source_identity=identity)
    assert not generator.review_part_revision(query, query, f"{claim} [S1]", [source], source_identity=("other", None))
    assert not generator.review_part_revision(query, query, f"{claim} [S1]", [source],
                                              source_identity=("paper", "DifferentPaper"))
    assert not generator.review_part_revision(fact_question, fact_question, f"{claim} [S1]", [source],
                                              source_identity=("other", None))

    class OriginalReview(Replies):
        """关闭开关时复核协议仍看到包含出处的原题。"""

        def generate_json(self, messages, *, schema_name, json_schema):
            material = json.loads(messages[-1].content)
            assert material["question"] == material["original_question"] == query
            return super().generate_json(messages)

    baseline = Generator(OriginalReview(_part_verdict(query, claim, "[S1]", quote)))
    assert baseline.review_part_revision(query, query, f"{claim} [S1]", [source], source_identity=identity)

    query = "According to Point2Seq Table 2, how many annotated ONCE point clouds are in the validation split?"
    unverified = retriever.plan_query(query).source_identity_for_part(0)
    assert unverified == ("paper", None)
    reviewer = Generator(OriginalReview(_part_verdict(query, claim, "[S1]", quote)), verify_value_bindings=True)
    assert reviewer.review_part_revision(query, query, f"{claim} [S1]", [source], source_identity=unverified)


def test_value_bindings_table_number_first_accepts_hyphenless_row_alias():
    """仅改变表号位置不改变行定位，原表行名可通过既有连字符别名匹配。"""
    question = "In Table 7, what is the Recall value for Alphabase?"
    source = _value_binding_source("Table 7:\nModel\tRecall\nAlpha-base\t81.4\nOther\t78.2", table_id="table")
    assert _review_value_binding(question, "81.4", source, "Alpha-base\t81.4")
    assert not _review_value_binding(question, "78.2", source, "Other\t78.2")
