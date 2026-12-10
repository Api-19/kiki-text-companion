"""Deterministic local retrieval for confirmed facts."""

# ruff: noqa: RUF001

from datetime import UTC, datetime, timedelta

import pytest

from companion.contracts import MemoryEntry
from companion.memory.retrieval import select_matching_memories


def test_exact_bounded_natural_ranking_and_no_false_match():
    entries = tuple(
        MemoryEntry(
            memory_id=str(index), user_id="synthetic", field="explicit_note",
            value=value, source_timestamp=datetime.now(UTC), deleted_at=None,
        )
        for index, value in enumerate((
            "周一要带书", "周末喜欢拼图", "周末要带拼图", "周末记得带雨伞",
            "周末出门和同学打球", "周末要带便携拼图", "周末不要带剪刀",
        ))
    )
    assert select_matching_memories(entries, "拼图", 5) == (entries[1], entries[2], entries[5])
    assert select_matching_memories(entries, "周末要带什么？", 5) == (
        entries[2], entries[3], entries[5],
    )
    assert select_matching_memories(entries, "周末出门需要带啥", 1) == (entries[2],)
    assert select_matching_memories(entries, "周末拼图要带吗？", 5) == (entries[2], entries[5])
    assert select_matching_memories(
        (entries[5], entries[2]), "周末拼图要带吗？", 1,
    ) == (entries[2],)
    exact = entries[0].model_copy(update={"value": "周末要带什么？见清单"})
    assert select_matching_memories((*entries, exact), "周末要带什么？", 1) == (exact,)
    assert select_matching_memories(entries, "要带什么？", 5) == ()
    assert select_matching_memories(entries, "周末吃什么？", 5) == ()
    assert select_matching_memories(entries, "周末要带课本吗？", 5) == ()
    assert select_matching_memories(entries, "周五拼图要带吗？", 5) == ()


def test_review_scoped_note_uses_existing_authorization_and_management(tmp_path):
    from datetime import UTC, datetime

    from companion.contracts import ConsentRecord
    from companion.memory import CreateMemoryRequest, MemoryService
    from companion.memory.errors import MemoryAuthorizationError

    service = MemoryService(tmp_path / "memory.sqlite", lambda: datetime.now(UTC))
    user = "synthetic-review-user"
    request = CreateMemoryRequest(
        user_id=user, field="explicit_note", value="周末要带合成蓝伞",
        source_timestamp=datetime.now(UTC), explicitly_requested=True,
    )
    with pytest.raises(MemoryAuthorizationError):
        service.create_scoped_note(request, "share-first")
    service.grant_consent(ConsentRecord(
        user_id=user, granted=True, granted_at=datetime.now(UTC),
        allowed_fields=["explicit_note"],
    ))
    scoped = service.create_scoped_note(request, "share-first")
    assert not service.retrieve_memories(user, "周末要带什么？", scope="share-second")
    assert not service.retrieve_memories(user, "周末要带什么？")
    assert service.retrieve_memories(user, "周末要带什么？", scope="share-first") == (scoped,)
    assert service.list_memories(user) == (scoped,)
    service.delete_memory(user, scoped.memory_id)
    assert not service.retrieve_memories(user, "周末要带什么？", scope="share-first")
    service.create_scoped_note(request, "share-first")
    service.revoke_consent(user)
    assert not service.list_memories(user)


@pytest.mark.parametrize("mode", ["fence", "bad-fence", "401", "timeout"])
def test_review_calibration_format_and_reservation(mode, tmp_path):
    import json
    from urllib.error import HTTPError

    from pydantic import SecretStr

    from companion.dialogue.models import BudgetConfig, ProviderConfig
    from companion.dialogue.provider import OpenAICompatibleProvider, ProviderError
    from companion.dialogue.usage import MonthlyUsageLedger
    from companion.runtime.share_calibration import (
        Candidate,
        generate_questions,
        question_failure_message,
    )

    def transport(request, timeout):
        if mode == "401":
            raise HTTPError(request.full_url, 401, "synthetic", {}, None)
        if mode == "timeout":
            raise TimeoutError
        text = '```json\n[{"question":"会追问吗","options":["会","不会"]}]\n```'
        if mode == "bad-fence":
            text += "\nextra text"
        return json.dumps({
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }).encode()

    provider = OpenAICompatibleProvider(
        config=ProviderConfig(base_url="https://example.invalid/v1", model="synthetic",
                              timeout_seconds=5),
        api_key=SecretStr("synthetic"), max_output_tokens=100, transport=transport,
    )
    budget = BudgetConfig(
        monthly_cap_cny="100.00", worst_case_request_cny="0.21", max_output_tokens=100,
        input_cny_per_million="4", output_cny_per_million="16",
    )
    ledger = MonthlyUsageLedger(tmp_path, budget)
    args = ([Candidate("followup", "合成分享", "怎么回事？")], provider, ledger)
    if mode == "fence":
        (question,), uncertainty = generate_questions(*args)
        assert question.options == ["会", "不会"] and uncertainty is None
    else:
        with pytest.raises((ProviderError, ValueError)) as error:
            generate_questions(*args)
        label = {"bad-fence": "模型返回格式", "401": "认证或权限", "timeout": "连接失败或超时"}
        assert label[mode] in question_failure_message(error.value)
    totals = ledger.snapshot(datetime.now(UTC))
    assert totals.reserved_cny == 0
    if mode == "401":
        assert totals.settled_cny == 0
    if mode == "timeout":
        assert totals.settled_cny == budget.worst_case_request_cny


def test_wording_rules_keep_distinct_terms_and_scenes(tmp_path):
    from companion.runtime.share_calibration import Rule, ShareCalibration, Wording

    user = "synthetic-wording-user"
    (tmp_path / "dialogue").mkdir(mode=0o700)
    version = "share-v2-synthetic-wording"
    card = ShareCalibration(tmp_path, user, style_version=version)
    card.save(Rule(kind="closure", answer="合成旧规则"))
    card.save(Wording(scene="bedtime", term="安安", answer="合成睡前用法"))
    card.save(Wording(scene="acknowledgment", term="安安", answer="合成确认用法"))
    card.save(Wording(scene="bedtime", term="晚安呀", answer="合成另一词用法"))
    card.save(Wording(scene="bedtime", term="安安", answer="合成更新后用法"))
    reopened = ShareCalibration(tmp_path, user, style_version=version)
    guidance, terms = reopened.guidance(user)
    assert all(text in guidance for text in (
        "合成旧规则", "合成确认用法", "合成另一词用法", "合成更新后用法",
    ))
    assert "合成睡前用法" not in guidance and not terms
    assert reopened.guidance("synthetic-other-user") == ("", ())
    other_card = ShareCalibration(tmp_path, user, style_version="share-v2-other")
    assert other_card.guidance(user) == ("", ())


_WORDING_EXAMPLES = [
    ("bedtime", "晚安喽", "我准备睡觉了", "明早有事我先睡"),
    ("acknowledgment", "收到哇", "我把表发给你了", "行程就这样定了"),
    ("greeting", "嗨呀", "刚上线打个招呼", "总算又见面了"),
    ("nudge", "回个声呗", "先离开，回来再回你", "等我有空再回"),
    ("followup", "后来咋样呀", "跟你说件事，事情还没说完", "刚才提到后来有变动"),
    ("thanks", "多谢喽", "我帮你拿到了", "替你处理好了"),
    ("apology", "抱歉啦", "你迟到了好久", "你把东西弄错了"),
    ("refusal", "先不去啦", "要不要一起去", "邀请你一起来玩"),
    ("closing", "先撤喽", "那今天先聊到这", "我要下线忙了"),
]


def _wording_library(tmp_path, exchanges):
    from companion.privacy.paired_snippets import PairedSnippet, write_snippets

    library = tmp_path / "library.jsonl"
    write_snippets(library, [
        PairedSnippet(
            snippet_id=f"synthetic-{index}", conversation_id="synthetic",
            source_fingerprint="a" * 64,
            started_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=index),
            partner_turns=[context], owner_reply=[reply],
        )
        for index, (context, reply) in enumerate(exchanges)
    ])
    return library


@pytest.mark.parametrize(("scene", "term", "first", "second"), _WORDING_EXAMPLES)
def test_wording_requires_two_distinct_action_contexts(tmp_path, scene, term, first, second):
    from companion.runtime.share_calibration import analyse_library

    exchanges = [
        (first, term), (second, term), (first + "！", term),
        ("普通聊天", term), ("普通闲聊", term),
        (first, "只是短句"), (second, "只是短句"),
        (first, "哈哈"), (second, "哈哈"),
        (first, term + "我是合成姓名"), (second, term + "我是合成姓名"),
        (first, term + "明天去买合成物件"), (second, term + "明天去买合成物件"),
        (first, term + "嘛"), ("聊一下别的", term + "嘛"),
    ]
    library = _wording_library(tmp_path, exchanges)
    candidates, _ = analyse_library(library, include_wording=True)
    assert [(c.scene, c.term, c.evidence) for c in candidates if c.kind == "wording"] == [
        (scene, term, 2),
    ]


def test_wording_pool_prioritizes_scene_coverage(tmp_path):
    from companion.runtime.share_calibration import analyse_library

    exchanges = [(ctx, term) for _, term, a, b in _WORDING_EXAMPLES for ctx in (a, b)]
    exchanges.extend(
        (ctx, term) for ctx in ("我先睡了", "准备睡觉") for term in ("晚安呀", "晚安啦")
    )
    exchanges.extend([
        ("我在分享一个合成进展", "什么结果？"),
        ("现在确认一下", "行"),
        ("哈哈，试试「合成梗词」", "又来了"),
        ("周末要带合成书", "记下了"),
    ])
    candidates, _ = analyse_library(_wording_library(tmp_path, exchanges), include_wording=True)
    assert {c.kind for c in candidates} == {"wording", "followup", "closure", "joke", "fact"}
    wording = [c for c in candidates if c.kind == "wording"]
    assert len(wording) == 11
    assert {c.scene for c in wording[:9]} == {scene for scene, *_ in _WORDING_EXAMPLES}


def test_paraphrase_preview_filters_active_and_private_material(tmp_path):
    import json

    from companion.dialogue.models import ProviderConfig
    from companion.privacy.paired_snippets import read_snippets, write_snippets
    from companion.runtime.share_paraphrase_calibration import prepare_preview, preview_is_current

    sample = _wording_library(tmp_path, [
        ("甲合成路线", "我先试一回"),
        ("乙合成路线", "等一会"),
        ("先处理合成事项", "要等一会"),
        ("我现在把东西放好了", "先等反应"),
        ("文中有合成私词", "另外一个办法"),
        ("[图片]然后再说", "无图不好说"),
    ])
    entries = read_snippets(sample)
    entries[1] = entries[1].model_copy(update={"started_at": entries[0].started_at})
    entries[2] = entries[2].model_copy(update={"privacy_flags": ["synthetic"]})
    write_snippets(sample, entries)
    sample.with_name("deleted_ids.json").write_text(
        json.dumps({"snippet_ids": [entries[3].snippet_id], "ranges": []}), encoding="utf-8",
    )
    veiled = tmp_path / "synthetic-lexicon.json"
    veiled.write_text(json.dumps({
        "version": 1, "high": {}, "suspect": {"synthetic": ["合成私词"]},
    }), encoding="utf-8")
    service = ProviderConfig(
        base_url="https://example.invalid/v1", model="test-model", timeout_seconds=10,
    )
    preview = prepare_preview(sample, service, veiled)
    assert preview is not None
    (window,) = preview.view()["material"]["windows"]
    assert window["reply"] in (["我先试一回"], ["等一会"])
    assert preview_is_current(preview, sample, veiled)
    veiled.write_text(json.dumps({
        "version": 1, "high": {"synthetic": ["合成路线"]}, "suspect": {},
    }), encoding="utf-8")
    assert not preview_is_current(preview, sample, veiled)
