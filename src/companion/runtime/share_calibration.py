# ruff: noqa: RUF001
"""Local selection, question generation, and confirmed share style additions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from companion.dialogue.context import PromptMessage
from companion.dialogue.provider import (
    InvalidProviderResponse,
    OpenAIProviderUnavailable,
    ProviderError,
    ProviderUnavailableKind,
    provider_failure_unbilled,
)
from companion.dialogue.shared_terms import SharedTerm
from companion.dialogue.usage import (
    BudgetExceeded,
    MonthlyUsageLedger,
    UsageLedgerError,
    UsageReviewRequired,
)
from companion.memory.errors import MemoryServiceError
from companion.privacy.paired_snippets import ActiveSnippetReadError, read_active_snippet_snapshot
from companion.runtime.private_paths import (
    check_private_directory,
    ensure_private_directory,
    reject_link_ancestors,
)
from companion.runtime.share_contextual_calibration import (
    CONTEXTUAL_QUESTIONS,
    ContextualQuestion,
    ContextualScene,
    context_key,
    contextual_support,
    current_context,
    evidence_pairs,
    near_duplicate,
    response_actions,
)
from companion.runtime.share_facts import confirm_fact
from companion.runtime.share_habit_calibration import (
    HABIT_SCENES,
    HabitObservation,
    HabitScene,
    casual_share_context,
    habit_question,
    habit_support,
    position_term,
    read_habit_observations,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from companion.dialogue.provider import DialogueProvider
    from companion.privacy.paired_snippets import PairedSnippet
    from companion.runtime.share_facts import ShareFacts

_OS_NAME = os.name
_MAX_RULES = 20
_JOKE = re.compile(r"「([^」]{2,24})」|“([^”]{2,24})”")
_FACT = re.compile(
    r"(?:今天|明天|周末|这周|下周)(?:我|我们)?"
    r"(?:要带|要买|要取|得带|记得带)[^，,；;。！!？?]{1,70}[。！!]?"
)
_CONDITIONS = {
    "followup": "对方分享消息，判断是否继续追问时",
    "closure": "对方只是确认或话题已经说完时",
}

_WordingScene = Literal[
    "bedtime", "acknowledgment", "greeting", "nudge", "followup", "thanks", "apology",
    "refusal", "closing",
]


@dataclass(frozen=True)
class _WordingCue:
    label: str
    common: str
    context: re.Pattern[str]
    action: re.Pattern[str]


def _wording_cue(label: str, common: str, context: str, action: str) -> _WordingCue:
    # Match the whole reply, allowing short particles but no arbitrary names or clauses.
    action_with_particles = rf"(?:{action})[啊呀啦喽哇哦嘛呢吧呗哈诶]{{0,2}}"
    return _WordingCue(label, common, re.compile(context), re.compile(action_with_particles))


_WORDING_SCENES: dict[_WordingScene, _WordingCue] = {
    "bedtime": _wording_cue(
        "睡前道别", "晚安", r"睡觉|去睡|先睡|要睡|晚安", r"晚安|安安|好梦|做个好梦",
    ),
    "acknowledgment": _wording_cue(
        "简短确认收到", "好的", r"定了|发给|发你|发来|收到|就这样|确认|已经发",
        r"好[哒嘞的]?|嗯嗯|收到|明白|了解|知道了",
    ),
    "greeting": _wording_cue(
        "见面招呼", "你好", r"^你好|^哈喽|^嗨|打个招呼|刚上线|又见面|早上好|^早安",
        r"你好|你们好|好久不见|哈[喽啰]|嗨|嘿",
    ),
    "nudge": _wording_cue(
        "等回应时催一下", "请回我一下", r"晚点回|再回|等我.*回|还没回复|有空.*回",
        r"(?:劳驾|麻烦|快)?(?:回(?:我|个声|一下|句话|个话|个消息)|吱(?:一)?声|冒个泡)",
    ),
    "followup": _wording_cue(
        "听到消息后追问", "后来怎么样", r"跟你说|后来|还没说完|提到|发生了|有个消息|进展",
        r"(?:那)?(?:后来|然后|接着)(?:(?:怎么|咋|怎样|啥)(?:样|了|回事)?|呢)?",
    ),
    "thanks": _wording_cue(
        "收到帮助后感谢", "谢谢", r"(?:帮|替)你|给你(?:拿到|解决|搞定|找好)|给你弄好",
        r"(?:真|太)?(?:谢谢(?:你)?|谢你|多谢|感谢(?:你)?|辛苦(?:你)?了)",
    ),
    "apology": _wording_cue(
        "失误后道歉", "对不起", r"你.*(?:迟到|弄错|忘了|耽误|误会)|等你好久",
        r"(?:真|实在|有点|是我)?(?:抱歉|对不起|不好意思|我错了)",
    ),
    "refusal": _wording_cue(
        "谢绝邀请", "这次不参加", r"要不要|邀请你|一起(?:去|来|玩|参加)|约你",
        r"(?:我)?(?:这次|今天|先)?(?:不去(?:了)?|不参加(?:了)?|下次再(?:去|约))",
    ),
    "closing": _wording_cue(
        "日常聊天收尾", "先聊到这里", r"先聊到|聊到这|先忙|下线|有事先|回头聊|改天聊",
        r"(?:我)?(?:先(?:撤|闪|走|下线|去忙)(?:了)?|下次聊|回头聊|改天聊|拜拜)",
    ),
}
MAX_DYNAMIC_QUESTIONS = 20
_STANDARD_WORDING = {cue.common for cue in _WORDING_SCENES.values()} | {
    "好", "收到", "明白", "了解", "知道了",
}
_StyleScene = Literal[
    "changed_plan", "shared_update", "personal_experience", "settled_plan", "leaving",
    "bedtime_close", "clarify_shared_detail",
]
_FOLLOWUP_SCENES: dict[_StyleScene, re.Pattern[str]] = {
    "changed_plan": re.compile(r"提议|改了计划|计划.{0,10}(?:改|变)|临时改|换时间"),
    "shared_update": re.compile(r"进展|跟你说件事|新消息|分享|刚发现|结果出来"),
    "personal_experience": re.compile(r"今天.{0,12}(?:遇到|经历|第一次)|刚才.{0,12}(?:碰到|遇到)"),
}
_CLOSURE_SCENES: dict[_StyleScene, re.Pattern[str]] = {
    "settled_plan": re.compile(r"就这样定|已定|定下|定了|说好了|就这么办|到时候见"),
    "leaving": re.compile(r"先聊到|聊到这|先忙|下线|回头聊|改天聊|有事先"),
    "bedtime_close": _WORDING_SCENES["bedtime"].context,
}
_ASK_DETAILS = re.compile(r"怎么|什么|哪[个里天]|谁|然后呢|咋|为什么|有多")
_GENERIC_REFERENCE = re.compile(r"^(?:我们|你们|他们|我|你|他|她|今天|昨天|明天|刚才|现在|之前)+")
_DETAIL_SPAN = re.compile(r"[\u4e00-\u9fff]{4,}")
_CLOSE_REPLY = re.compile(
    r"好[的哒呀啦嘞哦]?|行[呀啊吧]?|嗯+|收到[哇啦]?|明白[啦了]?|晚安.{0,2}|"
    r"安安|好梦.{0,2}|拜拜|回头聊|下次聊|先[撤走]|我先.{0,2}睡",
)

_WORDING_YES = "会"
_WORDING_NO = "不采用"


def _printable(value: str) -> str:
    if not value.strip() or not value.isprintable():
        raise ValueError("expected printable text")
    return value


Answer = Annotated[str, Field(min_length=1, max_length=160), AfterValidator(_printable)]
Term = Annotated[str, Field(min_length=2, max_length=24), AfterValidator(_printable)]


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["followup", "closure"]
    answer: Answer
    scenario: Answer | None = None
    question: Answer | None = None
    scene: _StyleScene | None = None


class Joke(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["joke"] = "joke"
    term: Term
    meaning: Answer
    permission: Literal["allowed", "understand_only"]


class Wording(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["wording"] = "wording"
    scene: _WordingScene
    term: Term
    answer: Answer


class ContextualRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["contextual"] = "contextual"
    scene: ContextualScene | HabitScene
    answer: Answer
    term: Term | None = None

    @model_validator(mode="after")
    def check_position_term(self) -> ContextualRule:
        if self.scene == "catchphrase_position":
            if self.term is None or not position_term(self.term):
                raise ValueError("invalid catchphrase")
        elif self.term is not None:
            raise ValueError("unexpected contextual term")
        return self


class Expression(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["expression"] = "expression"
    term: Term
    meaning: Answer


PreferenceKind = Literal["playful_reframe", "mixed_topics", "message_order", "wording", "other"]


class Preference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["preference"] = "preference"
    category: PreferenceKind
    condition: Answer
    answer: Answer


Addition = Rule | Joke | Wording | ContextualRule | Expression | Preference


class Additions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    owner: str
    entries: Annotated[
        list[Annotated[Addition, Field(discriminator="kind")]], Field(max_length=_MAX_RULES)
    ]


QuestionText = Annotated[str, Field(min_length=1, max_length=40), AfterValidator(_printable)]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: QuestionText
    options: Annotated[list[QuestionText], Field(max_length=2)]


class HabitQuestion(Question):
    options: Annotated[list[QuestionText], Field(max_length=3)]


Questions = Annotated[list[Question], Field(min_length=1, max_length=4)]
_QUESTIONS = TypeAdapter(Questions)


class QuestionAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    uncertainty: Answer
    questions: Questions


class DynamicSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(pattern=r"^c[1-9][0-9]*$", max_length=32)
    question: QuestionText | None = None
    options: Annotated[list[QuestionText], Field(max_length=2)] | None = None


class DynamicQuestions(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    questions: Annotated[list[DynamicSelection], Field(max_length=MAX_DYNAMIC_QUESTIONS)]
    uncertainty: Answer | None = None


@dataclass(frozen=True)
class Candidate:
    kind: Literal[
        "followup", "closure", "joke", "fact", "wording", "contextual", "expression", "preference",
    ]
    context: str
    reply: str
    term: str = ""
    scene: _WordingScene | None = None
    evidence: int = 0
    contextual_scene: ContextualScene | HabitScene | None = None
    question_scene: _StyleScene | None = None
    ordinary: tuple[str, ...] | None = None
    uncertainty: str | None = None
    history: tuple[tuple[str, str], ...] | None = None
    preference: PreferenceKind | None = None
    condition: str | None = None


def _web_reply_scene(
    partner: list[str], owner: list[str],
) -> tuple[Literal["followup", "closure"], _StyleScene, str] | None:
    # A follow-up needs a disclosure or update, and a close needs an actual closing cue.
    for kind, scenes in (("followup", _FOLLOWUP_SCENES), ("closure", _CLOSURE_SCENES)):
        context = current_context(
            partner, lambda line, cues=scenes: any(cue.search(line) for cue in cues.values()),
        )
        if context.endswith(("?", "？")):
            continue
        matched = [scene for scene, cue in scenes.items() if cue.search(context)]
        if len(matched) != 1:
            continue
        if kind == "followup" and any(
            line.endswith(("?", "？")) and _ASK_DETAILS.search(line) for line in owner
        ):
            return "followup", matched[0], context
        reply = "，".join(response_actions(owner))
        if kind == "closure":
            local = {"bedtime_close": "bedtime", "leaving": "closing"}.get(matched[0])
            if _CLOSE_REPLY.fullmatch(reply) or (
                local is not None and _WORDING_SCENES[local].action.fullmatch(reply)
            ):
                return "closure", matched[0], context
    # A concrete echoed detail can ground a question without relying on a topic keyword.
    current = partner[-1].strip()
    if current.endswith(("?", "？")):
        return None
    for line in owner:
        if not line.endswith(("?", "？")) or not _ASK_DETAILS.search(line):
            continue
        head = _ASK_DETAILS.split(line, maxsplit=1)[0]
        for span in _DETAIL_SPAN.findall(_GENERIC_REFERENCE.sub("", head)):
            if any(span[i:i + 4] in current for i in range(len(span) - 3)):
                return "followup", "clarify_shared_detail", current
    return None


def analyse_library(
    library: Path, *, include_wording: bool = False,
) -> tuple[list[Candidate], dict]:
    pairs, revision = read_active_snippet_snapshot(library, library.parent / "deleted_ids.json")
    observations = read_habit_observations(library, revision) if include_wording else []
    return analyse_snippets(pairs or [], include_wording=include_wording, observations=observations)


def analyse_snippets(
    pairs: Sequence[PairedSnippet], *, include_wording: bool,
    observations: Sequence[HabitObservation] = (),
) -> tuple[list[Candidate], dict]:
    candidates: dict[str, Candidate] = {}
    wording: dict[tuple[_WordingScene, str], dict[int, tuple[str, str]]] = {}
    web_styles: dict[tuple[str, _StyleScene], dict[int, Candidate]] = {}
    events = (
        {pair.snippet_id: group for group, pair in evidence_pairs(pairs)}
        if include_wording else {}
    )
    lengths = Counter({"short": 0, "medium": 0, "long": 0})
    bursts = Counter({"one": 0, "two": 0, "three_or_more": 0})
    matches = Counter({"followup": 0, "closure": 0, "joke": 0, "fact": 0})
    for pair in reversed(pairs):
        snippet = pair.as_style_snippet()
        if (
            snippet is None or pair.privacy_flags
            or (include_wording and pair.snippet_id not in events)
        ):
            continue
        context, reply = snippet.partner_turns[-1], snippet.owner_reply[-1]
        if not context.isprintable() or not reply.isprintable():
            continue
        length = sum(len(line) for line in snippet.owner_reply)
        lengths["short" if length <= 5 else "medium" if length <= 20 else "long"] += 1
        bursts[("one", "two", "three_or_more")[len(snippet.owner_reply) - 1]] += 1
        if include_wording:
            wording_context = current_context(
                snippet.partner_turns,
                lambda line: any(cue.context.search(line) for cue in _WORDING_SCENES.values()),
            )
            for term in response_actions(snippet.owner_reply):
                term = term.rstrip("～~…")
                if not 2 <= len(term) <= 10 or term in _STANDARD_WORDING:
                    continue
                scenes = [
                    scene for scene, cue in _WORDING_SCENES.items()
                    if cue.context.search(wording_context) and cue.action.fullmatch(term)
                ]
                if len(scenes) == 1:
                    sources = wording.setdefault((scenes[0], term), {})
                    sources.setdefault(events[pair.snippet_id], (wording_context, term))
        quoted = _JOKE.search(context)
        if quoted and any(cue in context for cue in ("哈哈", "玩笑", "玩梗")):
            item = Candidate("joke", context, reply, quoted[1] or quoted[2])
        elif _FACT.fullmatch(context):
            item = Candidate("fact", context, reply)
        elif include_wording:
            discovered = _web_reply_scene(snippet.partner_turns, snippet.owner_reply)
            if discovered is not None:
                kind, scene, relevant = discovered
                bucket = web_styles.setdefault((kind, scene), {})
                bucket.setdefault(events[pair.snippet_id], Candidate(
                    kind, relevant, reply, question_scene=scene,
                ))
            continue
        elif reply.endswith(("?", "？")) and not context.endswith(("?", "？")):
            item = Candidate("followup", context, reply)
        elif len(reply) <= 4 and not context.rstrip("。！!").endswith(("?", "？")):
            item = Candidate("closure", context, reply)
        else:
            continue
        matches[item.kind] += 1
        candidates.setdefault(item.kind, item)
    selected = [candidates[kind] for kind in (*_CONDITIONS, "joke", "fact") if kind in candidates]
    if include_wording:
        discovered = []
        for bucket in web_styles.values():
            seen: list[str] = []
            for candidate in bucket.values():
                normalized = context_key(candidate.context)
                if not near_duplicate(normalized, seen):
                    seen.append(normalized)
            candidate = next(iter(bucket.values()))
            discovered.append(replace(candidate, evidence=len(seen)))
            matches[candidate.kind] += len(seen)
        selected = (
            [c for kind in _CONDITIONS for c in discovered if c.kind == kind] + selected
        )
    ranked_wording = []
    for (scene, term), sources in wording.items():
        seen = []
        for context, _ in sources.values():
            normalized = context_key(context)
            if not near_duplicate(normalized, seen):
                seen.append(normalized)
        count = len(seen)
        if count >= 2:
            context, reply = next(iter(sources.values()))
            ranked_wording.append(Candidate("wording", context, reply, term, scene, count))
    ranked_wording.sort(key=lambda item: (-item.evidence, item.term, item.scene))
    first_per_scene: dict[_WordingScene | None, Candidate] = {}
    for item in ranked_wording:
        first_per_scene.setdefault(item.scene, item)
    preferred = list(first_per_scene.values())
    preferred.extend(item for item in ranked_wording if item != first_per_scene[item.scene])
    selected.extend(preferred)
    if include_wording:
        for scene, count in contextual_support(pairs).items():
            example = CONTEXTUAL_QUESTIONS[scene].example
            selected.append(Candidate(
                "contextual", example, "", evidence=count, contextual_scene=scene,
            ))
        habits = habit_support(pairs, observations)
        if any(scene == "casual_share_followup" for scene, _, _ in habits):
            # The narrower ordinary-share question supersedes the older broad update follow-up.
            selected = [
                candidate for candidate in selected
                if candidate.kind != "followup"
                or candidate.question_scene not in {"shared_update", "clarify_shared_detail"}
                or not casual_share_context(candidate.context)
            ]
        selected.extend(_habit_candidates(habits))
    signals = {
        "pairs": lengths.total(),
        "reply_length": dict(lengths),
        "reply_bursts": dict(bursts),
        "candidate_signals": dict(matches),
    }
    return selected, signals


def _habit_candidates(habits: Sequence[tuple[HabitScene, str, int]]) -> list[Candidate]:
    return [
        Candidate(
            "contextual", habit_question(scene, term).example, "",
            term=term, evidence=count, contextual_scene=scene,
        )
        for scene, term, count in habits
    ]


def habit_candidates(
    pairs: Sequence[PairedSnippet], observations: Sequence[HabitObservation],
) -> list[Candidate]:
    return _habit_candidates(habit_support(pairs, observations))


def find_candidates(library: Path) -> list[Candidate]:
    return analyse_library(library)[0]


def _key(entry: Addition) -> tuple[str, ...]:
    if isinstance(entry, Preference):
        return entry.kind, entry.category, context_key(entry.condition).casefold()
    if isinstance(entry, ContextualRule):
        return entry.kind, entry.scene, entry.term or ""
    if isinstance(entry, Wording):
        return entry.kind, entry.scene, entry.term
    if isinstance(entry, Rule) and entry.scene is not None:
        return entry.kind, entry.scene
    return entry.kind, entry.term if isinstance(entry, (Joke, Expression)) else ""


class ShareCalibration:
    def __init__(self, root: Path, user_id: str, *, style_version: str = "share-v1"):
        name = "style.json"
        if style_version.startswith("share-v2-"):
            identity = hashlib.sha256(style_version.encode()).hexdigest()
            name = f"style-{identity}.json"
        self._path = root / "dialogue" / "calibration" / name
        self._user_id = user_id
        self._files = None
        if _OS_NAME == "nt":
            from companion.memory.windows_storage import WindowsPrivateFiles

            self._files = WindowsPrivateFiles()
        self._entries = self._read()

    def _read(self) -> list[Addition]:
        path = self._path
        reject_link_ancestors(path)
        if self._files is not None:
            try:
                self._files.check(path.parent, directory=True, memory_directory=True)
                with self._files.read_config(path) as stream:
                    payload = stream.read(20_001)
            except FileNotFoundError:
                return []
        else:
            try:
                check_private_directory(path.parent)
                with open(
                    path, encoding="utf-8",
                    opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK),
                ) as stream:
                    info = os.fstat(stream.fileno())
                    if (
                        not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600
                    ):
                        raise ValueError("unsafe calibration file")
                    payload = stream.read(20_001)
            except FileNotFoundError:
                return []
        if len(payload) > 20_000:
            raise ValueError("calibration file too large")
        saved = Additions.model_validate_json(payload)
        if saved.owner != self._user_id:
            raise ValueError("calibration account mismatch")
        return saved.entries

    def save(self, entry: Addition) -> None:
        directory = self._path.parent
        reject_link_ancestors(self._path)
        if self._files is not None:
            self._files.create_directory(directory)
            self._files.check(directory, directory=True, memory_directory=True)
        else:
            ensure_private_directory(directory)
        key = _key(entry)
        entries = [item for item in self._entries if _key(item) != key]
        entries = [*entries, entry][-_MAX_RULES:]
        payload = Additions(owner=self._user_id, entries=entries).model_dump_json(exclude_none=True)
        descriptor, name = tempfile.mkstemp(dir=directory, prefix=".style-")
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                if self._files is not None:
                    self._files.check(temporary)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self._path)
        finally:
            temporary.unlink(missing_ok=True)
        self._entries = entries

    def guidance(self, user_id: str) -> tuple[str, tuple[SharedTerm, ...]]:
        if user_id != self._user_id:
            return "", ()
        lines, terms = [], []
        for entry in self._entries:
            if isinstance(entry, Wording):
                cue = _WORDING_SCENES[entry.scene]
                lines.append(
                    f"- 仅在「{cue.label}」时参考「{entry.term}」表示「{cue.common}」的用法。"
                    f"用户确认：「{entry.answer}」。"
                )
            elif isinstance(entry, ContextualRule):
                condition = local_contextual_question(entry.scene, entry.term or "").condition
                lines.append(f"- 仅在「{condition}」时参考。用户确认的做法是「{entry.answer}」。")
            elif isinstance(entry, Preference):
                lines.append(
                    f"- 仅在「{entry.condition}」时参考。用户确认的做法是「{entry.answer}」。"
                )
            elif isinstance(entry, Rule):
                lines.append(f"- {style_rule_text(entry)}")
            else:
                terms.append(SharedTerm(
                    term=entry.term, meaning=entry.meaning, occasion="", speaker="partner",
                    addressee="owner",
                    permission=entry.permission if isinstance(entry, Joke) else "understand_only",
                ))
        return "\n".join(lines), tuple(terms)

    def run(
        self,
        library: Path,
        provider_factory: Callable[[], DialogueProvider],
        ledger: MonthlyUsageLedger,
        facts: ShareFacts,
    ) -> None:
        try:
            candidates = find_candidates(library)
            if not candidates:
                print("没有发现适合本轮校准的片段。")
                return
            print(
                f"发现 {len(candidates)} 项可校准内容。出题会调用已配置的模型，可能计费，"
                "只发送候选类型和长度分类。确认保存的内容可能随正常聊天提示发送给该模型。"
            )
            if input("输入「出题」继续，其他输入取消：").strip() != "出题":
                print("已取消。")
                return
            questions, _ = generate_questions(candidates, provider_factory(), ledger)
        except (ActiveSnippetReadError, ProviderError, UsageLedgerError, ValueError) as error:
            print(question_failure_message(error))
            return
        except (EOFError, KeyboardInterrupt):
            print("已取消。")
            return

        for candidate, question in zip(candidates, questions, strict=True):
            try:
                self._ask(candidate, question, facts)
            except (EOFError, KeyboardInterrupt):
                print("剩余题目已取消。")
                return
            except (OSError, ValueError, MemoryServiceError):
                print("这题未能保存。")

    def _ask(
        self, candidate: Candidate, question: Question, facts: ShareFacts,
    ) -> None:
        print(f"本机对照片段\n对方：{candidate.context}\n回复：{candidate.reply}")
        print(question.question)
        if candidate.kind == "fact":
            _, command = confirm_fact("记住这件事：" + candidate.context, self._user_id, facts)
            if command is not None:
                facts.confirm_durable(command)
            return

        for number, option in enumerate(question.options, 1):
            print(f"{number} {option}")
        choice = input("1 或 2 选择，f 自填，? 不确定，s 跳过：").strip().lower()
        if choice == "f":
            answer = input("输入你的回答：")
        elif choice in ("1", "2"):
            answer = question.options[int(choice) - 1]
        else:
            print("没有保存本题。")
            return
        if candidate.kind == "joke":
            print("使用边界  1 仅用于理解  2 可以接  ? 不确定  s 跳过")
            boundary = input("选择使用边界：").strip()
            if boundary not in ("1", "2"):
                print("没有保存本题。")
                return
            entry = prepare_style_answer(
                candidate, question, answer, "understand_only" if boundary == "1" else "allowed",
            )
            preview = f"{candidate.term}的含义为「{answer}」，" + (
                "仅用于理解" if boundary == "1" else "可以接"
            )
        else:
            entry = prepare_style_answer(candidate, question, answer)
            preview = style_rule_text(entry)
        print(preview)
        if input("输入「确认」保存，其他输入跳过：").strip() != "确认":
            print("没有保存本题。")
            return
        self.save(entry)
        print("已保存本题。")


def style_rule_text(entry: Rule) -> str:
    if entry.scenario is None or entry.question is None:
        return f"{_CONDITIONS[entry.kind]}，用户选择「{entry.answer}」。"
    return (
        f"仅在与「{entry.scenario}」相似的场景参考。"
        f"对于「{entry.question}」，用户确认的做法是「{entry.answer}」。"
    )


def prepare_style_answer(
    candidate: Candidate,
    question: Question,
    answer: str,
    permission: Literal["understand_only", "allowed"] | None = None,
) -> Addition:
    if candidate.kind == "preference" and permission is None:
        if (
            candidate.preference is None or candidate.condition is None
            or answer.strip(" ：:，。") in {"看情况", "不确定", "跳过", "不采用"}
        ):
            raise ValueError("preference needs a confirmed answer")
        return Preference(
            category=candidate.preference, condition=candidate.condition, answer=answer,
        )
    if candidate.kind == "expression" and permission is None:
        return Expression(term=candidate.term, meaning=answer)
    if candidate.contextual_scene is not None and permission is None:
        scene = candidate.contextual_scene
        if scene in HABIT_SCENES and answer.strip(" ：:，。") in {"看情况", "不确定", "跳过"}:
            raise ValueError("habit needs a confirmed answer")
        return ContextualRule(scene=scene, answer=answer, term=candidate.term or None)
    if candidate.kind == "wording" and candidate.scene is not None and permission is None:
        return Wording(scene=candidate.scene, term=candidate.term, answer=answer)
    if candidate.kind == "joke" and permission is not None:
        return Joke(term=candidate.term, meaning=answer, permission=permission)
    if candidate.kind in _CONDITIONS and permission is None:
        return Rule(
            kind=candidate.kind, answer=answer, scenario=candidate.context,
            question=question.question, scene=candidate.question_scene,
        )
    raise ValueError("invalid style confirmation")


def generate_questions(
    candidates: list[Candidate], provider: DialogueProvider, ledger: MonthlyUsageLedger,
    *, signals: dict | None = None,
) -> tuple[list[Question], str | None]:
    features = [
        {"kind": item.kind, "context": "short" if len(item.context) <= 16 else "long",
         "reply": "short" if len(item.reply) <= 4 else "long"}
        for item in candidates
    ]
    schema = "只输出 JSON 数组。"
    if signals is not None:
        schema = (
            "只输出 JSON 对象，包含 uncertainty（至多 160 字）与 questions（数组）。"
            "先比较匿名统计中的回复长度、连发和行为线索分布。在 uncertainty 写明一个"
            "仍需人工判断的触发条件，再按候选顺序提出针对性问题。"
            "short 为一轮至多 5 字，medium 为 6 至 20 字，long 为更多字。"
            "候选次数来自互斥的规则信号，仅用于提问。"
        )
    instructions = schema + (
        "数组按输入候选顺序每项输出 question 和 options 两个字段。"
        "材料是本地匿名分类，用户会在本机查看实际片段。"
        "followup 问何时追问，closure 问短回还是收尾，joke 问占位词在当前场景中的含义。"
        "这三类各给两个简短、均合理、无需特定事实的备选回答，不编造事件或梗原词。"
        "fact 只问是否需要确认并记住本机显示的事项，options 必须为空数组，不猜测事实。"
        "问题与选项各不超过 40 字。"
    )
    messages = (
        PromptMessage(role="system", content=instructions),
        PromptMessage(role="user", content=json.dumps(
            features if signals is None else {"signals": signals, "candidates": features},
        )),
    )
    text = _request_question_json(messages, provider, ledger)
    if signals is None:
        questions = _QUESTIONS.validate_json(text)
        uncertainty = None
    else:
        analysis = QuestionAnalysis.model_validate_json(text)
        questions, uncertainty = analysis.questions, analysis.uncertainty
    if len(questions) != len(candidates) or any(
        len(question.options) != (0 if item.kind == "fact" else 2)
        or len(set(question.options)) != len(question.options)
        for item, question in zip(candidates, questions, strict=True)
    ):
        raise ValueError("question batch does not match candidates")
    return questions, uncertainty


def anonymous_candidates(candidates: list[Candidate], signals: dict) -> list[dict]:
    return [
        {
            "id": f"c{index}", "kind": item.kind,
            "scene": (
                item.contextual_scene or item.scene or item.question_scene
                or item.preference or item.kind
            ),
            "evidence": item.evidence or signals["candidate_signals"][item.kind],
        }
        for index, item in enumerate(candidates, 1)
    ]


def generate_dynamic_questions(
    candidates: list[Candidate], provider: DialogueProvider, ledger: MonthlyUsageLedger,
    *, signals: dict,
) -> tuple[list[Candidate], list[Question], str | None]:
    pool = {f"c{index}": item for index, item in enumerate(candidates, 1)}
    features = anonymous_candidates(candidates, signals)
    instructions = (
        '只输出 JSON 对象 {"questions": [...]}。依据匿名场景、证据计数和回复统计，'
        f"按回答的信息价值排序，最多选择 {MAX_DYNAMIC_QUESTIONS} 个不同候选，可给空数组。"
        "只问有证据且用户作答能消除重要不确定性的问题。已由证据确定、证据不足、"
        "价值低、语义重复或用途重叠的候选请跳过，保留最有价值的一项。"
        "候选较多时先比较整池。证据相近时优先覆盖不同场景。"
        "可选 uncertainty 概括有待确认的触发条件（至多 160 字）。"
        "wording 和 contextual 仅返回 id，题文和选项由本机提供。"
        "其余各返回 id、question、options。"
        "followup 问何时追问，closure 问何时收尾，joke 问占位词含义，各给两个不同的通用选项。"
        "fact 只问是否需确认本机所示事项，options 为空。"
        "问题和选项各限 40 字，不要猜测用户信息、具体事件或原词。"
    )
    messages = (
        PromptMessage(role="system", content=instructions),
        PromptMessage(
            role="user", content=json.dumps({"signals": signals, "candidates": features}),
        ),
    )
    text = _request_question_json(messages, provider, ledger, max_chars=7_000)
    analysis = DynamicQuestions.model_validate_json(text)
    selection = analysis.questions
    ids = [item.id for item in selection]
    if len(set(ids)) != len(ids) or not all(identifier in pool for identifier in ids):
        raise ValueError("invalid candidate selection")
    chosen = [pool[identifier] for identifier in ids]
    return chosen, [
        resolve_dynamic_question(candidate, item)
        for candidate, item in zip(chosen, selection, strict=True)
    ], analysis.uncertainty


def local_contextual_question(
    scene: ContextualScene | HabitScene, term: str = "",
) -> ContextualQuestion:
    if scene in CONTEXTUAL_QUESTIONS:
        return CONTEXTUAL_QUESTIONS[scene]
    return habit_question(scene, term)


def resolve_dynamic_question(candidate: Candidate, item: DynamicSelection) -> Question:
    if candidate.kind in {"wording", "contextual"} and item.model_fields_set != {"id"}:
        raise ValueError("local question must be rendered locally")
    if candidate.contextual_scene is not None:
        local = local_contextual_question(candidate.contextual_scene, candidate.term)
        question_type = HabitQuestion if candidate.contextual_scene in HABIT_SCENES else Question
        return question_type(question=local.question, options=list(local.options))
    if candidate.scene is not None:
        cue = _WORDING_SCENES[candidate.scene]
        return Question(
            question=f"在{cue.label}时，会用『{candidate.term}』表示『{cue.common}』吗？",
            options=[_WORDING_YES, _WORDING_NO],
        )
    options = item.options
    if (
        item.question is None or options is None
        or len(options) != (0 if candidate.kind == "fact" else 2)
        or len(set(options)) != len(options)
    ):
        raise ValueError("question does not match candidate")
    return Question(question=item.question, options=options)


def _request_question_json(
    messages: tuple[PromptMessage, ...], provider: DialogueProvider, ledger: MonthlyUsageLedger,
    *, max_chars: int = 3_000,
) -> str:
    now = datetime.now(UTC)
    reservation, = ledger.reserve(1, now)
    result = None
    unbilled = False
    try:
        result = provider.complete(messages)
    except ProviderError as error:
        unbilled = provider_failure_unbilled(error)
        raise
    finally:
        if unbilled:
            ledger.cancel_unused(reservation, now)
        else:
            ledger.settle(reservation, result.usage if result else None, now)
    if len(result.text) > max_chars:
        raise ValueError("question batch too large")
    text = result.text.strip()
    fenced = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced[1]
    return text


def question_failure_message(error: Exception) -> str:
    if isinstance(error, (BudgetExceeded, UsageReviewRequired)):
        return "校准题未能生成：预算不足或用量待确认，请检查预算。"
    if isinstance(error, UsageLedgerError):
        return "校准题未能生成：无法核对本机用量，请检查数据目录。"
    if isinstance(error, ActiveSnippetReadError):
        return "校准题未能生成：无法读取本机片段，请检查设置。"
    if isinstance(error, OpenAIProviderUnavailable):
        if error.kind in {ProviderUnavailableKind.HTTP_401_UNAUTHORIZED,
                          ProviderUnavailableKind.HTTP_403_FORBIDDEN}:
            return "校准题未能生成：模型认证或权限失败，请检查 API Key 和模型权限。"
        if error.kind in {ProviderUnavailableKind.HTTP_400_BAD_REQUEST,
                          ProviderUnavailableKind.HTTP_404_NOT_FOUND}:
            return "校准题未能生成：模型或接口不匹配，请核对服务地址和模型名。"
        if error.kind is ProviderUnavailableKind.HTTP_429_RATE_LIMITED:
            return "校准题未能生成：模型请求受限，请检查服务商额度或稍后重试。"
    if isinstance(error, (ValueError, InvalidProviderResponse)):
        return "校准题未能生成：模型返回格式不符合要求，可稍后重试或更换模型。"
    return "校准题未能生成：模型连接失败或超时，请检查服务地址、网络后重试。"
