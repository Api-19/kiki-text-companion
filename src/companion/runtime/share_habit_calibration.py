# ruff: noqa: RUF001
"""Evidence gates for three narrowly scoped share calibration habits."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from companion.privacy.redaction import redact_text
from companion.runtime.private_paths import reject_link_ancestors
from companion.runtime.share_contextual_calibration import (
    ContextualQuestion,
    context_key,
    evidence_pairs,
    near_duplicate,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from companion.privacy.paired_snippets import PairedSnippet

HabitScene = Literal["catchphrase_position", "emoji_continue", "casual_share_followup"]
Branch = Literal["lead", "tail", "standalone", "continue", "other", "followup", "brief"]
HABIT_SCENES = frozenset({"catchphrase_position", "emoji_continue", "casual_share_followup"})

_EVALUATION = re.compile(r"还挺|挺(?:好|方便|顺手|牢|结实)|真(?:好|方便|顺手)")
_AGREEMENT = re.compile(r"(?:这个|这|我)?(?:也觉得|同意|确实|是挺|我也)|还挺")
_TERM = re.compile(r"[\u3400-\u9fff]{2,8}")
_CLAUSES = re.compile(r"[，,。！!；;：:]")
_LOCAL_MARKER = frozenset({
    "讲真", "说真的", "老实说", "说实话", "实话实说", "有一说一", "可不是嘛", "不瞒你说",
})
_ORDINARY = frozenset({"哈哈", "嗯嗯", "哦哦", "对啊", "是啊", "对对", "确实", "还好", "就是"})
_EMOJI = frozenset({
    "😂", "🤣", "😆", "😄", "😅", "😊", "🙂", "👍", "❤️", "❤", "[笑哭]", "[捂脸]", "[憨笑]",
})
_BLOCKED = re.compile(r"\[[^\[\]]{1,20}\]|https?://")
_NEEDS_REPLY = re.compile(
    r"[?？]|吗(?:$|[。！!])|能不能|可不可以|怎么办|帮我|帮忙|请问|"
    r"几点|哪儿见|在哪里见|要不要|约好|见面时间|等你回|等你答|"
    r"记得|别忘了|安排|麻烦你|需要你|求助",
)
_OPEN = re.compile(r"还没说完|还有个细节|还有一点|还有件小事")
_CONTINUATION = re.compile(r"^(?:还有|而且|结果|后来|它还|那只还)")
_SWITCH = re.compile(r"^(?:换个话题|说起来|对了|先不说这个|另外)")
_SHARE = re.compile(r"刚才|今天|刚刚|路边|路上|公园|窗台")
_SEE = re.compile(r"看见|看到|听到|听见|遇到|瞧见|碰见")
_DETAIL = re.compile(r"后来|然后|接着|几[个片只次]|什么|怎么|哪儿|哪里|多久|多少")
_BRIEF = re.compile(
    r"(?:哈+[，,。！! ]*)?"
    r"(?:有意思|还挺(?:逗|好笑|有意思|可爱|特别)的?|挺有意思|好可爱|真好玩)[。！!～~]*",
)
_FILLER = re.compile(r"(?:哈+|嗯+|哦+|嘿+|诶+|哎+)[。！!～~]*")
_RHETORICAL = re.compile(r"不是吧|怎么可能|谁知道|这还用问|是不是|对不对|真的假的")
_SHARE_DETAIL_VERBS = re.compile(r"叼|衔|飞|跑|转|钻|拿|爬|做|挂|跳|唱|抢")


class HabitObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    snippet_id: Annotated[str, Field(min_length=1, max_length=128)]
    scene: HabitScene
    branch: Branch
    term: Annotated[str, Field(max_length=8)] = ""


class HabitEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    observations: list[HabitObservation]


def read_habit_observations(library: Path, revision: str) -> list[HabitObservation]:
    path = library.with_name("habit-evidence.json")
    try:
        reject_link_ancestors(path)
        if not path.is_file():
            return []
        with path.open("rb") as stream:
            data = stream.read(128_001)
        if len(data) > 128_000:
            return []
        evidence = HabitEvidence.model_validate_json(data)
    except (OSError, ValueError):
        return []
    return evidence.observations if evidence.revision == revision else []


def habit_question(scene: HabitScene, term: str = "") -> ContextualQuestion:
    if scene == "catchphrase_position":
        return ContextualQuestion(
            f"对方作轻松评价，你想同意且确实要用「{term}」",
            f"朋友说画笔挺好用。你同意，想用「{term}」",
            f"你通常把「{term}」放在哪？",
            ("放在句首", "放在句尾", "单独发一条"),
        )
    if scene == "emoji_continue":
        return ContextualQuestion(
            "闲聊中对方只发可辨表情，原话题还有细节可补，且没有问题等答",
            "你说面包店招牌挂反了。对方只回了 😂，你还没讲完",
            "这时你会再补一句原话题吗？",
            ("再补一句原话题", "这一轮不补原话题"),
        )
    return ContextualQuestion(
        "对方轻松分享日常见闻，无求助、安排或等答的事实问题",
        "朋友说今天看见一只小狗把落叶叼回家",
        "这时你更常追问细节，还是短短接一句？",
        ("顺着分享追问细节", "简短承接"),
    )


def _usable_text(lines: Sequence[str]) -> bool:
    return all(
        line in _EMOJI or (not _BLOCKED.search(line) and not redact_text(line).labels)
        for line in lines
    )


def position_term(term: str) -> bool:
    return bool(_TERM.fullmatch(term)) and term not in _ORDINARY


def _positions(pair: PairedSnippet) -> list[tuple[Branch, str]]:
    reply = pair.owner_reply
    variants: list[tuple[Branch, str, str]] = []
    for index, message in enumerate(reply):
        clauses = [
            part.strip() for part in _CLAUSES.split(message.strip(" 。！!")) if part.strip()
        ]
        if len(clauses) == 1 and len(reply) > 1:
            rest = "，".join(line for pos, line in enumerate(reply) if pos != index)
            variants.append(("standalone", clauses[0], rest))
        elif len(clauses) > 1:
            variants.extend((
                ("lead", clauses[0], "，".join(clauses[1:])),
                ("tail", clauses[-1], "，".join(clauses[:-1])),
            ))
    return [
        (branch, term) for branch, term, rest in variants
        if position_term(term) and _AGREEMENT.search(rest)
    ]


def _emoji_shape(pair: PairedSnippet) -> bool:
    return len(pair.partner_turns) == 1 and pair.partner_turns[0].strip() in _EMOJI


def _emoji_branch(pair: PairedSnippet) -> Branch | None:
    reply = pair.owner_reply
    if all(line.strip() in _EMOJI for line in reply) or _SWITCH.match(reply[0]):
        return "other"
    return "continue" if _CONTINUATION.match(reply[0]) else None


def casual_share_context(front: str) -> bool:
    return (
        bool(_SHARE.search(front) and _SEE.search(front))
        and not _NEEDS_REPLY.search(front)
    )


def _detail_question(reply: str) -> bool:
    return bool(_DETAIL.search(reply)) and not _RHETORICAL.search(reply)


def _share_reply(pair: PairedSnippet) -> str:
    if any(not _FILLER.fullmatch(line) for line in pair.owner_reply[:-1]):
        return ""
    return pair.owner_reply[-1]


def _share_branch(pair: PairedSnippet) -> Branch | None:
    front, reply = pair.partner_turns[-1], _share_reply(pair)
    if not casual_share_context(front):
        return None
    if _BRIEF.fullmatch(reply):
        return "brief"
    linked = re.search(r"后来|然后|接着", reply) or (
        set(_SHARE_DETAIL_VERBS.findall(front)) & set(_SHARE_DETAIL_VERBS.findall(reply))
    )
    if linked and _detail_question(reply):
        return "followup"
    return None


def _observations(
    pair: PairedSnippet, cloud: Sequence[HabitObservation],
) -> set[tuple[HabitScene, Branch, str]]:
    front = pair.partner_turns
    history = pair.context_turns
    if not _usable_text((*front, *pair.owner_reply, *history)):
        return set()
    if _NEEDS_REPLY.search(" ".join(front)):
        return set()
    positions = _positions(pair)
    results: set[tuple[HabitScene, Branch, str]] = set()
    if _EVALUATION.search(front[-1]):
        results.update(
            ("catchphrase_position", branch, term) for branch, term in positions
            if term in _LOCAL_MARKER
        )
    share = _share_branch(pair)
    if share is not None:
        results.add(("casual_share_followup", share, ""))
    emoji = _emoji_shape(pair) and not _NEEDS_REPLY.search(" ".join(history))
    if (
        emoji and history and history[-1].startswith("他：") and _OPEN.search(history[-1])
        and (action := _emoji_branch(pair))
    ):
        results.add(("emoji_continue", action, ""))

    # A reviewed cloud observation supplies a semantic judgement, but local
    # evidence still controls the target direction, visible form and boundaries.
    for item in cloud:
        if item.scene == "catchphrase_position" and (item.branch, item.term) in positions:
            results.add((item.scene, item.branch, item.term))
        elif item.scene == "emoji_continue" and emoji and not item.term:
            action = _emoji_branch(pair)
            if item.branch in {"continue", "other"} and action in (None, item.branch):
                results.add((item.scene, item.branch, ""))
        elif item.scene == "casual_share_followup" and not item.term:
            reply = _share_reply(pair)
            compatible = (
                (item.branch == "brief" and _BRIEF.fullmatch(reply))
                or (item.branch == "followup" and _detail_question(reply))
            )
            if compatible and share in (None, item.branch) and not _emoji_shape(pair):
                results.add((item.scene, item.branch, ""))
    return results


def habit_support(
    pairs: Sequence[PairedSnippet], observations: Sequence[HabitObservation],
) -> list[tuple[HabitScene, str, int]]:
    cloud: dict[str, list[HabitObservation]] = defaultdict(list)
    for item in observations:
        cloud[item.snippet_id].append(item)
    groups: dict[tuple[HabitScene, str], dict[int, set[tuple[Branch, str]]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for event, pair in evidence_pairs(pairs):
        for scene, branch, term in _observations(pair, cloud[pair.snippet_id]):
            source = (*pair.context_turns, *pair.partner_turns)
            if scene == "emoji_continue" and not pair.context_turns:
                source = (*source, *pair.owner_reply)
            key = context_key(" ".join(source))
            if key:
                groups[scene, term][event].add((branch, key))
    candidates = []
    for (scene, term), events in sorted(groups.items()):
        seen: list[str] = []
        counts: Counter[Branch] = Counter()
        event_counts: Counter[Branch] = Counter()
        for found in events.values():
            if len({branch for branch, _ in found}) != 1:
                continue
            event_counts[next(iter(found))[0]] += 1
            for branch, key in sorted(found):
                if not near_duplicate(key, seen):
                    counts[branch] += 1
                    seen.append(key)
                    break
        if sum(value >= 2 for value in counts.values()) < 2:
            continue
        if (
            scene == "catchphrase_position"
            and max(event_counts.values()) * 4 >= event_counts.total() * 3
        ):
            continue
        candidates.append((scene, term, counts.total()))
    return candidates
