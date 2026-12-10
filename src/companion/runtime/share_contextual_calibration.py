# ruff: noqa: RUF001
"""Conservative evidence checks for the local contextual calibration questions."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import timedelta
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from companion.privacy.paired_snippets import PairedSnippet


ContextualScene = Literal["shared_laugh", "small_setback", "doubtful_claim", "playful_praise"]


@dataclass(frozen=True)
class ContextualQuestion:
    condition: str
    example: str
    question: str
    options: tuple[str, ...]


CONTEXTUAL_QUESTIONS: dict[ContextualScene, ContextualQuestion] = {
    "shared_laugh": ContextualQuestion(
        "轻松共笑后，双方都明白正在说的同一个梗",
        "刚才那个「云朵排队取号」的梗太好笑了。",
        "轻松共笑后，你通常怎么接？",
        ("短短附和一下", "沿着同一个梗再接一句"),
    ),
    "small_setback": ContextualQuestion(
        "对方为现实小麻烦轻度受挫，且没有明确求助",
        "我有点烦，外套拉链又夹住了。",
        "对方轻度受挫时，你通常怎么开口？",
        ("先共鸣，再视情况给建议", "先给一个可行的小办法"),
    ),
    "doubtful_claim": ContextualQuestion(
        "对方转述一个带明显疑点的说法",
        "听说每天只浇一点水，所有盆栽都能活。",
        "听到有疑点的说法，你通常怎么问？",
        ("先泛问，让对方展开", "先指出具体疑点"),
    ),
    "playful_praise": ContextualQuestion(
        "轻松的一对一短聊里，对方真诚地简短称赞你",
        "嘿嘿，你这个小书架装得真好。",
        "收到轻松的简短称赞，你通常怎么接？",
        ("直接认领或道谢", "用轻松的自嘲接住称赞"),
    ),
}

_INDEPENDENCE_GAP = timedelta(minutes=30)
_MIN_PER_BRANCH = 2
_MAX_PER_BRANCH = 8
_HELP = re.compile(r"怎么办|咋办|怎么(?:弄|办|修|做|解决)|帮我|该怎么|能不能|求助|请问|如何")
_JOKE = re.compile(r"「([^」]{3,16})」|“([^”]{3,16})”")
_LAUGH = re.compile(r"哈哈|笑死|好笑|我笑")
_SETBACK = re.compile(r"有点烦|真倒霉|有点郁闷|真折腾|气死|好烦|太烦|真麻烦")
_REFERENCE = re.compile(
    r"^(?:这下|这也|这个|这事|那句|那个|那事|它|刚才那个)[，,]?"
    r"(?:(?:真|也|还是|太|又|已经)?(?:麻烦|烦|离谱|折腾|好笑|弄好了|就这样)"
    r"(?:死了|了|吧|啊|呀)?)?[。！!？?]?$",
)
_SWITCH = re.compile(r"^(?:换个话题|说回|另外|题外话|先不说|不聊这个)")
_REACTION = re.compile(r"(?:嗯+|哦+|诶|哎|呃|啊)")
_SEPARATORS = re.compile(r"[，,。！!；;？?]+")
_HASSLE_ACTIONS = (
    (re.compile(r"缠住|打结"), {"解开", "松开", "检查"}),
    (re.compile(r"卡住|拧不开|打不开"), {"清理", "检查", "松开"}),
    (re.compile(r"漏了"), {"检查", "拧紧", "擦干"}),
    (re.compile(r"打翻|洒了|弄湿"), {"擦干", "晾干", "清理"}),
)
_PRACTICAL_STEP = re.compile(r"(?:可以)?先(清理|检查|擦干|松开|解开|晾干|拧紧)[^，,。！!？?]{1,12}")
_SHORT_AFFIRM = re.compile(r"(?:哈哈+(?:就是|对对)?|笑死(?:我了)?|太好笑了)")
_EMPATHY = re.compile(
    r"(?:确实够?烦(?:的)?|确实挺(?:烦|糟心)(?:的)?|听着就(?:很|挺)?(?:烦|折腾|糟心))",
)
_DIRECT_DOUBT = re.compile(r"这不一定[，,](.{1,18})(?:太绝对了|不一定)|这里的(.{1,8})有问题")
_HEARSAY = re.compile(r"(?:听说|有人说|据说|居然说|说是)")
_ABSOLUTE = re.compile(r"肯定|一定|保证|必然|所有|任何|绝对")
_PRAISE = re.compile(r"你.{1,24}(?:真厉害|真好|真棒|也太(?:香|强|厉害)了|好会)")
_PLAYFUL = re.compile(r"哈哈|嘿嘿|嘻嘻|笑死")

_ACCEPT_PRAISE = re.compile(r"那当然|我也觉得|谢谢夸奖|这我认了|谢谢")
_SELF_DEPRECATE = re.compile(r"也就.{1,14}才成功|我这(?:算|是)歪打正着|其实差点.{1,12}")


def current_context(lines: Sequence[str], matches: Callable[[str], bool]) -> str:
    """Prefer the current trigger; attach at most one explicitly referenced prior line."""
    current = lines[-1].strip()
    if matches(current) or len(lines) < 2 or not _REFERENCE.fullmatch(current):
        return current
    previous = lines[-2].strip()
    return current if _SWITCH.match(previous) else f"{previous}，{current}"


def response_actions(lines: Sequence[str]) -> Iterator[str]:
    for line in lines:
        for clause in _SEPARATORS.split(line.strip()):
            action = clause.strip()
            if action and not _REACTION.fullmatch(action):
                yield action


def _shared_joke(context: str) -> str | None:
    quote = _JOKE.search(context)
    if quote and _LAUGH.search(context) and re.search(r"梗|刚才|那句|又来了", context):
        return quote[1] or quote[2]
    plain = re.search(r"(?:又在叫|还叫|把.+叫成)([一-鿿]{3,9})(?=[，,。！？!])", context)
    return plain[1] if plain and _LAUGH.search(context) else None


def _scene_cues(context: str) -> tuple[list[ContextualScene], list[set[str]]]:
    candidates: list[ContextualScene] = []
    hassles = [actions for cue, actions in _HASSLE_ACTIONS if cue.search(context)]
    if _SETBACK.search(context) and len(hassles) == 1:
        candidates.append("small_setback")
    if _HEARSAY.search(context) and _ABSOLUTE.search(context):
        candidates.append("doubtful_claim")
    if _PRAISE.search(context) and _PLAYFUL.search(context) and not re.search(
        r"反话|讽刺|阴阳|群里|大家", context,
    ):
        candidates.append("playful_praise")
    if _shared_joke(context):
        candidates.append("shared_laugh")
    return candidates, hassles


def _observation(
    partner: Sequence[str], owner: Sequence[str],
) -> tuple[ContextualScene, int] | None:
    context = current_context(partner, lambda text: bool(_scene_cues(text)[0]))
    if _HELP.search(context):
        return None
    scenes, hassles = _scene_cues(context)
    if len(scenes) != 1:
        return None
    scene = scenes[0]
    actions = list(response_actions(owner))
    if not actions:
        return None
    answer = actions[0]
    if scene == "shared_laugh":
        anchor = _shared_joke(context)
        if not anchor:
            return None
        continuation = re.compile(
            rf"(?:那)?[「“]?{re.escape(anchor)}[」”]?(?:又|还|继续|再).{{2,14}}",
        )
        # An initial laugh is ordinary acknowledgement unless the very next action continues it.
        if continuation.fullmatch(answer) or (
            _SHORT_AFFIRM.fullmatch(answer) and len(actions) > 1
            and continuation.fullmatch(actions[1])
        ):
            return scene, 1
        return (scene, 0) if len(actions) == 1 and _SHORT_AFFIRM.fullmatch(answer) else None
    if scene == "small_setback":
        if _EMPATHY.fullmatch(answer):
            return scene, 0
        step = _PRACTICAL_STEP.fullmatch(answer)
        return (scene, 1) if step and step[1] in hassles[0] else None
    if scene == "doubtful_claim":
        if re.fullmatch(r"怎么说|为什么这么说|是哪来的说法|有什么依据", answer):
            return scene, 0
        # Keep a scoped objection together when it spans clauses in the same reply.
        doubt = _DIRECT_DOUBT.fullmatch(answer) or _DIRECT_DOUBT.fullmatch("，".join(actions[:2]))
        return (scene, 1) if doubt and (doubt[1] or doubt[2]) in context else None

    if _ACCEPT_PRAISE.fullmatch(answer):
        return scene, 0
    return (scene, 1) if _SELF_DEPRECATE.fullmatch(answer) else None


def evidence_pairs(pairs: Sequence[PairedSnippet]) -> Iterator[tuple[int, PairedSnippet]]:
    ids = Counter(pair.snippet_id for pair in pairs)
    previous = None
    group = 0
    # Nearby slices are one conservative event, even with different conversation IDs.
    for pair in sorted(pairs, key=lambda item: item.started_at):
        if previous is not None and pair.started_at - previous > _INDEPENDENCE_GAP:
            group += 1
        previous = pair.started_at
        if (
            ids[pair.snippet_id] == 1 and pair.snippet_id and pair.source_fingerprint
            and pair.conversation_id and not pair.privacy_flags
            and pair.as_style_snippet() is not None
            and all(line.isprintable() for line in (*pair.partner_turns, *pair.owner_reply))
        ):
            yield group, pair


def context_key(context: str) -> str:
    return re.sub(r"[\W_]+", "", context)


def near_duplicate(context: str, prior: Sequence[str]) -> bool:
    return any(
        SequenceMatcher(None, context, line, autojunk=False).ratio() >= 0.8 for line in prior
    )


def contextual_support(pairs: Sequence[PairedSnippet]) -> dict[ContextualScene, int]:
    """Count separately timed, text-distinct support for both responses to a scene."""
    groups: dict[int, list[tuple[ContextualScene, int, str]]] = defaultdict(list)
    for group, pair in evidence_pairs(pairs):
        observation = _observation(pair.partner_turns, pair.owner_reply)
        if observation is not None:
            scene, branch = observation
            context = current_context(pair.partner_turns, lambda text: bool(_scene_cues(text)[0]))
            groups[group].append((scene, branch, context_key(context)))

    counts: dict[ContextualScene, list[int]] = defaultdict(lambda: [0, 0])
    distinct: dict[ContextualScene, list[str]] = defaultdict(list)
    for observations in groups.values():
        if len(observations) != 1:
            continue
        scene, branch, context = observations[0]
        if counts[scene][branch] >= _MAX_PER_BRANCH or near_duplicate(
            context, distinct[scene],
        ):
            continue
        distinct[scene].append(context)
        counts[scene][branch] += 1
    return {
        scene: sum(counts[scene]) for scene in CONTEXTUAL_QUESTIONS
        if min(counts[scene]) >= _MIN_PER_BRANCH
    }
