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
    from companion.privacy.paired_snippets import PairedSnippet


ContextualScene = Literal["shared_laugh", "small_setback", "doubtful_claim", "playful_praise"]


@dataclass(frozen=True)
class ContextualQuestion:
    condition: str
    example: str
    question: str
    options: tuple[str, str]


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
_SETBACK = re.compile(r"有点烦|真倒霉|有点郁闷|真折腾")
_HASSLE_ACTIONS = (
    (re.compile(r"缠住"), {"解开", "松开", "检查"}),
    (re.compile(r"卡住|拧不开"), {"清理", "检查", "松开"}),
    (re.compile(r"漏了"), {"检查", "拧紧", "擦干"}),
    (re.compile(r"打翻|弄湿"), {"擦干", "晾干", "清理"}),
)
_PRACTICAL_STEP = re.compile(r"(?:可以)?先(清理|检查|擦干|松开|解开|晾干|拧紧)[^，,。！!？?]{1,12}")
_SHORT_AFFIRM = re.compile(r"(?:哈哈+(?:就是|对对)?|笑死(?:我了)?|太好笑了)")
_EMPATHY = re.compile(
    r"(?:确实够?烦(?:的)?|确实挺(?:烦|糟心)(?:的)?|听着就(?:很|挺)?(?:烦|折腾|糟心))",
)
_DIRECT_DOUBT = re.compile(r"这不一定[，,](.{1,18})(?:太绝对了|不一定)|这里的(.{1,8})有问题")
_HEARSAY = re.compile(r"^(?:听说|有人说|据说)")
_ABSOLUTE = re.compile(r"肯定|一定|保证|必然|所有|任何|绝对")
_PRAISE = re.compile(r"^(?:哈哈|嘿嘿)[，,！! ]*你.{1,21}(?:真厉害|真好|真棒|也太香了)[！!。]?$")

_ACCEPT_PRAISE = re.compile(r"那当然|我也觉得|谢谢夸奖|这我认了|谢谢")
_SELF_DEPRECATE = re.compile(r"也就.{1,14}才成功|我这(?:算|是)歪打正着|其实差点.{1,12}")


def _observation(context: str, reply: str) -> tuple[ContextualScene, int] | None:
    if _HELP.search(context):
        return None
    answer = reply.strip().rstrip("！!。？?")
    joke = _JOKE.search(context)
    if joke and "梗" in context and _LAUGH.search(context):
        anchor = joke[1] or joke[2]
        if _SHORT_AFFIRM.fullmatch(answer):
            return "shared_laugh", 0
        if re.fullmatch(
            rf"(?:那)?[「“]?{re.escape(anchor)}[」”]?(?:又|还|继续|再).{{2,14}}", answer,
        ):
            return "shared_laugh", 1
        return None

    candidates: list[ContextualScene] = []
    hassles = [actions for cue, actions in _HASSLE_ACTIONS if cue.search(context)]
    if _SETBACK.search(context) and len(hassles) == 1:
        candidates.append("small_setback")
    if _HEARSAY.search(context) and _ABSOLUTE.search(context):
        candidates.append("doubtful_claim")
    if _PRAISE.fullmatch(context) and not any(word in context for word in ("反话", "讽刺", "阴阳")):
        candidates.append("playful_praise")
    if len(candidates) != 1:
        return None
    scene = candidates[0]
    if scene == "small_setback":
        if _EMPATHY.fullmatch(answer):
            return scene, 0
        step = _PRACTICAL_STEP.fullmatch(answer)
        return (scene, 1) if step and step[1] in hassles[0] else None
    if scene == "doubtful_claim":
        if re.fullmatch(r"怎么说|为什么这么说|是哪来的说法|有什么依据", answer):
            return scene, 0
        doubt = _DIRECT_DOUBT.fullmatch(answer)
        return (scene, 1) if doubt and (doubt[1] or doubt[2]) in context else None

    if _ACCEPT_PRAISE.fullmatch(answer):
        return scene, 0
    return (scene, 1) if _SELF_DEPRECATE.fullmatch(answer) else None


def contextual_support(pairs: list[PairedSnippet]) -> dict[ContextualScene, int]:
    """Count separately timed, text-distinct support for both responses to a scene."""
    ids = Counter(pair.snippet_id for pair in pairs)
    groups: dict[int, list[tuple[ContextualScene, int, str]]] = defaultdict(list)
    previous = None
    group = 0
    # Treat nearby slices as one event, even when they carry different conversation IDs.
    for pair in sorted(pairs, key=lambda item: item.started_at):
        if previous is not None and pair.started_at - previous > _INDEPENDENCE_GAP:
            group += 1
        previous = pair.started_at
        if (
            ids[pair.snippet_id] != 1 or not pair.snippet_id or not pair.source_fingerprint
            or not pair.conversation_id or pair.privacy_flags or pair.as_style_snippet() is None
            or len(pair.partner_turns) != 1 or len(pair.owner_reply) != 1
        ):
            continue
        context, reply = pair.partner_turns[0].strip(), pair.owner_reply[0].strip()
        if not context.isprintable() or not reply.isprintable():
            continue
        observation = _observation(context, reply)
        if observation is not None:
            scene, branch = observation
            groups[group].append((scene, branch, re.sub(r"[\W_]+", "", context)))

    counts: dict[ContextualScene, list[int]] = defaultdict(lambda: [0, 0])
    distinct: dict[ContextualScene, list[str]] = defaultdict(list)
    for observations in groups.values():
        if len(observations) != 1:
            continue
        scene, branch, context = observations[0]
        if counts[scene][branch] >= _MAX_PER_BRANCH or any(
            SequenceMatcher(None, context, prior, autojunk=False).ratio() >= 0.8
            for prior in distinct[scene]
        ):
            continue
        distinct[scene].append(context)
        counts[scene][branch] += 1
    return {
        scene: sum(counts[scene]) for scene in CONTEXTUAL_QUESTIONS
        if min(counts[scene]) >= _MIN_PER_BRANCH
    }
