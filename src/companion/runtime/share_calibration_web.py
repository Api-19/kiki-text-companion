# ruff: noqa: RUF001
"""One-page, loopback-only UI for the current share calibration session."""

from __future__ import annotations

import json
import secrets
import sys
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from companion.dialogue.provider import ProviderError
from companion.dialogue.usage import UsageLedgerError
from companion.memory.errors import MemoryAuthorizationError, MemoryServiceError
from companion.privacy.paired_snippets import ActiveSnippetReadError
from companion.runtime.share_batched_calibration import (
    BatchRebuildRequired,
    BatchReview,
    RankPreview,
    prepare_rank,
    rank_questions,
)
from companion.runtime.share_calibration import (
    MAX_DYNAMIC_QUESTIONS,
    analyse_library,
    generate_dynamic_questions,
    local_contextual_question,
    prepare_style_answer,
    question_failure_message,
)
from companion.runtime.share_facts import NOTE_CONSENT_TEXT, apply_fact_choice, prepare_note
from companion.runtime.share_habit_calibration import HABIT_SCENES
from companion.runtime.share_paraphrase_calibration import (
    ParaphrasePreview,
    discover_paraphrases,
    prepare_preview,
    preview_is_current,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from companion.dialogue.models import ProviderConfig
    from companion.dialogue.provider import DialogueProvider
    from companion.dialogue.usage import MonthlyUsageLedger
    from companion.runtime.share_calibration import Candidate, Question, ShareCalibration
    from companion.runtime.share_facts import ShareFacts

_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_MAX_BODY = 8_192
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class AnswerRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    index: int = Field(ge=0, lt=MAX_DYNAMIC_QUESTIONS)
    action: Literal["save", "skip", "uncertain", "decline"]
    answer: str = Field(default="", max_length=500)
    permission: Literal["allowed", "understand_only"] | None = None
    scope: Literal["durable", "temporary"] | None = None
    authorize: bool = False


class PreviewConfirmation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    token: str = Field(min_length=1, max_length=40)


class BatchDrop(PreviewConfirmation):
    id: str = Field(min_length=1, max_length=24)


class BatchFinish(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    rank: bool = False
    rank_token: str | None = Field(default=None, min_length=1, max_length=40)
    cancel_rank: bool = False
    ids: list[str] | None = Field(default=None, max_length=MAX_DYNAMIC_QUESTIONS)


class CalibrationPage:
    def __init__(
        self,
        *,
        library: Path,
        service: ProviderConfig | None,
        veiled_path: Path | None,
        candidates: list[Candidate],
        signals: dict,
        phase: str,
        calibration: ShareCalibration,
        provider_factory: Callable[[], DialogueProvider],
        ledger: MonthlyUsageLedger,
        facts: ShareFacts,
        user_id: str,
    ) -> None:
        self.library = library
        self.service = service
        self.veiled_path = veiled_path
        self.preview: ParaphrasePreview | None = None
        self.batch: BatchReview | None = None
        self.batch_summary: dict | None = None
        self.ranking_attempted = False
        self.rank_preview: RankPreview | None = None
        self.candidates = candidates
        self.signals = signals
        self.phase = phase
        self.calibration = calibration
        self.provider_factory = provider_factory
        self.ledger = ledger
        self.facts = facts
        self.user_id = user_id
        self.pending_fact: str | None = None
        self.questions: list[Question] = []
        self.uncertainty: str | None = None
        self.index = 0
        self.closed = False

    def state(self) -> dict:
        state = {"phase": self.phase, "count": len(self.candidates), "index": self.index}
        if self.phase == "ready":
            state["dynamic"] = True
        if self.phase in {"ready", "empty"} and self.service is not None:
            state["paraphrase_available"] = True
            state["batch_available"] = True
        if self.batch is not None and self.phase == "batch":
            state["batch"] = self.batch.view()
        if self.rank_preview is not None and self.batch is not None and self.phase == "batch":
            service = self.batch.service
            state["rank_preview"] = {
                **self.rank_preview.view(),
                "service": str(service.base_url), "model": service.model,
            }
        if self.batch_summary is not None:
            state["batch_summary"] = self.batch_summary
        if self.preview is not None and self.phase == "preview":
            state["preview"] = self.preview.view()
        if self.uncertainty is not None:
            state["uncertainty"] = self.uncertainty
        if self.phase == "active":
            candidate = self.candidates[self.index]
            state["question"] = {
                **self.questions[self.index].model_dump(),
                "kind": candidate.kind,
                "context": candidate.context,
                "reply": candidate.reply,
                "term": candidate.term,
            }
            if candidate.history is not None:
                state["question"].update(
                    history=candidate.history, source_count=candidate.evidence,
                    scenario=candidate.condition,
                )
            if candidate.ordinary is not None:
                state["question"]["ordinary"] = candidate.ordinary
                state["question"]["uncertainty"] = candidate.uncertainty
            if candidate.contextual_scene is not None:
                question = state["question"]
                question["scene"] = candidate.contextual_scene
                question["scenario"] = local_contextual_question(
                    candidate.contextual_scene, candidate.term,
                ).condition
                if candidate.contextual_scene in HABIT_SCENES:
                    question["conditional"] = True
        return state

    def generate(self) -> tuple[int, dict]:
        if self.phase != "ready":
            return 409, {"message": "本轮无法再次出题。"}
        self.phase = "failed"
        try:
            self.candidates, self.questions, self.uncertainty = generate_dynamic_questions(
                self.candidates, self.provider_factory(), self.ledger, signals=self.signals,
            )
        except (ProviderError, UsageLedgerError, ValueError) as error:
            return 502, {"message": question_failure_message(error), **self.state()}
        return self._question_state()

    def preview_paraphrase(self) -> tuple[int, dict]:
        if self.phase not in {"ready", "empty"} or self.service is None:
            return 409, {"message": "本轮不能预览改写。"}
        try:
            preview = prepare_preview(
                self.library, self.service, self.veiled_path,
            )
        except (ActiveSnippetReadError, OSError, ValueError):
            return 409, {"message": "无法安全预览当前本机片段。", **self.state()}
        if preview is None:
            return 409, {"message": "没有可用的改写片段。", **self.state()}
        self.preview = preview
        self.phase = "preview"
        return 200, self.state()

    def cancel_paraphrase(self) -> tuple[int, dict]:
        if self.phase != "preview":
            return 409, {"message": "本轮没有待确认的改写预览。"}
        self.preview = None
        self.phase = "ready" if self.candidates else "empty"
        return 200, self.state()

    def confirm_paraphrase(self, data: PreviewConfirmation) -> tuple[int, dict]:
        preview = self.preview
        if self.phase != "preview" or preview is None or data.token != preview.token:
            return 409, {"message": "改写预览已失效，请重新预览。"}
        self.cancel_paraphrase()
        try:
            current = preview_is_current(preview, self.library, self.veiled_path)
        except (ActiveSnippetReadError, OSError, ValueError):
            current = False
        if not current:
            return 409, {"message": "片段或隐私规则已变化，请重新预览。", **self.state()}
        self.phase = "failed"
        try:
            self.candidates, self.questions = discover_paraphrases(
                preview, self.provider_factory(), self.ledger,
            )
        except (ProviderError, UsageLedgerError, ValueError) as error:
            return 502, {"message": question_failure_message(error), **self.state()}
        return self._question_state()

    def start_batch(self) -> tuple[int, dict]:
        if self.phase not in {"ready", "empty"} or self.service is None:
            return 409, {"message": "本轮不能开始分批审查。"}
        try:
            self.batch = BatchReview(self.library, self.service, self.veiled_path)
        except BatchRebuildRequired:
            return 409, {"message": "请按当前删除记录重建片段库后再审查。", **self.state()}
        except (ActiveSnippetReadError, OSError, ValueError):
            return 409, {"message": "无法安全读取活动片段。", **self.state()}
        self.ranking_attempted = False
        self.phase = "batch"
        return 200, self.state()

    def _changed_batch(self) -> tuple[int, dict] | None:
        if self.batch is None:
            return None
        try:
            if self.batch.current():
                return None
        except (ActiveSnippetReadError, OSError, ValueError):
            pass
        self.batch = self.batch_summary = self.rank_preview = None
        self.pending_fact = None
        self.questions = []
        self.index = 0
        self.candidates, self.signals = [], {}
        self.phase = "empty"
        return 409, {"message": "片段或隐私规则已改变，旧预览及结果已清除。", **self.state()}

    def batch_step(
        self, action: Literal["drop", "skip", "confirm"], data: PreviewConfirmation,
    ) -> tuple[int, dict]:
        batch = self.batch
        if self.phase != "batch" or batch is None or data.token != batch.token or not batch.preview:
            return 409, {"message": "此批预览已失效。", **self.state()}
        if changed := self._changed_batch():
            return changed
        try:
            if action == "drop" and isinstance(data, BatchDrop):
                batch.drop(data.id)
            elif action == "skip":
                batch.skip()
            else:
                batch.confirm(self.provider_factory(), self.ledger)
        except (ProviderError, UsageLedgerError, ValueError) as error:
            if changed := self._changed_batch():
                return changed
            return 502, {"message": question_failure_message(error), **self.state()}
        if changed := self._changed_batch():
            return changed
        return 200, self.state()

    def finish_batch(self, data: BatchFinish) -> tuple[int, dict]:
        batch = self.batch
        if self.phase != "batch" or batch is None:
            return 409, {"message": "没有正在审查的批次。", **self.state()}
        if changed := self._changed_batch():
            return changed
        pool = batch.choices if batch.choices is not None else batch.pool()
        if (
            (data.rank and data.ids is not None)
            or (data.rank_token is not None and not data.rank)
            or (data.cancel_rank and (data.rank or data.ids is not None))
        ):
            return 400, {"message": "请选择一种筛题方式。", **self.state()}
        if data.cancel_rank:
            self.rank_preview = None
            return 200, self.state()
        if data.ids is not None:
            by_id = {f"q{i}": pair for i, pair in enumerate(pool, 1)}
            if len(set(data.ids)) != len(data.ids) or any(i not in by_id for i in data.ids):
                return 400, {"message": "选题编号已失效。", **self.state()}
            selected = [by_id[i] for i in data.ids]
        elif len(pool) > MAX_DYNAMIC_QUESTIONS and not data.rank:
            # Freeze the selection and revoke any outstanding preview token.
            batch.choices = pool
            batch.preview.clear()
            batch.waiting.clear()
            batch.token = ""
            return 200, self.state()
        elif data.rank and len(pool) > MAX_DYNAMIC_QUESTIONS:
            if batch.choices is None:
                return 409, {"message": "请先查看待筛候选。", **self.state()}
            if self.ranking_attempted:
                return 409, {"message": "本轮已尝试评分，可以手动选择。", **self.state()}
            if data.rank_token is None:
                try:
                    preview = prepare_rank(batch, pool)
                except (OSError, ValueError):
                    return 409, {"message": "无法安全准备评分材料，请手动选择。", **self.state()}
                if not preview.payloads:
                    return 409, {"message": "没有可发送评分的题，请手动选择。", **self.state()}
                self.rank_preview = preview
                return 200, self.state()
            preview = self.rank_preview
            if preview is None or data.rank_token != preview.token:
                return 409, {"message": "评分预览已失效。", **self.state()}
            self.rank_preview = None
            self.ranking_attempted = True
            try:
                selected = rank_questions(
                    preview, self.provider_factory(), self.ledger, current=batch.current,
                )
            except (
                ProviderError, UsageLedgerError, ActiveSnippetReadError, OSError, ValueError,
            ) as error:
                if changed := self._changed_batch():
                    return changed
                message = question_failure_message(error) + " 本轮评分已停止，请手动选题。"
                return 502, {"message": message, **self.state()}
        else:
            selected = pool
        if changed := self._changed_batch():
            return changed
        summary = batch.view()
        self.batch_summary = {
            key: summary[key] for key in (
                "active", "total", "history_windows", "excluded", "reviewed", "unreviewed",
                "skipped", "failed", "statuses", "recommended", "proposals", "question_candidates",
            )
        }
        self.batch_summary["questions"] = len(selected)
        batch.preview.clear()
        batch.waiting.clear()
        self.candidates = [candidate for candidate, _ in selected]
        self.questions = [question for _, question in selected]
        self.rank_preview = None
        return self._question_state()

    def _question_state(self) -> tuple[int, dict]:
        if not self.questions:
            self.phase = "complete"
            return 200, {"message": "本轮没有选出需要确认的问题。", **self.state()}
        self.phase = "active"
        return 200, self.state()

    def answer(self, data: AnswerRequest) -> tuple[int, dict]:
        if self.phase != "active" or data.index != self.index:
            return 409, {"message": "此题已经处理，请查看当前题目。"}
        if changed := self._changed_batch():
            return changed
        if data.action == "decline":
            self.pending_fact = None
            return 200, {"message": "未授权，可选择仅本次或跳过。"}
        candidate = self.candidates[self.index]
        message = {"skip": "已跳过。", "uncertain": "已标记不确定，没有保存。"}
        if data.action == "save":
            try:
                feedback = self.save(candidate, data)
            except MemoryAuthorizationError:
                self.pending_fact = data.answer
                return 403, {
                    "code": "note_consent_required", "message": NOTE_CONSENT_TEXT,
                }
            except ValueError:
                return 400, {"message": "请检查回答、使用边界或保存范围。"}
            except (OSError, MemoryServiceError):
                return 503, {"message": "本题暂时无法保存。"}
        else:
            feedback = message[data.action]
        self.pending_fact = None
        self.index += 1
        if self.index == len(self.questions):
            self.phase = "complete"
        return 200, {"message": feedback, **self.state()}

    def save(self, candidate: Candidate, data: AnswerRequest) -> str:
        if candidate.kind != "fact":
            if data.scope is not None or data.authorize:
                raise ValueError("memory scope on style answer")
            if candidate.kind in {"wording", "expression", "preference"}:
                answer = data.answer.strip()
                if answer == "不采用":
                    return "已标记不采用，没有保存。"
            else:
                answer = data.answer
            entry = prepare_style_answer(
                candidate, self.questions[self.index], answer, data.permission,
            )
            self.calibration.save(entry)
            return "已保存风格。"

        if data.scope is None or data.permission is not None:
            raise ValueError("invalid fact scope")
        text, command = prepare_note(data.answer, self.user_id)
        if data.authorize:
            if data.scope != "durable" or data.answer != self.pending_fact:
                raise ValueError("no confirmed fact awaiting consent")
            self.facts.grant_notes()
        durable = apply_fact_choice(text, command, self.facts, data.scope)
        if durable is None:
            return "已记在本次聊天。"
        self.facts.save_durable(durable)
        return "已保存长期记忆。"


class _Server(HTTPServer):
    timeout = 0.25

    def __init__(self, page: CalibrationPage):
        assets = Path(__file__).with_name("share_calibration_page")
        self.assets = {
            route: ((assets / filename).read_bytes(), content_type)
            for route, (filename, content_type) in _STATIC.items()
        }
        self.page = page
        self.token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", 0), _Handler)
        self.host_header = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host_header}"

    def server_bind(self) -> None:
        # Binding stays on the numeric loopback address; no hostname is needed.
        self.socket.bind(self.server_address)
        self.server_address = self.socket.getsockname()
        self.server_name, self.server_port = self.server_address

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(2)
        return connection, address

    def handle_error(self, request, client_address):
        # Network disconnects are expected. Other handler failures close the session.
        if not isinstance(sys.exception(), OSError):
            self.page.closed = True
            print("本机校准网页发生错误。")


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format, *args):
        return

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def send_error(self, code, message=None, explain=None) -> None:
        self._json(code, {"message": "校准请求无效。"}, write_body=self.command != "HEAD")

    def _send(self, status: int, payload: bytes, content_type: str, *, write_body=True) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if write_body:
            self.wfile.write(payload)

    def _json(self, status: int, body: dict, *, write_body=True) -> None:
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self._send(status, payload, "application/json; charset=utf-8", write_body=write_body)

    def _host_ok(self) -> bool:
        return self.headers.get_all("Host") == [self.server.host_header]

    def do_GET(self) -> None:
        if not self._host_ok():
            self.send_error(403)
        elif self.path in self.server.assets:
            payload, content_type = self.server.assets[self.path]
            self._send(200, payload, content_type)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        tokens = self.headers.get_all("X-Calibration-Token", [])
        if (
            not self._host_ok()
            or self.headers.get_all("Origin") != [self.server.origin]
            or len(tokens) != 1 or not tokens[0].isascii()
            or not secrets.compare_digest(tokens[0], self.server.token)
        ):
            self.send_error(403)
            return

        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get_all("Content-Type") != ["application/json"]
            or "Transfer-Encoding" in self.headers
            or len(lengths) != 1
            or not lengths[0].isascii() or not lengths[0].isdecimal() or len(lengths[0]) > 4
            or not 0 < int(lengths[0]) <= _MAX_BODY
        ):
            self.send_error(400)
            return
        page = self.server.page
        try:
            data = json.loads(self.rfile.read(int(lengths[0])))
            if self.path == "/answer":
                status, body = page.answer(AnswerRequest.model_validate(data))
            elif self.path == "/paraphrase/confirm":
                status, body = page.confirm_paraphrase(PreviewConfirmation.model_validate(data))
            elif self.path == "/batch/drop":
                status, body = page.batch_step("drop", BatchDrop.model_validate(data))
            elif self.path == "/batch/confirm":
                status, body = page.batch_step("confirm", PreviewConfirmation.model_validate(data))
            elif self.path == "/batch/skip":
                status, body = page.batch_step("skip", PreviewConfirmation.model_validate(data))
            elif self.path == "/batch/finish":
                status, body = page.finish_batch(BatchFinish.model_validate(data))
            elif data != {}:
                self.send_error(400)
                return
            elif self.path == "/state":
                status, body = page._changed_batch() or (200, page.state())
            elif self.path == "/batch/start":
                status, body = page.start_batch()
            elif self.path == "/generate":
                status, body = page.generate()
            elif self.path == "/paraphrase/preview":
                status, body = page.preview_paraphrase()
            elif self.path == "/paraphrase/cancel":
                status, body = page.cancel_paraphrase()
            elif self.path == "/finish":
                page.preview = None
                page.batch = None
                page.closed = True
                status, body = 200, {"phase": "closed", "message": "已返回终端聊天。"}
            else:
                self.send_error(404)
                return
        except (ValueError, RecursionError):
            self.send_error(400)
            return
        self._json(status, body)


class CalibrationWeb:
    """A started calibration page that can run in a background thread."""

    def __init__(self, page: CalibrationPage, server: _Server) -> None:
        self.page = page
        self.server = server
        self.url = f"{server.origin}/#{server.token}"

    @property
    def closed(self) -> bool:
        return self.page.closed

    def generate(self) -> tuple[int, dict]:
        return self.page.generate()

    def serve(self) -> None:
        try:
            while not self.page.closed:
                self.server.handle_request()
        finally:
            self.server.server_close()

    def close(self) -> None:
        self.page.closed = True
        with suppress(OSError):
            self.server.server_close()


def start_web_calibration(
    *,
    library: Path,
    calibration: ShareCalibration,
    provider_factory: Callable[[], DialogueProvider],
    ledger: MonthlyUsageLedger,
    facts: ShareFacts,
    user_id: str,
    service: ProviderConfig | None = None,
    veiled_path: Path | None = None,
) -> CalibrationWeb:
    try:
        candidates, signals = analyse_library(library, include_wording=True)
        phase = "ready" if candidates else "empty"
    except ActiveSnippetReadError:
        candidates, signals = [], {}
        phase = "failed"
    page = CalibrationPage(
        library=library, service=service, veiled_path=veiled_path,
        candidates=candidates, signals=signals, phase=phase, calibration=calibration,
        provider_factory=provider_factory, ledger=ledger, facts=facts,
        user_id=user_id,
    )
    return CalibrationWeb(page, _Server(page))


def run_web_calibration(
    *,
    library: Path,
    calibration: ShareCalibration,
    provider_factory: Callable[[], DialogueProvider],
    ledger: MonthlyUsageLedger,
    facts: ShareFacts,
    user_id: str,
    auto_open: bool = False,
    service: ProviderConfig | None = None,
    veiled_path: Path | None = None,
) -> None:
    try:
        session = start_web_calibration(
            library=library, calibration=calibration, provider_factory=provider_factory,
            ledger=ledger, facts=facts, user_id=user_id, service=service, veiled_path=veiled_path,
        )
    except OSError:
        print("本机校准网页暂时无法打开。")
        return
    try:
        print("请在本机浏览器打开下面的地址。结束校准可返回聊天，也可在终端按 Ctrl+C。")
        print(session.url, flush=True)
        if auto_open:
            import webbrowser

            with suppress(OSError, webbrowser.Error):
                webbrowser.open(session.url)
        session.serve()
    except KeyboardInterrupt:
        print("已结束网页校准。")
    except OSError:
        print("本机校准网页暂时无法打开。")
    finally:
        session.close()
    print("已返回聊天。")
