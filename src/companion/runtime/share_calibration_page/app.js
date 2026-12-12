"use strict";

const byId = (id) => document.getElementById(id);
const token = location.hash.slice(1);
history.replaceState(null, "", "/");
const statusPanel = byId("status");
const work = byId("work");
const fields = byId("fields");
const form = byId("answer");
const start = byId("generate");
const paraphrase = byId("paraphrase");
const batchStart = byId("batch-start");
const batchReview = byId("batch-review");
const batchWindows = byId("batch-windows");
const batchChoices = byId("batch-choices");
const previewPanel = byId("preview");
const previewWindows = byId("preview-windows");
const finish = byId("finish");
const confirm = byId("confirm");
const feedback = byId("feedback");
let state;
let jokeMeaning = null;
let busy = false;
let closed = !token;

async function request(path, body = {}, keepalive = false) {
  const response = await fetch(path, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Calibration-Token": token},
    cache: "no-store",
    credentials: "omit",
    body: JSON.stringify(body),
    keepalive,
  });
  const data = await response.json();
  if (!response.ok && !data.phase && data.code !== "note_consent_required") {
    throw new Error(data.message);
  }
  return data;
}

function renderStatus(title, description = "", canGenerate = false) {
  statusPanel.hidden = false;
  work.hidden = true;
  byId("status-title").textContent = title;
  byId("status-description").textContent = description;
  start.hidden = !canGenerate;
  paraphrase.hidden = true;
  batchStart.hidden = true;
}

function fieldset(label) {
  const group = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = label;
  group.append(legend);
  fields.append(group);
  return group;
}

function radio(group, name, value, text) {
  const label = document.createElement("label");
  label.className = "choice";
  const input = document.createElement("input");
  input.type = "radio";
  input.name = name;
  input.value = value;
  input.required = true;
  const caption = document.createElement("span");
  caption.textContent = text;
  label.append(input, caption);
  group.append(label);
  return input;
}

function textField(label, value, limit) {
  const title = document.createElement("label");
  title.htmlFor = "free-answer";
  title.textContent = label;
  const input = document.createElement("textarea");
  input.id = "free-answer";
  input.name = "free-answer";
  input.value = value;
  input.maxLength = limit;
  fields.append(title, input);
  return input;
}

function renderQuestion() {
  statusPanel.hidden = true;
  work.hidden = false;
  const {question, count, index} = state;
  const contextual = question.kind === "contextual";
  byId("context-title").textContent = contextual ? "虚构情境示例" : "本机对照片段";
  byId("context").textContent = question.context;
  const history = question.history || [];
  byId("question-history-label").hidden = history.length === 0;
  byId("question-history").hidden = history.length === 0;
  byId("question-history").textContent = history.map(([role, line]) =>
    `${role === "target" ? "模仿对象" : "对话另一方"}：${line}`).join("\n");
  const source = byId("question-source");
  source.hidden = !question.source_count;
  source.textContent = question.source_count
    ? `提问依据为 ${question.source_count} 个独立场景。选项是供你确认的可能接法。`
    : "";
  if (question.scenario && question.kind === "preference") {
    source.textContent += `适用场景：${question.scenario}。`;
  }
  byId("reply-label").hidden = contextual;
  byId("reply").hidden = contextual;
  byId("reply").textContent = question.reply;
  const ordinary = question.ordinary || [];
  byId("ordinary-label").hidden = ordinary.length === 0;
  byId("ordinary").hidden = ordinary.length === 0;
  byId("ordinary").textContent = ordinary.join("\n");
  const uncertainty = byId("uncertainty");
  const pending = question.uncertainty || state.uncertainty;
  uncertainty.hidden = !pending;
  uncertainty.textContent = pending ? `分析待确认：${pending}` : "";
  byId("progress").textContent = `第 ${index + 1} / ${count} 题`;
  const title = byId("question-title");
  fields.replaceChildren();
  confirm.textContent = "确认保存";

  if (question.kind === "fact") {
    title.textContent = question.question;
    const note = textField("事实内容，可更正", question.context, 500);
    note.required = true;
    const group = fieldset("保存范围");
    radio(group, "scope", "durable", "长期记（需要已授权）");
    radio(group, "scope", "temporary", "仅本次聊天");
  } else if (jokeMeaning !== null) {
    title.textContent = "这个梗可以怎么用？";
    const meaning = document.createElement("p");
    meaning.textContent = `「${question.term}」的含义：${jokeMeaning}`;
    fields.append(meaning);
    const group = fieldset("使用边界");
    radio(group, "permission", "understand_only", "仅用于理解");
    radio(group, "permission", "allowed", "可以接");
    const edit = document.createElement("button");
    edit.type = "button";
    edit.className = "quiet";
    edit.textContent = "返回修改含义";
    edit.addEventListener("click", () => {
      const previous = jokeMeaning;
      jokeMeaning = null;
      renderQuestion();
      fields.querySelector('input[value="free"]').checked = true;
      byId("free-answer").value = previous;
    });
    fields.append(edit);
  } else {
    title.textContent = question.question;
    const group = fieldset(question.kind === "joke" ? "梗的含义" : "你的选择");
    question.options.forEach((option, index) => radio(group, "option", String(index), option));
    const conditional = question.conditional ? radio(group, "option", "conditional", "看情况") : null;
    const freeChoice = radio(group, "option", "free", "自己填写");
    const input = textField(question.conditional ? "自填回答或说明适用条件" : "自填回答", "",
      question.conditional ? 155 : 160);
    input.addEventListener("input", () => {
      if (!conditional?.checked) freeChoice.checked = true;
    });
    conditional?.addEventListener("change", () => input.focus());
    if (question.kind === "joke") {
      confirm.textContent = "下一步：使用边界";
    } else {
      const preview = document.createElement("p");
      preview.setAttribute("role", "status");
      preview.hidden = true;
      fields.append(preview);
      const updatePreview = () => {
        const answer = selectedAnswer(question, new FormData(form));
        preview.hidden = !answer?.trim();
        if (preview.hidden) {
          preview.textContent = "";
        } else if (question.kind === "wording" || question.kind === "expression") {
          const rejected = answer.trim() === "不采用";
          confirm.textContent = rejected ? "确认不采用" : "确认保存";
          preview.textContent = rejected ? "本题不会保存用词规则。" :
            `确认此用法后会按你的回答保存。「${answer}」`;
        } else {
          preview.textContent = `仅在与「${question.scenario || question.context}」相似的场景参考。` +
            `对于「${question.question}」，你确认的做法是「${answer}」。`;
        }
      };
      group.addEventListener("change", updatePreview);
      input.addEventListener("input", updatePreview);
    }
  }
  title.focus();
}


function clearPreview() {
  previewPanel.hidden = true;
  previewWindows.replaceChildren();
  byId("preview-target").textContent = "";
  byId("preview-statistics").textContent = "";
}

function renderPreview(preview) {
  statusPanel.hidden = true;
  work.hidden = true;
  previewPanel.hidden = false;
  byId("preview-target").textContent =
    `目标服务：${preview.service.base_url} · ${preview.service.model}`;
  for (const window of preview.material.windows) {
    const item = document.createElement("li");
    const messages = document.createElement("pre");
    messages.textContent = [
      ...window.context.map(line => `对方：${line}`),
      ...window.reply.map(line => `目标回复：${line}`),
    ].join("\n");
    item.append(messages);
    previewWindows.append(item);
  }
  byId("preview-statistics").textContent = JSON.stringify({
    candidates: preview.material.candidates, signals: preview.material.signals,
  }, null, 2);
}

function clearBatch() {
  byId("rank-preview").hidden = true;
  byId("rank-material").textContent = "";
  byId("rank-summary").textContent = "";
  batchReview.hidden = true;
  batchWindows.replaceChildren();
  batchChoices.replaceChildren();
  for (const id of ["batch-target", "batch-progress", "batch-status"]) {
    byId(id).textContent = "";
  }
}

function renderBatch(batch) {
  statusPanel.hidden = true;
  work.hidden = true;
  batchReview.hidden = false;
  byId("batch-progress").textContent =
    `已审 ${batch.reviewed} / ${batch.total}，未审 ${batch.unreviewed}（含失败 ${batch.failed}），跳过 ${batch.skipped}`;
  const counts = batch.statuses;
  const excluded = Object.values(batch.excluded).reduce((total, count) => total + count, 0);
  byId("batch-status").textContent =
    `普通 ${counts.ordinary || 0}，证据不足 ${counts.insufficient || 0}，有发现 ${counts.interesting || 0}。
` +
    `模型建议确认 ${batch.recommended} 段，当前候选题 ${batch.question_candidates} 道。活动库共 ${batch.active} 段，其中 ${excluded} 段未进入预览队列。`;
  const preview = batch.preview;
  byId("batch-preview").hidden = !preview;
  byId("batch-ranking").hidden = batch.choices.length === 0;
  byId("batch-finish").hidden = batch.choices.length > 0;
  if (preview) {
    byId("batch-target").textContent =
      `目标服务：${preview.service.base_url} · ${preview.service.model}`;
    for (const window of preview.material.windows) {
      const item = document.createElement("li");
      const messages = document.createElement("pre");
      messages.textContent = [
        ...window.history.map(([role, line]) =>
          `前文 · ${role === "target" ? "模仿对象" : "对话另一方"}：${line}`),
        ...window.context.map(line => `触发 · 对话另一方：${line}`),
        ...window.reply.map(line => `回复 · 模仿对象：${line}`),
      ].join("\n");
      const drop = document.createElement("button");
      drop.type = "button";
      drop.className = "quiet";
      drop.textContent = "移除这段";
      drop.addEventListener("click", () => perform(async () => {
        render(await request("/batch/drop", {token: preview.token, id: window.id}));
      }));
      item.append(messages, drop);
      batchWindows.append(item);
    }
  }
  byId("batch-finish").textContent = preview ? "停止审查并查看题目" : "查看题目";
  for (const choice of batch.choices) {
    const label = document.createElement("label");
    label.className = "choice";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = choice.id;
    const caption = document.createElement("span");
    caption.textContent = [choice.condition, choice.question].filter(Boolean).join(" · ");
    label.append(input, caption);
    batchChoices.append(label);
  }
}

function render(data) {
  clearPreview();
  clearBatch();
  state = data;
  feedback.textContent = data.message || "";
  if (data.phase === "preview") {
    renderPreview(data.preview);
  } else if (data.phase === "batch") {
    renderBatch(data.batch);
    if (data.rank_preview) {
      const preview = data.rank_preview;
      byId("batch-review").hidden = true;
      byId("rank-preview").hidden = false;
      byId("rank-summary").textContent =
        `${preview.service} · ${preview.model} · ${preview.requests.length} 次调用，可能计费。` +
        `有 ${preview.excluded} 道题仅可手动选择。`;
      byId("rank-material").textContent = JSON.stringify(preview.requests, null, 2);
    }
  } else if (data.phase === "active") {
    renderQuestion();
  } else if (data.phase === "ready") {
    renderStatus(
      `找到 ${data.count} 个可校准候选`,
      "开始出题会调用已配置的模型一次并可能计费。" +
        "只发送编号、场景分类和匿名统计，最多选 20 道值得确认的问题，也可能不出题。" +
        "用词和片段保留在本机。" +
        "确认保存的内容可能随正常聊天发送。",
      true,
    );
  } else if (data.phase === "complete") {
    const summary = data.batch_summary;
    renderStatus("本轮校准完成", summary
      ? `已审 ${summary.reviewed} / ${summary.total}，未审 ${summary.unreviewed}，跳过 ${summary.skipped}，共 ${summary.questions} 题。`
      : "可以结束网页并返回聊天。");
  } else if (data.phase === "empty") {
    renderStatus("没有匿名校准候选",
      data.batch_available ? "可分批审查聊天、预览改写材料，或返回聊天。"
        : "可以结束网页并返回聊天。");
  } else if (data.phase === "closed") {
    renderStatus("已返回终端聊天", "可以关闭这个页面。");
    finish.hidden = true;
  } else {
    renderStatus("本轮校准不可用", "请返回聊天后再试。");
  }
  paraphrase.hidden = !data.paraphrase_available;
  batchStart.hidden = !data.batch_available;
}

async function perform(operation) {
  if (busy) return;
  busy = true;
  document.querySelectorAll("button").forEach((button) => { button.disabled = true; });
  try {
    await operation();
  } catch (error) {
    feedback.textContent = error instanceof TypeError
      ? "无法连接本机聊天。请检查终端。"
      : error.message;
  } finally {
    busy = false;
    document.querySelectorAll("button").forEach((button) => { button.disabled = false; });
  }
}

start.addEventListener("click", () => perform(async () => {
  renderStatus("正在出题", "通常需要几秒，请稍候。");
  render(await request("/generate"));
}));

batchStart.addEventListener("click", () => perform(async () => {
  render(await request("/batch/start"));
}));

for (const action of ["confirm", "skip"]) {
  byId(`batch-${action}`).addEventListener("click", () => perform(async () => {
    render(await request(`/batch/${action}`, {token: state.batch.preview.token}));
  }));
}
byId("batch-finish").addEventListener("click", () => perform(async () => {
  render(await request("/batch/finish"));
}));
byId("batch-rank").addEventListener("click", () => perform(async () => {
  render(await request("/batch/finish", {rank: true}));
}));
byId("rank-confirm").addEventListener("click", () => perform(async () => {
  render(await request("/batch/finish", {rank: true, rank_token: state.rank_preview.token}));
}));
byId("rank-cancel").addEventListener("click", () => perform(async () => {
  render(await request("/batch/finish", {cancel_rank: true}));
}));
byId("batch-manual").addEventListener("click", () => perform(async () => {
  const ids = Array.from(batchChoices.querySelectorAll("input:checked"), input => input.value);
  if (ids.length > 20) {
    feedback.textContent = "最多选择 20 道题。";
    return;
  }
  render(await request("/batch/finish", {ids}));
}));

paraphrase.addEventListener("click", () => perform(async () => {
  render(await request("/paraphrase/preview"));
}));

byId("paraphrase-confirm").addEventListener("click", () => perform(async () => {
  const previewToken = state.preview.token;
  render(await request("/paraphrase/confirm", {token: previewToken}));
}));

byId("paraphrase-cancel").addEventListener("click", () => perform(async () => {
  render(await request("/paraphrase/cancel"));
}));

function selectedAnswer(question, values) {
  const option = values.get("option");
  if (option === null) return "";
  if (option === "conditional") {
    const reason = values.get("free-answer")?.trim();
    return reason ? `看情况：${reason}` : "";
  }
  return option === "free" ? values.get("free-answer") : question.options[Number(option)];
}

async function submitAnswer(data) {
  const next = await request("/answer", data);
  if (next.code === "note_consent_required") {
    byId("note-consent")?.remove();
    const group = fieldset("长期记忆授权");
    group.id = "note-consent";
    const explanation = document.createElement("p");
    explanation.textContent = `${next.message} 本次要保存：「${data.answer}」。`;
    const grant = document.createElement("button");
    grant.type = "button";
    grant.textContent = "同意并记住这条事实";
    grant.addEventListener("click", () => perform(() => submitAnswer({...data, authorize: true})));
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "quiet";
    cancel.textContent = "取消授权";
    cancel.addEventListener("click", () => perform(async () => {
      const declined = await request("/answer", {index: data.index, action: "decline"});
      group.remove();
      feedback.textContent = declined.message;
    }));
    group.append(explanation, grant, cancel);
    grant.focus();
    return;
  }
  jokeMeaning = null;
  render(next);
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const {question, index} = state;
  const values = new FormData(form);
  const data = {index, action: "save"};
  if (question.kind === "fact") {
    data.answer = values.get("free-answer");
    data.scope = values.get("scope");
  } else if (jokeMeaning !== null) {
    data.answer = jokeMeaning;
    data.permission = values.get("permission");
  } else {
    data.answer = selectedAnswer(question, values);
    if (!data.answer.trim()) {
      feedback.textContent = "请填写回答，或选择不确定或跳过。";
      return;
    }
    if (question.kind === "joke") {
      jokeMeaning = data.answer;
      feedback.textContent = "";
      renderQuestion();
      return;
    }
  }
  perform(() => submitAnswer(data));
});

for (const action of ["skip", "uncertain"]) {
  byId(action).addEventListener("click", () => perform(async () => {
    const next = await request("/answer", {index: state.index, action});
    jokeMeaning = null;
    render(next);
  }));
}

finish.addEventListener("click", () => perform(async () => {
  const result = await request("/finish");
  closed = true;
  clearPrivateView();
  render(result);
}));

function clearPrivateView() {
  clearPreview();
  clearBatch();
  state = undefined;
  jokeMeaning = null;
  fields.replaceChildren();
  byId("context").textContent = "";
  byId("reply").textContent = "";
  byId("ordinary").textContent = "";
  byId("question-title").textContent = "";
  byId("question-history").textContent = "";
  byId("question-source").textContent = "";
  byId("uncertainty").textContent = "";
}

window.addEventListener("pagehide", () => {
  clearPrivateView();
  if (!closed) {
    closed = true;
    renderStatus("本轮校准已结束", "请回到终端继续聊天。");
    finish.hidden = true;
    request("/finish", {}, true).catch(() => {});
  }
});

if (token) {
  perform(async () => render(await request("/state")));
} else {
  renderStatus("此入口已失效", "请回到终端输入 /calibrate-web，打开新的地址。");
  finish.hidden = true;
}
