"use strict";

const $ = (selector) => document.querySelector(selector);
const PAGE_SIZE = 20;
const titles = { chat: "Agent 对话", knowledge: "知识库", tasks: "待办", settings: "模型设置" };
const runLabels = { running: "运行中", completed: "已完成", failed: "失败", max_steps: "达到步数上限", interrupted: "异常中断" };
const toolLabels = {
  search_knowledge: "知识库检索",
  search_web: "联网搜索",
  create_task: "待办写入",
  report_missing_evidence: "证据判断",
  list_tasks: "待办查询",
  get_task: "待办查询",
};
const stepLabels = { succeeded: "成功", rejected: "拒绝", failed: "失败" };
const taskLabels = { pending: "待处理", in_progress: "进行中", completed: "已完成" };
const defaultTrace = "发送消息后，这里会显示模型调用、工具结果和文档引用。";
const sendButton = $('#compose button[type="submit"]');

let view = "chat";
let conversation = null;
let sending = false;
let traceRequest = 0;
const uncertainRequests = new Map();

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function button(text, action, className = "secondary") {
  const node = element("button", className, text);
  node.type = "button";
  node.addEventListener("click", () => runAction(node, action));
  return node;
}

async function api(path, { method = "GET", json, body, signal } = {}) {
  const response = await fetch(path, {
    method,
    signal,
    headers: json === undefined ? {} : { "Content-Type": "application/json" },
    body: json === undefined ? body : JSON.stringify(json),
  });
  if (response.status === 204) return;
  const data = await response.json().catch(() => null);
  if (response.ok && data !== null) return data;
  const detail = data?.detail;
  const reason = Array.isArray(detail)
    ? detail.map((item) => `${item.loc.join(".")}: ${item.msg}`).join("\n")
    : detail?.message || detail || "请检查服务日志后重试。";
  throw Object.assign(new Error(`请求失败（${response.status}） ${reason}`), { status: response.status });
}

function notice(message = "", error = false) {
  const node = $("#notice");
  node.textContent = message;
  node.classList.toggle("error", error);
  node.hidden = !message;
}

async function runAction(control, action) {
  if (control.disabled) return;
  control.disabled = true;
  control.setAttribute("aria-busy", "true");
  notice();
  try {
    await action();
  } catch (error) {
    notice(error.message, true);
  } finally {
    control.removeAttribute("aria-busy");
    control.disabled = false;
  }
}

function onSubmit(selector, action) {
  const form = $(selector);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runAction(form.querySelector('[type="submit"]'), () => action(form));
  });
}

function setRunState(text, error = false) {
  const label = $("#run-state");
  label.textContent = text;
  label.classList.toggle("error", error);
}

function traceText(message) {
  $("#trace").replaceChildren(element("p", "muted", message));
}

function showView(next) {
  view = next;
  $("#page-title").textContent = titles[next];
  for (const name of Object.keys(titles)) {
    $(`#${name}`).hidden = name !== next;
    const tab = $(`[data-view="${name}"]`);
    if (name === next) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  if (next === "knowledge") return documents.load();
  if (next === "tasks") return tasks.load();
  if (next === "settings" && !modelsLoaded) return loadModels();
}

function pagedList({ list, more, url, row, empty }) {
  const target = $(list);
  const moreButton = $(more);
  let offset = 0;
  let generation = 0;

  async function load(append = false) {
    const request = ++generation;
    const pageOffset = append ? offset : 0;
    const path = new URL(url(), location.origin);
    target.setAttribute("aria-busy", "true");
    path.searchParams.set("limit", PAGE_SIZE);
    path.searchParams.set("offset", pageOffset);
    if (!append) {
      target.replaceChildren(element("p", "muted list-state", "加载中…"));
      moreButton.hidden = true;
    }
    try {
      const page = await api(path.pathname + path.search);
      if (request !== generation) return;
      const rows = page.items.map(row);
      if (!append) target.replaceChildren(...rows);
      else target.append(...rows);
      if (!pageOffset && !rows.length) target.append(element("p", "muted list-state", empty));
      offset = pageOffset + rows.length;
      moreButton.hidden = rows.length < PAGE_SIZE;
    } catch (error) {
      if (request !== generation) return;
      if (append) throw error;
      target.replaceChildren(
        element("p", "list-state list-error", error.message),
        button("重新加载", () => load()),
      );
    } finally {
      if (request === generation) target.removeAttribute("aria-busy");
    }
  }

  moreButton.addEventListener("click", () => runAction(moreButton, () => load(true)));
  return { load };
}

function highlightSession() {
  document.querySelectorAll(".session").forEach((node) => {
    if (Number(node.dataset.id) === conversation?.id) node.setAttribute("aria-current", "true");
    else node.removeAttribute("aria-current");
  });
}

function addMessage(role, content, runId, historical = false) {
  $("#welcome").hidden = true;
  const row = element("article", `message ${role}`);
  const header = element("div", "message-header", role === "user" ? "你" : "KnowPilot");
  if (runId) header.append(button(`轨迹 #${runId}`, () => showTrace(runId)));
  row.append(header, element("p", "bubble", content));
  if (historical && role === "assistant" && runId &&
      (/\[(?:D\d+#(?:R\d+#)?C\d+|W\d+)\]/.test(content) || /候选(?:网页|资料)/.test(content))) {
    const sourcesButton = button("查看来源", async () => {
      const run = await api(`/agent-runs/${runId}`);
      sourcesButton.remove();
      appendSources(row, run);
    });
    row.append(sourcesButton);
  }
  $("#messages").append(row);
  scrollChat();
  return row;
}

function scrollChat() {
  if (view === "chat") $("#chat-log").scrollTop = $("#chat-log").scrollHeight;
}

async function annotateInterruptedRuns(item, runRows) {
  let page;
  try {
    page = await api(`/conversations/${item.id}/runs?limit=50`);
  } catch {
    return;
  }
  const latestId = page.items[0]?.id;
  for (const run of page.items) {
    if (run.status !== "interrupted" || !run.error) continue;
    const row = runRows.get(run.id);
    if (!row || row.querySelector(".run-interrupted")) continue;
    const card = element("div", "run-interrupted");
    card.append(element("p", "stream-error", run.error.message || "上一轮执行被异常中断。"));
    if (run.id === latestId && run.request_id) {
      const message = row.querySelector(".bubble")?.textContent || "";
      card.append(button("安全重试并恢复本 Run", () => {
        if (sending) return;
        uncertainRequests.set(item.id, {
          id: run.request_id, message, intent: run.intent || "answer",
        });
        $("#message").value = message;
        setIntent(run.intent || "answer");
        $("#compose").requestSubmit();
      }));
    } else {
      card.append(element("p", "muted", "该轮已结束，可重新发送新的请求。"));
    }
    row.append(card);
  }
}

async function selectSession(item) {
  if (sending) return;
  showView("chat");
  conversation = item;
  sendButton.disabled = true;
  highlightSession();
  $("#chat-title").textContent = item.title;
  setIntent("answer");
  $("#messages").replaceChildren();
  $("#welcome").hidden = true;
  ++traceRequest;
  traceText(defaultTrace);
  setRunState("加载历史");
  let offset = 0;
  const runRows = new Map();
  try {
    while (conversation === item) {
      const page = await api(`/conversations/${item.id}/messages?limit=100&offset=${offset}`);
      if (conversation !== item) return;
      for (const message of page.items) {
        const row = addMessage(message.role, message.content, message.run_id, true);
        if (message.role === "user" && message.run_id) runRows.set(message.run_id, row);
      }
      if (page.items.length < 100) break;
      offset += page.items.length;
    }
    if (conversation === item) {
      await annotateInterruptedRuns(item, runRows);
      if (conversation !== item) return;
      $("#welcome").hidden = $("#messages").childElementCount > 0;
      setRunState("就绪");
    }
  } catch (error) {
    if (conversation === item) {
      setRunState("历史加载失败", true);
      throw error;
    }
  } finally {
    if (conversation === item) sendButton.disabled = false;
  }
}

const sessions = pagedList({
  list: "#sessions", more: "#more-sessions", url: () => "/conversations", empty: "暂无会话",
  row(item) {
    const node = button(item.title, () => selectSession(item), "session");
    node.title = item.title;
    node.dataset.id = item.id;
    if (conversation?.id === item.id) node.setAttribute("aria-current", "true");
    return node;
  },
});

async function previewDocument(id, expectedRevision) {
  const doc = await api(`/documents/${id}`);
  const dialog = $("#document-preview");
  $("#preview-title").textContent = doc.title;
  const info = element("p", "muted", `#${doc.id} · 版本 ${doc.revision} · ${doc.source_name || "页面录入"}`);
  const content = $("#preview-content");
  content.replaceChildren(info);
  if (expectedRevision !== undefined && expectedRevision !== doc.revision) {
    content.append(element("p", "muted", `引用来自版本 ${expectedRevision}，当前展示的是最新版本。`));
  }
  content.append(element("p", "body-text", doc.content));
  const editor = element("details", "paste");
  const errorText = element("p", "dialog-error");
  errorText.hidden = true;
  errorText.setAttribute("role", "alert");
  const form = element("form", "field-stack");
  const title = element("input");
  title.value = doc.title;
  title.maxLength = 160;
  title.required = true;
  const body = element("textarea");
  body.value = doc.content;
  body.rows = 9;
  body.maxLength = 60000;
  body.required = true;
  const titleLabel = element("label", "", "标题");
  titleLabel.append(title);
  const bodyLabel = element("label", "", "正文");
  bodyLabel.append(body);
  const actions = element("div", "actions");
  const save = element("button", "primary", "保存文档");
  save.type = "submit";
  const remove = element("button", "danger", "删除文档");
  remove.type = "button";
  actions.append(save, remove);
  form.append(titleLabel, bodyLabel, errorText, actions);
  editor.append(element("summary", "", "编辑或删除文档"), form);
  content.append(editor);

  async function updateDocument(action) {
    save.disabled = true;
    remove.disabled = true;
    try {
      await dialogAction(errorText, async () => {
        const message = await action();
        dialog.close();
        if (view === "knowledge") {
          $("#hits").replaceChildren();
          await documents.load();
        }
        notice(message);
      });
    } finally {
      save.disabled = false;
      remove.disabled = false;
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void updateDocument(async () => {
      const saved = await api(`/documents/${id}`, {
        method: "PATCH", json: { title: title.value, content: body.value },
      });
      return `「${saved.title}」已保存。`;
    });
  });
  remove.addEventListener("click", () => {
    if (confirm(`删除「${doc.title}」及其索引？`)) {
      void updateDocument(async () => {
        await api(`/documents/${id}`, { method: "DELETE" });
        return `「${doc.title}」已删除。`;
      });
    }
  });
  if (!dialog.open) dialog.showModal();
}

function renderRun(run) {
  const trace = $("#trace");
  trace.replaceChildren(
    element("strong", "", `运行 #${run.id}`),
    element("p", "muted", `${runLabels[run.status] || run.status} · ${run.allow_write ? "允许写入" : "只读"}`),
  );
  if (run.error) trace.append(element("p", "body-text", run.error.message || run.error.code));
  appendSources(trace, run);
  if (run.created_task_ids.length) {
    trace.append(element("h3", "", "创建的待办"));
    for (const id of run.created_task_ids) {
      trace.append(button(`查看待办 #${id}`, () => previewTask(id)));
    }
  }
}

function webSourceLink(citation) {
  const link = element("a", "web-source", `${citation.citation} ${citation.title} · ${citation.domain}`);
  link.href = citation.url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

function appendSources(parent, run) {
  const citedLocal = run.citations || [];
  const knowledge = citedLocal.length ? citedLocal : run.knowledge_candidates || [];
  if (knowledge.length) {
    const local = element("section", "run-sources");
    local.append(element("h3", "", citedLocal.length ? "内部知识库引用" : "内部知识库候选资料"));
    for (const source of knowledge) {
      const name = source.source_name && source.source_name !== source.title ? ` · ${source.source_name}` : "";
      local.append(button(`${source.citation} ${source.title}${name} · 版本 ${source.revision} · 片段 ${source.chunk_index}`,
        () => previewDocument(source.document_id, source.revision)));
    }
    parent.append(local);
  }
  const cited = run.web_citations || [];
  const web = cited.length ? cited : run.web_candidates || [];
  if (web.length) {
    const sources = element("section", "run-sources");
    sources.append(element("h3", "", cited.length ? "公开网页引用" : "检索到的候选网页"));
    for (const source of web) {
      sources.append(webSourceLink(source));
      const evidence = element("details", "source-evidence");
      const published = source.published_at ? ` · 发布 ${source.published_at}` : "";
      const retrieved = new Date(source.retrieved_at).toLocaleDateString();
      evidence.append(
        element("summary", "muted", `来源详情 · 检索 ${retrieved}${published}`),
        element("p", "muted", source.url),
        element("p", "body-text", source.excerpt),
      );
      sources.append(evidence);
    }
    parent.append(sources);
  }
}

function renderRunDetails(row, run, message) {
  const outcome = run.task_outcome;
  const details = element("div", "task-outcome");
  appendSources(row, run);
  if (!outcome) return;
  for (const notice of outcome.notices || []) details.append(element("p", "muted", notice));
  for (const task of outcome.tasks) {
    const date = task.due_on ? ` · 截止 ${task.due_on}` : "";
    details.append(button(`查看 #${task.id} ${task.title}${date}`, () => previewTask(task.id)));
  }
  for (const failure of outcome.failures) {
    const fields = failure.fields.length ? ` 项目：${failure.fields.join("、")}` : "";
    const title = failure.task_title ? `「${failure.task_title}」` : "";
    if (fields || title || outcome.tasks.length) {
      details.append(element("p", "muted", `${title}${failure.reason}${fields}`));
    }
  }
  const prepare = (intent, submit = false) => {
    $("#message").value = message;
    setIntent(intent);
    if (submit) $("#compose").requestSubmit();
    else $("#message").focus();
  };
  const actions = {
    retry: ["重试本次任务", () => prepare(run.intent, true)],
    add_documents: ["补充资料", () => showView("knowledge")],
    direct_task: ["改为直接建待办", () => prepare("direct_task")],
    edit_request: ["修改请求", () => prepare(run.intent)],
  };
  for (const action of outcome.available_actions) {
    if (actions[action]) details.append(button(...actions[action]));
  }
  if (details.childElementCount) row.append(details);
}

function showProgressStep(step) {
  if (!step) return;
  const name = step.kind === "model" ? "模型调用" : toolLabels[step.tool_name] || "工具调用";
  const status = step.status === "succeeded" ? "" : stepLabels[step.status] || "";
  setRunState(`运行中 · ${name}${status}`);
}

function showProgress(run) {
  showProgressStep(run.latest_step);
}

function monitorRun(path, handlers) {
  const events = new EventSource(`${path}/events`);
  const listen = (name, action) => events.addEventListener(name, event => {
    if (typeof event.data !== "string") return;
    try {
      action(JSON.parse(event.data));
    } catch {
      // 忽略无法解析的单条事件，连接仍可继续消费后续增量。
    }
  });
  listen("text_delta", handlers.text);
  listen("text_reset", handlers.reset);
  listen("tool_started", handlers.toolStarted);
  listen("tool_finished", handlers.toolFinished);
  listen("progress", showProgressStep);
  listen("heartbeat", handlers.heartbeat);
  listen("error", handlers.serverError);
  listen("done", run => {
    handlers.done(run);
    events.close();
  });
  events.addEventListener("stream_end", () => events.close());
  events.addEventListener("error", event => {
    // 服务端业务错误事件带 data；这里只处理浏览器连接层错误。
    if (typeof event.data !== "string") handlers.connectionError?.();
  });
  return events;
}

async function waitForRun(path, run) {
  for (let attempt = 0; run.status === "running" && attempt < 120; attempt++) {
    showProgress(run);
    await new Promise(resolve => setTimeout(resolve, 1200));
    run = await api(path);
  }
  if (run.status === "running") throw new Error("服务端仍在处理。本次提交可继续查询。");
  return run;
}

async function showTrace(id, initialRun) {
  const request = ++traceRequest;
  if (!initialRun) traceText("加载执行轨迹…");
  try {
    const run = initialRun || await api(`/agent-runs/${id}`);
    if (request !== traceRequest) return;
    renderRun(run);
    const steps = await api(`/agent-runs/${id}/steps`);
    if (request !== traceRequest) return;
    const trace = $("#trace");
    trace.append(element("h3", "", "模型与工具步骤"));
    if (!steps.length) trace.append(element("p", "muted", "暂无步骤。"));
    for (const step of steps) {
      const name = step.kind === "model" ? "模型调用" : step.tool_name || "工具调用";
      const card = element("details", "step");
      card.append(element("summary", "", `${step.sequence}. ${name} · ${stepLabels[step.status] || step.status} · ${step.duration_ms} ms`));
      for (const [label, detail] of [["参数", step.arguments], ["结果", step.result], ["错误", step.error], ["Token 用量", step.token_usage]]) {
        if (detail !== null) card.append(element("pre", "", label + "\n" + JSON.stringify(detail, null, 2)));
      }
      trace.append(card);
    }
  } catch (error) {
    if (request === traceRequest) $("#trace").append(element("p", "muted", error.message));
  }
}

function assistantPlaceholder() {
  $("#welcome").hidden = true;
  const row = element("article", "message assistant streaming");
  const header = element("div", "message-header", "KnowPilot");
  const status = element("p", "stream-status", "正在连接模型…");
  const bubble = element("p", "bubble", "");
  row.append(header, status, bubble);
  $("#messages").append(row);
  scrollChat();
  return { row, header, bubble, status, text: "", finalized: false, done: false };
}

function finalizeAssistant(placeholder, run, pending, message) {
  if (!placeholder || placeholder.done) return;
  placeholder.done = true;
  const answer = run.answer || "";
  placeholder.bubble.textContent = answer;
  placeholder.status.remove();
  placeholder.row.classList.remove("streaming");
  placeholder.row.classList.add("finished");
  if (!placeholder.header.querySelector("button")) {
    placeholder.header.append(button(`轨迹 #${run.id}`, () => showTrace(run.id)));
  }
  if (pending && !pending.querySelector(".message-header button")) {
    pending.querySelector(".message-header").append(button(`轨迹 #${run.id}`, () => showTrace(run.id)));
  }
  if (run.error && run.status !== "completed") {
    placeholder.row.append(element("p", "stream-error", run.error.message || run.error.code));
  }
  if (answer || run.task_outcome || run.citations?.length || run.web_citations?.length) {
    renderRunDetails(placeholder.row, run, message);
  }
  if (run.error && !run.task_outcome) notice(run.error.message || run.error.code, true);
  const taskState = run.task_outcome?.status;
  const labels = { created: "已创建待办", partial: "部分完成", not_created: "未创建待办" };
  setRunState(labels[taskState] || runLabels[run.status] || run.status,
    taskState ? taskState === "not_created" : run.status !== "completed");
  scrollChat();
  void showTrace(run.id, run);
  if (run.created_task_ids?.length) void tasks.load().catch(() => {});
}

async function submitMessage() {
  const input = $("#message");
  const mode = $("#compose-mode");
  const message = input.value.trim();
  if (!message) throw new Error("请输入消息。");
  const intent = $('input[name="intent"]:checked').value;
  const allowWrite = intent !== "answer";
  sending = true;
  input.readOnly = true;
  mode.disabled = true;
  $("#new-session").disabled = true;
  let pending;
  let placeholder;
  let requestId;
  let requestPath;
  let monitor;
  let settled = false;
  let streamError = null;
  ++traceRequest;
  const finish = (run) => {
    if (settled) return;
    settled = true;
    finalizeAssistant(placeholder, run, pending, message);
  };
  try {
    if (!conversation) {
      conversation = await api("/conversations", { method: "POST", json: { title: Array.from(message).slice(0, 36).join("") } });
      $("#chat-title").textContent = conversation.title;
      void sessions.load();
    }
    pending = addMessage("user", message);
    // 发送后立即出现助手占位，后续只追加服务端真实 SSE 增量。
    placeholder = assistantPlaceholder();
    setRunState(intent === "direct_task" ? "正在处理待办" : "等待模型响应");
    traceText("等待 Agent 返回执行结果…");
    const path = `/conversations/${conversation.id}/runs`;
    const previous = uncertainRequests.get(conversation.id);
    requestId = previous?.message === message && previous.intent === intent
      ? previous.id : crypto.randomUUID();
    uncertainRequests.set(conversation.id, { id: requestId, message, intent });
    requestPath = `${path}/by-request/${requestId}`;
    monitor = monitorRun(requestPath, {
      text(data) {
        if (typeof data.text !== "string") return;
        placeholder.text += data.text;
        placeholder.bubble.textContent = placeholder.text;
        placeholder.status.textContent = "正在生成回答…";
        placeholder.row.classList.add("streaming");
        scrollChat();
      },
      reset() {
        placeholder.text = "";
        placeholder.bubble.textContent = "";
      },
      toolStarted(data) {
        const label = toolLabels[data.tool_name] || "工具调用";
        placeholder.status.textContent = `正在执行：${label}`;
        setRunState(`运行中 · ${label}`);
      },
      toolFinished(data) {
        const label = toolLabels[data.tool_name] || "工具调用";
        placeholder.status.textContent = data.error
          ? `${label}失败：${data.error.message || data.error.code}`
          : `已完成：${label}`;
      },
      heartbeat() {},
      serverError(data) {
        streamError = data;
        placeholder.status.textContent = data.message || data.code || "执行出错";
      },
      done(run) {
        finish(run);
      },
      connectionError() {
        if (!settled) placeholder.status.textContent = "连接中断，正在确认结果…";
      },
    });
    const response = await api(path, {
      method: "POST", json: {
        message, allow_write: allowWrite, intent, request_id: requestId,
      },
    }).catch(async (error) => {
      // 网络或 5xx 不代表 Run 未创建。用同一请求编号查询服务端结果。
      if (error.status && error.status < 500) throw error;
      try {
        return await api(requestPath);
      } catch {
        throw error;
      }
    });
    const run = await waitForRun(requestPath, response);
    finish(run);
    uncertainRequests.delete(conversation.id);
    input.value = "";
  } catch (error) {
    if (settled) {
      // SSE 已确认完成，POST 连接错误不应把已完成的消息判为失败。
      input.value = "";
      return;
    }
    if (placeholder) {
      placeholder.status.textContent = streamError?.message || "连接中断，结果待确认";
      placeholder.row.classList.remove("streaming");
      const recover = button("查询本次结果", async () => {
        try {
          const run = await api(requestPath);
          if (run.status === "running") {
            notice("任务仍在执行，请稍后再查询。");
            return;
          }
          uncertainRequests.delete(conversation.id);
          finish(run);
          recover.remove();
        } catch (failure) {
          notice(failure.message, true);
        }
      });
      placeholder.row.append(recover);
    }
    if (requestId && error.status && error.status < 500) uncertainRequests.delete(conversation.id);
    setRunState("未取得响应", true);
    traceText("连接中断。可用同一操作重试，服务端会按请求编号恢复或复用结果。");
    $("#welcome").hidden = $("#messages").childElementCount > 0;
    throw error;
  } finally {
    monitor?.close();
    sending = false;
    input.readOnly = false;
    if (!input.value) setIntent("answer");
    mode.disabled = false;
    $("#new-session").disabled = false;
  }
}

onSubmit("#compose", submitMessage);

const documents = pagedList({
  list: "#documents", more: "#more-documents",
  url: () => `/documents?${new URLSearchParams({ keyword: $("#keyword").value.trim() })}`,
  empty: "当前没有匹配的文档。",
  row(doc) {
    const card = element("article", "resource");
    card.append(
      button(doc.title, () => previewDocument(doc.id), "secondary resource-title"),
      element("small", "", `#${doc.id} · 版本 ${doc.revision} · ${doc.source_name || doc.format}`),
    );
    if (doc.needs_reindex) {
      const actions = element("div", "actions");
      actions.append(
        element("span", "tag error", "索引待更新"),
        button("重建索引", async () => {
          await api(`/documents/${doc.id}/reindex`, { method: "POST" });
          await documents.load();
          notice(`「${doc.title}」索引已更新。`);
        }),
      );
      card.append(actions);
    }
    return card;
  },
});

const tasks = pagedList({
  list: "#task-list", more: "#more-tasks",
  url: () => $("#task-filter").value ? `/tasks?status=${$("#task-filter").value}` : "/tasks",
  empty: "当前没有匹配的待办。",
  row(task) {
    const card = element("article", "resource");
    const status = element("select");
    status.setAttribute("aria-label", `待办 #${task.id} 的状态`);
    for (const [value, label] of Object.entries(taskLabels)) status.add(new Option(label, value));
    status.value = task.status;
    status.addEventListener("change", () => runAction(status, async () => {
      try {
        const saved = await api(`/tasks/${task.id}`, { method: "PATCH", json: { status: status.value } });
        task.status = saved.status;
        statusTag.dataset.taskState = task.status;
        statusTag.textContent = taskLabels[task.status];
        if ($("#task-filter").value) await tasks.load();
        notice(`待办 #${task.id} 已更新。`);
      } finally {
        status.value = task.status;
      }
    }));
    const heading = element("div", "resource-heading");
    const statusTag = element("span", "tag", taskLabels[task.status]);
    statusTag.dataset.taskState = task.status;
    heading.append(button(`#${task.id} ${task.title}`, () => previewTask(task.id), "secondary resource-title"), statusTag);
    card.append(heading);
    if (task.due_on) card.append(element("small", "", `截止 ${task.due_on}`));
    if (task.description) card.append(element("p", "body-text", task.description));
    card.append(status);
    return card;
  },
});

for (const tab of document.querySelectorAll("[data-view]")) {
  tab.addEventListener("click", () => {
    notice();
    void Promise.resolve(showView(tab.dataset.view)).catch(error => notice(error.message, true));
  });
}
for (const prompt of document.querySelectorAll("[data-prompt]")) {
  prompt.addEventListener("click", () => {
    if (sending) return;
    setIntent(prompt.dataset.intent || "answer");
    $("#message").value = prompt.dataset.prompt;
    $("#message").focus();
  });
}

const newSession = $("#new-session");
newSession.addEventListener("click", () => runAction(newSession, async () => {
  if (sending) return;
  showView("chat");
  conversation = null;
  sendButton.disabled = false;
  highlightSession();
  ++traceRequest;
  traceText(defaultTrace);
  $("#chat-title").textContent = "新对话";
  $("#messages").replaceChildren();
  $("#welcome").hidden = false;
  $("#message").value = "";
  setIntent("answer");
  setRunState("就绪");
  $("#message").focus();
}));

let importingDemo = false;
const demoButtons = [$("#load-example"), $("#load-demo-knowledge")];
async function importDemoKnowledge() {
  if (importingDemo) return;
  importingDemo = true;
  for (const control of demoButtons) control.disabled = true;
  const status = $("#demo-import-status");
  let completed = 0;
  let total = 0;
  const counts = { created: 0, skipped: 0, reindexed: 0, preserved: 0 };
  try {
    status.textContent = "正在读取演示资料…";
    const samples = await api("/demo-knowledge/documents");
    total = samples.length;
    const existing = new Map();
    for (let offset = 0; ; offset += 100) {
      const page = await api(`/documents?limit=100&offset=${offset}`);
      for (const doc of page.items) {
        if (!doc.source_name) continue;
        if (!existing.has(doc.source_name)) existing.set(doc.source_name, []);
        existing.get(doc.source_name).push(doc);
      }
      if (page.items.length < 100) break;
    }
    for (const sample of samples) {
      const progress = `[${completed + 1}/${total}] 正在索引「${sample.title}」`;
      status.textContent = progress;
      notice(progress);
      const matches = existing.get(sample.source_name) || [];
      if (matches.length > 1) throw new Error(`来源 ${sample.source_name} 存在重复记录，请先核对。`);
      const summary = matches[0];
      if (summary) {
        const doc = await api(`/documents/${summary.id}`);
        if (doc.title !== sample.title || doc.content !== sample.content || doc.format !== sample.format) {
          counts.preserved += 1;
        } else if (summary.needs_reindex) {
          await api(`/documents/${summary.id}/reindex`, { method: "POST" });
          counts.reindexed += 1;
        } else {
          counts.skipped += 1;
        }
      } else {
        const form = new FormData();
        form.set("file", new File([sample.content], sample.source_name, { type: "text/markdown" }));
        form.set("title", sample.title);
        await api("/documents/upload", { method: "POST", body: form });
        counts.created += 1;
      }
      completed += 1;
    }
    const result = `演示资料处理完成：新增 ${counts.created} 篇，已有 ${counts.skipped} 篇，重建索引 ${counts.reindexed} 篇，保留手动修改 ${counts.preserved} 篇。`;
    status.textContent = result;
    notice(result);
    if (view === "knowledge") {
      $("#keyword").value = "";
      await documents.load();
    }
  } catch (error) {
    status.textContent = `已完成 ${completed}/${total} 篇。${error.message} 已完成的文档保留，可再次点击继续。`;
    throw new Error(status.textContent);
  } finally {
    importingDemo = false;
    for (const control of demoButtons) control.disabled = false;
  }
}
for (const control of demoButtons) {
  control.addEventListener("click", () => runAction(control, importDemoKnowledge));
}

onSubmit("#document-filter", () => documents.load());
onSubmit("#upload", async (form) => {
  const doc = await api("/documents/upload", { method: "POST", body: new FormData(form) });
  form.reset();
  $("#keyword").value = "";
  await documents.load();
  notice(`已上传并索引「${doc.title}」。`);
});
onSubmit("#paste-document", async (form) => {
  const doc = await api("/documents", {
    method: "POST", json: { ...Object.fromEntries(new FormData(form)), format: "markdown" },
  });
  form.reset();
  $("#keyword").value = "";
  await documents.load();
  notice(`已保存并索引「${doc.title}」。`);
});
onSubmit("#search", async () => {
  const q = $("#query").value.trim();
  if (!q) throw new Error("请输入检索问题。");
  const results = $("#hits");
  results.replaceChildren(element("p", "muted", "检索中…"));
  try {
    const hits = await api(`/documents/search?${new URLSearchParams({ q })}`);
    results.replaceChildren();
    if (!hits.length) results.append(element("p", "muted", "没有找到相关片段。"));
    for (const hit of hits) {
      const card = element("article", "resource");
      const score = hit.similarity === null ? "关键词命中" : `余弦相似度 ${hit.similarity.toFixed(3)}`;
      card.append(
        button(hit.title, () => previewDocument(hit.document_id, hit.revision)),
        element("small", "", `${hit.citation} · ${score}`),
        element("p", "body-text", hit.excerpt),
      );
      results.append(card);
    }
  } catch (error) {
    results.replaceChildren();
    throw error;
  }
});

$("#task-filter").addEventListener("change", () => tasks.load());
onSubmit("#create-task", async (form) => {
  const task = await api("/tasks", { method: "POST", json: taskFormPayload(form) });
  form.reset();
  $("#task-filter").value = "";
  await tasks.load();
  notice(`待办 #${task.id} 已创建。`);
});

void sessions.load();
api("/health").then(() => {
  $("#connection").textContent = "API 在线";
}).catch(() => {
  $("#connection").textContent = "API 不可用";
  $("#connection").classList.add("error");
});

function setIntent(intent) {
  $(`input[name="intent"][value="${intent}"]`).checked = true;
  updateIntent();
}

function updateIntent() {
  const intent = $('input[name="intent"]:checked').value;
  const modes = {
    answer: ["查资料时先查知识库，公开问题未命中会自动补查。", "发送 ↑"],
    direct_task: ["写明要做的事，日期可选。例如「2027 年 1 月 1 日买苹果」。", "创建待办 ↑"],
    knowledge_task: ["事项明确时直接创建，需要资料时先检索。", "创建待办 ↑"],
  };
  [$("#mode-hint").textContent, sendButton.textContent] = modes[intent];
}

$("#compose-mode").addEventListener("change", updateIntent);
$("#open-knowledge").addEventListener("click", () => showView("knowledge"));

function dialogError(node, message = "") {
  node.textContent = message;
  node.hidden = !message;
}

async function dialogAction(node, action) {
  dialogError(node);
  try {
    await action();
  } catch (error) {
    dialogError(node, error.message);
  }
}

let taskInEditor = null;
const taskEditor = $("#edit-task");
const taskEditorError = $("#task-editor-error");

async function previewTask(id) {
  const task = await api(`/tasks/${id}`);
  taskInEditor = task.id;
  $("#task-editor-title").textContent = `待办 #${id}`;
  for (const field of ["title", "status", "description", "due_on"]) {
    taskEditor.elements[field].value = task[field] ?? "";
  }
  dialogError(taskEditorError);
  if (!$("#task-editor").open) $("#task-editor").showModal();
}

async function updateTaskFromDialog(action) {
  const id = taskInEditor;
  const controls = [...taskEditor.querySelectorAll("button")];
  controls.forEach(control => control.disabled = true);
  try {
    await dialogAction(taskEditorError, async () => {
      const label = await action(id);
      $("#task-editor").close();
      if (view === "tasks") await tasks.load();
      notice(label);
    });
  } finally {
    controls.forEach(control => control.disabled = false);
  }
}

taskEditor.addEventListener("submit", (event) => {
  event.preventDefault();
  void updateTaskFromDialog(async (id) => {
    await api(`/tasks/${id}`, { method: "PATCH", json: taskFormPayload(taskEditor) });
    return `待办 #${id} 已更新。`;
  });
});

function taskFormPayload(form) {
  const payload = Object.fromEntries(new FormData(form));
  payload.due_on = payload.due_on || null;
  return payload;
}

$("#delete-task").addEventListener("click", () => {
  if (!confirm(`删除待办 #${taskInEditor}？`)) return;
  void updateTaskFromDialog(async (id) => {
    await api(`/tasks/${id}`, { method: "DELETE" });
    return `待办 #${id} 已删除。`;
  });
});

const modelsForm = $("#models-form");
const channels = ["chat", "embedding"];
const modelsTest = $("#test-models");
const modelTestButtons = [modelsTest, ...modelsForm.querySelectorAll("[data-test-channel]")];
const modelsSave = modelsForm.querySelector('[type="submit"]');
const preset = $("#siliconflow");
let savedSearch = null;
let modelsLoaded = false;
let loadingModels;

function field(name) {
  return modelsForm.elements[name];
}

function updateCredentialFields() {
  for (const name of channels) {
    const real = field(`${name}-provider`).value === "openai";
    $(`[data-channel="${name}"] [data-credentials]`).hidden = !real;
    for (const key of ["url", "model", "key"]) field(`${name}-${key}`).disabled = !real;
  }
  const reuse = field("reuse-key").checked && field("chat-provider").value === "openai";
  if (field("embedding-provider").value === "openai") field("embedding-key").disabled = reuse;
  updateEmbeddingHint();
}

function updateEmbeddingHint() {
  const input = field("embedding-model");
  const hint = $("#embedding-model-note");
  const chatModel = /^deepseek-ai\/deepseek-v4\.1-flash(?:$|-)/i.test(input.value.trim());
  hint.classList.toggle("field-warning", chatModel);
  hint.firstChild.textContent = chatModel
    ? "DeepSeek-V4.1-Flash 是对话模型。请改为向量模型，例如 "
    : "填写 Embeddings 模型，例如硅基流动的 ";
}

function renderModels(data) {
  for (const name of channels) {
    const config = data[name];
    field(`${name}-provider`).value = config.provider;
    field(`${name}-url`).value = config.base_url;
    field(`${name}-model`).value = config.model;
    const key = field(`${name}-key`);
    key.value = "";
    key.placeholder = config.has_api_key ? "已设置，留空保留" : "输入 API Key";
  }
  field("reuse-key").checked = false;
  savedSearch = data.web_search;
  field("web-key").value = "";
  field("web-key").placeholder = savedSearch.provider === "tavily"
    ? "当前使用 Tavily，填入千帆 Key 可切换"
    : savedSearch.has_api_key ? "已设置，留空保留" : "输入百度千帆 API Key";
  updateCredentialFields();
  const badge = $("#model-badge");
  badge.textContent = data.chat.provider === "mock" ? "Mock 演示" : data.chat.model;
  badge.title = badge.textContent;
  badge.hidden = false;
}

function loadModels() {
  if (loadingModels) return loadingModels;
  loadingModels = api("/model-settings").then(data => {
    renderModels(data);
    modelsLoaded = true;
    modelTestButtons.forEach(control => { control.disabled = false; });
    modelsSave.disabled = false;
  }).finally(() => {
    loadingModels = null;
  });
  return loadingModels;
}

function modelPayload() {
  const data = {};
  for (const name of channels) {
    data[name] = {
      provider: field(`${name}-provider`).value,
      base_url: field(`${name}-url`).value.trim(),
      model: field(`${name}-model`).value.trim(),
      api_key: field(`${name}-key`).disabled ? null : field(`${name}-key`).value.trim() || null,
    };
  }
  data.reuse_chat_key = field("reuse-key").checked && data.embedding.provider === "openai";
  const webKey = field("web-key").value.trim();
  data.web_search = {
    provider: webKey ? "baidu" : savedSearch.provider,
    api_key: webKey || null,
    limit: savedSearch.limit,
    timeout_seconds: savedSearch.timeout_seconds,
  };
  return data;
}

modelsForm.addEventListener("change", updateCredentialFields);
field("embedding-model").addEventListener("input", updateEmbeddingHint);
preset.addEventListener("click", () => {
  if (!modelsLoaded) {
    void loadModels().then(() => preset.click()).catch(error => notice(error.message, true));
    return;
  }
  for (const name of channels) {
    field(`${name}-provider`).value = "openai";
    field(`${name}-url`).value = "https://api.siliconflow.cn/v1";
    field(`${name}-key`).value = "";
  }
  field("chat-model").value = "";
  field("embedding-model").value = "BAAI/bge-large-zh-v1.5";
  field("reuse-key").checked = true;
  updateCredentialFields();
  field("chat-model").focus();
});

onSubmit("#models-form", async () => {
  if (!modelsLoaded) return;
  modelTestButtons.forEach(control => { control.disabled = true; });
  try {
    const data = await api("/model-settings", { method: "PUT", json: modelPayload() });
    renderModels(data);
    notice("模型配置已保存，新请求会使用此配置。");
  } finally {
    modelTestButtons.forEach(control => { control.disabled = false; });
  }
});

const modelLabels = { chat: "对话模型", embedding: "向量模型", web_search: "联网搜索" };

function showModelResult(channel, message, state) {
  const node = $(`[data-test-result="${channel}"]`);
  node.textContent = message;
  node.dataset.state = state;
  node.hidden = false;
}

async function testChannel(channel, payload) {
  showModelResult(channel, "测试中…", "pending");
  try {
    const result = await api(`/model-settings/test?channel=${channel}`, { method: "POST", json: payload });
    showModelResult(channel, result[channel], "ok");
    return result[channel];
  } catch (error) {
    showModelResult(channel, error.message, "error");
    throw error;
  }
}

for (const control of modelTestButtons) {
  control.addEventListener("click", () => runAction(control, async () => {
    const payload = modelPayload();
    const targets = control.dataset.testChannel ? [control.dataset.testChannel]
      : payload.web_search.provider !== "disabled" ? [...channels, "web_search"] : channels;
    // Keep the tested fields stable while their results are pending.
    const editable = [...modelsForm.querySelectorAll("input, select")].filter(field => !field.disabled);
    editable.forEach(field => { field.disabled = true; });
    modelTestButtons.forEach(item => { item.disabled = true; });
    modelsSave.disabled = true;
    preset.disabled = true;
    try {
      const results = await Promise.allSettled(targets.map(channel => testChannel(channel, payload)));
      const summary = results.map((result, index) =>
        `${modelLabels[targets[index]]}：${result.status === "fulfilled" ? result.value : "失败，详见该模型下方"}`
      );
      notice(summary.join(" · "), results.some(result => result.status === "rejected"));
    } finally {
      editable.forEach(field => { field.disabled = false; });
      modelTestButtons.forEach(item => { item.disabled = false; });
      modelsSave.disabled = false;
      preset.disabled = false;
    }
  }));
}

modelsForm.addEventListener("input", () => {
  modelsForm.querySelectorAll("[data-test-result]").forEach(node => { node.hidden = true; });
});

void loadModels().catch(() => {});
