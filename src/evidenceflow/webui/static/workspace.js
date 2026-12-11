/* 聊天工作台的会话状态、请求生命周期和证据联动。 */
import { createAnswerPlayback } from "./answer-playback.js";
import { initContextMeter, renderModelUsage } from "./context-meter.js?v=tool-usage-row";
import { initLibrary } from "./library.js";
import { BUDGET_LABELS, budgetValue, initAgentSettings, workbenchPreferences } from "./settings.js";
import { initSlashCommands } from "./slash-commands.js";
import {
  action, askStream, byId, duration, element, emptyState, formatCount, icon,
  json, pageRange, passageCard, postJSON, renderMarkdown, request,
} from "./ui.js";

const THREAD_KEY = "evidenceflow.thread.v1.";
const ACTIVE_KEY = "evidenceflow.active-thread.v1";
const workspace = byId("workspace");
const question = byId("question");
const chatScroll = byId("chat-scroll");
const evidenceContent = byId("evidence-content");
const medium = matchMedia("(max-width: 1100px)");
const phone = matchMedia("(max-width: 740px)");
const threadDate = new Intl.DateTimeFormat("zh-CN", { month: "short", day: "numeric" });

let threads = readHistory();
let thread = threads.find((item) => item.id === lastOpened()) ?? threads[0] ?? newThread();
const savedThreads = new Map();
const loadedHistory = new WeakSet();
const loadingHistory = new WeakSet();
let historyRequest = 0;
let view = "chat";
let evidenceTab = "citations";
let evidenceOpen = true;
let drawer = null;
let running = null;
let modelCatalog = null;
let citation = null;
let dialogAction = null;
let toastTimer;
const contextMeter = initContextMeter();
const slashMenu = initSlashCommands(question, byId("slash-commands"), [
  { name: "compact", description: "压缩当前对话的模型上下文", run: compactCurrentThread },
  { name: "new", description: "新建对话", run: () => openCommandView("new-chat") },
  { name: "search", description: "跳过证据复用，重新检索本轮问题", argument: true, run: searchCommand },
  { name: "library", description: "打开论文库", run: () => openCommandView("nav-library") },
  { name: "settings", description: "打开 Agent 设置", run: () => openCommandView("nav-settings") },
], toast);
// 答文预览只在当前页面内保存，刷新时从运行中的 SSE 任务重新取得。
const answerPreviews = new WeakMap();

function showAnswerPreview(owner, turn, text) {
  answerPreviews.set(turn, text);
  if (thread !== owner) return;
  const container = byId("turn-" + turn.id)?.querySelector(".answer-preview");
  if (!container) return;
  const nearBottom = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight < 30;
  container.querySelector(".answer-preview-text").textContent = text;
  container.hidden = !text;
  if (nearBottom) chatScroll.scrollTop = chatScroll.scrollHeight;
}

function newThread() {
  return { id: crypto.randomUUID(), title: "", turns: [], updated: Date.now(), evidence: null, draft: "" };
}

function interrupted(steps, error) {
  return {
    status: "failed", answer: "", sources: [], error,
    steps: steps.map((step) => step.phase === "started" ? { ...step, phase: "interrupted", detail: "中断" } : step),
  };
}

function readHistory() {
  const saved = [];
  try {
    for (let index = 0; index < localStorage.length; index += 1) {
      const key = localStorage.key(index);
      if (!key.startsWith(THREAD_KEY)) continue;
      let data;
      try {
        data = JSON.parse(localStorage.getItem(key));
      } catch {
        continue;
      }
      if (data?.id !== key.slice(THREAD_KEY.length) || !Array.isArray(data.turns)) continue;
      data.settings = workbenchPreferences(data.settings);
      if (data.pendingFollowUp) data.pendingFollowUp.settings = workbenchPreferences(data.pendingFollowUp.settings);
      // 有任务编号的回合可以重新订阅；尚未获得编号的旧请求需要重新发送。
      for (const turn of data.turns) {
        turn.steps = turn.result?.steps ?? [];
        if (!turn.result && !turn.runId) {
          turn.result = interrupted(turn.steps, "页面已重新打开，本轮连接已中断。");
        }
      }
      saved.push({ ...data, draft: "" });
    }
  } catch {
    // 禁用浏览器存储时仍可使用当前页面。
  }
  return saved.sort((a, b) => b.updated - a.updated);
}

function lastOpened() {
  try {
    return sessionStorage.getItem(ACTIVE_KEY);
  } catch {
    return null;
  }
}

function persist(item) {
  // 已落盘答文只从服务端读取，避免各端口产生独立的聊天副本。
  try {
    const { draft, draftScope, turns, ...data } = item;
    localStorage.setItem(THREAD_KEY + item.id, JSON.stringify({ ...data, turns: turns.filter((turn) => !turn.saved) }));
  } catch {
    toast("浏览器无法保存对话，最近更改仅保留在当前页。");
  }
}

function titleOf(item) {
  const first = item.turns[0]?.query ?? savedThreads.get(item.id)?.queries[0];
  return item.title || first?.replace(/\s+/g, " ").slice(0, 70) || "新对话";
}

function forgetThread(id) {
  savedThreads.delete(id);
  threads = threads.filter((item) => item.id !== id);
  try {
    localStorage.removeItem(THREAD_KEY + id);
    if (lastOpened() === id) sessionStorage.removeItem(ACTIVE_KEY);
  } catch {
    // 浏览器禁用存储时，页面内的会话仍能立即清除。
  }
}

async function loadHistory() {
  const initial = thread;
  const requestId = ++historyRequest;
  try {
    const summaries = await json("/api/conversations");
    if (requestId !== historyRequest) return;
    savedThreads.clear();
    for (const summary of summaries) savedThreads.set(summary.id, summary);
    // 服务端为会话历史的事实来源。兼容升级前只在浏览器标记成功的会话。
    const removed = threads.filter((item) => item !== running?.thread && !savedThreads.has(item.id) &&
      (item.serverSaved || item.turns.some((turn) => ["answered", "insufficient_context"].includes(turn.result?.status))));
    for (const item of removed) forgetThread(item.id);
    const local = new Map(threads.map((item) => [item.id, item]));
    for (const summary of summaries) {
      const item = local.get(summary.id);
      if (item) {
        item.serverSaved = true;
        item.title = summary.title || item.title;
        item.updated = Math.max(item.updated, summary.updated);
      } else {
        threads.push({ id: summary.id, title: summary.title, updated: summary.updated,
          turns: [], draft: "", serverSaved: true });
      }
    }
    threads.sort((a, b) => b.updated - a.updated);
    showHistory();
    if (removed.includes(thread)) {
      openThread(threads[0] ?? newThread());
    } else if (thread === initial && !threads.includes(thread) && !question.value && view === "chat" && threads[0]) {
      openThread(threads[0]);
    } else {
      await loadSavedTurns(thread);
    }
  } catch (error) {
    toast(error.message || "无法加载服务端会话历史。");
  }
}

async function loadSavedTurns(item) {
  if (!savedThreads.has(item.id) || loadedHistory.has(item) || loadingHistory.has(item) || running?.thread === item) return;
  loadingHistory.add(item);
  if (thread === item) showComposer();
  try {
    const archived = await json(`/api/conversations/${item.id}`);
    if (!threads.includes(item)) return;
    if (!archived.length) {
      // 会话在列表加载后被另一端删除时，不能用旧浏览器缓存重新显示它。
      forgetThread(item.id);
      if (thread === item) openThread(threads[0] ?? newThread());
      else showHistory();
      return;
    }
    // 保留原端口已有的界面状态与未落盘轮次，服务端终态覆盖过期的本地运行结果。
    const local = new Map(item.turns.map((turn) => [turn.id, turn]));
    const merged = new Map(archived.map((turn) => [turn.id, { ...local.get(turn.id), ...turn, saved: true }]));
    for (const [id, turn] of local) {
      if (!merged.has(id)) merged.set(id, turn);
    }
    item.turns = [...merged.values()];
    loadedHistory.add(item);
    persist(item);
  } catch (error) {
    toast(error.message || "无法加载该会话的问答记录。");
  } finally {
    loadingHistory.delete(item);
    if (thread === item) {
      showChat({ toEnd: true });
      showEvidence();
    }
  }
}

function toast(message) {
  clearTimeout(toastTimer);
  byId("toast").textContent = message;
  byId("toast").hidden = false;
  toastTimer = setTimeout(() => { byId("toast").hidden = true; }, 3400);
}

function showHistory() {
  const term = byId("thread-search").value.trim().toLowerCase();
  const history = byId("history-list");
  const matching = threads.filter((item) => {
    const queries = savedThreads.get(item.id)?.queries ?? [];
    return [titleOf(item), ...queries, ...item.turns.map((turn) => turn.query)]
      .some((text) => text.toLowerCase().includes(term));
  });
  history.replaceChildren();
  if (!matching.length) {
    history.append(element("li", "list-empty", term ? "未找到匹配的对话。" : "暂无已保存的对话。"));
  }
  for (const item of matching) {
    const label = element("span");
    label.append(element("strong", "", titleOf(item)), element("small", "", threadDate.format(item.updated)));
    const button = action("", "messages", "thread-item", () => openThread(item));
    button.append(label);
    button.title = titleOf(item);
    if (item === thread) button.setAttribute("aria-current", "true");
    const row = element("li", "thread-row");
    const remove = action("", "trash", "icon-button thread-delete", () => threadDialog("delete", item));
    remove.title = "删除对话";
    remove.setAttribute("aria-label", "删除对话 · " + titleOf(item));
    remove.disabled = running?.thread === item;
    row.append(button, remove);
    history.append(row);
  }
}

function visibleEvidence() {
  return view === "chat" && (medium.matches ? drawer === "evidence" : evidenceOpen);
}

function chrome() {
  const hasDrawer = drawer !== null;
  workspace.dataset.view = view;
  workspace.dataset.evidence = evidenceOpen ? "open" : "closed";
  workspace.dataset.drawer = drawer ?? "";
  byId("drawer-backdrop").hidden = !hasDrawer;
  byId("open-history").setAttribute("aria-expanded", String(drawer === "history"));
  byId("toggle-evidence").hidden = view !== "chat";
  byId("toggle-evidence").setAttribute("aria-expanded", String(visibleEvidence()));
  byId("chat-screen").hidden = view !== "chat";
  byId("library-screen").hidden = view !== "library";
  byId("settings-screen").hidden = view !== "settings";
  for (const name of ["chat", "library", "settings"]) {
    const button = byId("nav-" + name);
    if (name === view) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  document.querySelector(".main-pane").inert = hasDrawer;
  byId("sidebar").inert = drawer === "evidence" || (phone.matches && drawer !== "history");
  byId("evidence").inert = !visibleEvidence();
}

function showView(next) {
  view = next;
  drawer = null;
  chrome();
  if (view === "chat") showEvidence();
  else if (view === "library") library.checkImports();
  else agentSettings.load();
}

function closeDrawer() {
  if (!drawer) return;
  const toggle = drawer === "history" ? "open-history" : "toggle-evidence";
  drawer = null;
  chrome();
  byId(toggle).focus();
}

function revealEvidence() {
  const openingDrawer = medium.matches && drawer !== "evidence";
  if (medium.matches) drawer = "evidence";
  else evidenceOpen = true;
  chrome();
  if (openingDrawer) byId("close-evidence").focus();
}

function openThread(item) {
  thread.draft = question.value;
  thread = item;
  question.value = thread.draft;
  byId("force-search").checked = false;
  try {
    sessionStorage.setItem(ACTIVE_KEY, thread.id);
  } catch {
    // 当前页仍可切换会话。
  }
  evidenceTab = running?.thread === thread ? "trace" : "citations";
  showView("chat");
  showHistory();
  showChat({ toEnd: true });
  void loadSavedTurns(item);
}

function currentEvidence() {
  return thread.turns.find((turn) => turn.id === thread.evidence?.turnId) ?? thread.turns.at(-1);
}

function selectEvidence(turn, tab, source) {
  const prior = thread.evidence?.turnId === turn.id ? thread.evidence : null;
  thread.evidence = {
    turnId: turn.id,
    label: source?.source_label ?? prior?.label ?? turn.result?.sources[0]?.source_label,
    context: source?.source_label === prior?.label || !source ? Boolean(prior?.context) : false,
  };
  evidenceTab = tab;
  persist(thread);
  revealEvidence();
  evidenceContent.scrollTop = 0;
  showEvidence();
  if (source) byId("citation-reader")?.scrollIntoView({ block: "nearest" });
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("已复制到剪贴板。");
  } catch {
    toast("无法访问剪贴板，可直接选中文字复制。");
  }
}

function runSummary(turn) {
  if (!turn.result) return "执行中";
  const { status, searches, sources } = turn.result;
  if (status === "failed") return "处理失败";
  if (status === "cancelled") return "已停止";
  return (searches ?? 0) + " 轮检索 · " + sources.length + " 条引文";
}

function updateRunPanel(panel, turn) {
  // 进度帧只更新当前回合的面板，保留用户的展开状态和聊天区焦点。
  const steps = turn.result?.steps ?? turn.steps ?? [];
  const summary = panel.querySelector(".run-progress-status");
  const status = runSummary(turn);
  if (summary.textContent !== status) summary.textContent = status;
  const content = panel.querySelector(".run-progress-steps");
  if (!steps.length) {
    content.replaceChildren(element("p", "timeline-detail", turn.result ? "本轮没有执行步骤。" : "等待执行…"));
    return;
  }
  const markers = { completed: ["check", "完成"], started: ["route", "进行中"], interrupted: ["close", "中断"] };
  const list = element("ol", "timeline");
  for (const step of steps) {
    const row = element("li");
    const [glyph, status] = markers[step.phase];
    const mark = element("span", "timeline-mark " + step.phase);
    mark.setAttribute("role", "img");
    mark.setAttribute("aria-label", status);
    mark.append(icon(glyph));
    const text = element("div");
    text.append(element("strong", "timeline-title", step.title));
    if (step.detail) text.append(element("small", "timeline-detail", step.detail));
    row.append(mark, text, element("span", "timeline-time", duration(step.duration_ms)));
    list.append(row);
  }
  content.replaceChildren(list);
}

function renderRunPanel(turn) {
  // 每条回复都有自己的流程；右侧明细继续提供搜索词、引文和原文。
  const panel = element("details", "run-progress");
  panel.open = turn.progressOpen ?? true;
  panel.addEventListener("toggle", () => { turn.progressOpen = panel.open; });
  const summary = element("summary");
  const status = element("small", "run-progress-status");
  status.setAttribute("role", "status");
  summary.append(element("strong", "", "检索过程"), status);
  panel.append(summary, element("div", "run-progress-steps"));
  if (turn.result?.model_usage) {
    const usage = element("section", "run-model-usage");
    usage.append(element("h3", "", "本轮模型用量"), renderModelUsage(turn.result.model_usage));
    panel.append(usage);
  }
  if (!turn.result || turn.result.trace || turn.result.settings) {
    panel.append(action("查看取证明细", "route", "quiet-button", () => selectEvidence(turn, "trace")));
  }
  updateRunPanel(panel, turn);
  return panel;
}

function renderCompaction(report, mode) {
  // 压缩记录是会话状态提示，不进入问答正文或检索证据。
  const before = formatCount.format(report.tokens_before);
  const after = formatCount.format(report.tokens_after);
  return element("p", "context-compaction-notice", `${mode}压缩上下文 · 历史约 ${before} → ${after} tokens`);
}

function renderClarification(turn) {
  // 单选和自由填写共用一次提交。选完后把回答送回原会话。
  const form = element("form", "clarification-card");
  form.setAttribute("aria-label", "回答澄清问题");
  const choices = element("fieldset", "clarification-options");
  choices.setAttribute("aria-label", "可选答案");
  const custom = element("input", "clarification-custom");
  custom.placeholder = turn.result.clarification_options?.length ? "或填写其他答案" : "填写你的回答";
  custom.setAttribute("aria-label", custom.placeholder);
  const confirm = element("button", "button primary", "确认并继续");
  confirm.type = "submit";
  confirm.disabled = true;
  const radios = [];
  for (const option of turn.result.clarification_options ?? []) {
    const label = element("label", "clarification-option");
    const radio = element("input");
    radio.type = "radio";
    radio.name = "choice";
    radio.value = option.label;
    const text = element("span", "", option.label);
    if (option.description) text.append(element("small", "", option.description));
    label.append(radio, text);
    choices.append(label);
    radios.push(radio);
  }
  if (radios.length) form.append(choices);
  form.append(custom, confirm);
  const answer = () => custom.value.trim() || radios.find((radio) => radio.checked)?.value;
  choices.addEventListener("change", () => {
    custom.value = "";
    confirm.disabled = !answer();
  });
  custom.addEventListener("input", () => {
    if (custom.value.trim()) radios.forEach((radio) => { radio.checked = false; });
    confirm.disabled = !answer();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (answer()) submit(answer(), undefined, turn.id);
  });
  return form;
}

function renderTurn(turn) {
  const result = turn.result;
  const message = element("article", "turn");
  message.id = "turn-" + turn.id;
  const prompt = element("div", "question-message");
  prompt.append(element("p", "", turn.query));
  const reply = element("div", "assistant-message");
  const avatar = element("span", "brand-mark assistant-mark");
  avatar.append(icon("book"));
  const body = element("div", "message-body");
  const label = element("header", "assistant-label");
  label.append(element("strong", "", "EvidenceFlow"));
  if (result?.model_options) label.append(element("small", "", result.model_options.model));

  const statusLabels = { insufficient_context: result?.clarification_required ? "需要澄清" : "证据不足",
    failed: "处理失败", cancelled: "已停止" };
  // 旧会话和普通自由回答没有逐项检查结果，不推断它们是否答全。
  const details = [];
  if (result?.missing_parts?.length) details.push(`第 ${result.missing_parts.join("、")} 项证据不足`);
  if (result?.unverified_parts?.length) details.push(`第 ${result.unverified_parts.join("、")} 项未完成核验`);
  let statusText = result && statusLabels[result.status];
  if (result?.status === "answered" && details.length) statusText = ["部分回答", ...details].join(" · ");
  else if (result?.unverified_parts?.length) statusText = details.join(" · ");
  if (statusText) label.append(element("span", result ? "pill warning" : "pill", statusText));
  body.append(label);
  if (result?.termination_reason === "tool_stalled") {
    body.append(element("p", "inline-note", "同一工具连续三次返回相同结果，已暂停取证。可以补充线索后继续提问。"));
  }

  if (!result || result.steps?.length || result.trace || result.settings) {
    body.append(renderRunPanel(turn));
  }
  const actions = element("div", "message-actions");
  if (result?.answer) {
    body.append(renderMarkdown(result.answer, result.sources, (source) => selectEvidence(turn, "citations", source)));
    if (result.clarification_required && turn === thread.turns.at(-1) && !running) {
      body.append(renderClarification(turn));
    }
    actions.append(action("复制回答", "copy", "quiet-button", () => copyText(result.answer)));
    if (result.sources.length) {
      actions.append(action("查看 " + result.sources.length + " 条引文", "file", "quiet-button", () => selectEvidence(turn, "citations")));
    }
  } else if (result) {
    const message = result.error ?? "本轮已停止。";
    body.append(element("p", "message-error", message));
    const retry = action("重新提问", "refresh", "quiet-button", () => submit(turn.query, turn));
    retry.disabled = running !== null;
    actions.append(retry);
  } else {
    const preview = answerPreviews.get(turn) ?? "";
    const container = element("div", "answer-preview");
    container.hidden = !preview;
    container.append(element("small", "inline-note", "生成中 · 答文预览"), element("p", "answer-preview-text", preview));
    body.append(container);
  }
  if (actions.childElementCount) body.append(actions);
  reply.append(avatar, body);
  if (result?.context_compaction) message.append(renderCompaction(result.context_compaction, "自动"));
  message.append(prompt, reply);
  if (turn.manualCompaction) message.append(renderCompaction(turn.manualCompaction, "手动"));
  return message;
}

function showComposer() {
  const here = running?.thread === thread;
  const queued = here && running.followUp;
  if (modelCatalog) showComposerModel(queued);
  const scope = thread.draftScope;
  const clearScope = byId("clear-document-scope");
  clearScope.hidden = !scope;
  byId("document-scope-label").textContent = scope ? "仅检索 " + scope.file_name : "";
  if (scope) clearScope.setAttribute("aria-label", "取消文档范围 " + scope.file_name);
  question.readOnly = Boolean(queued);
  clearScope.disabled = Boolean(queued);
  byId("send-label").textContent = here ? "排队发送" : "发送";
  const restoring = loadingHistory.has(thread);
  byId("send-question").disabled = restoring ||
    Boolean(queued || (running && (!here || running.stopping))) || !question.value.trim();
  byId("stop-question").hidden = !here;
  byId("stop-question").disabled = !here || !running.id || running.stopping;
  byId("stop-label").textContent = here && running.stopping ? "正在停止…" : "停止";
  const status = byId("composer-status");
  status.textContent = restoring ? "正在读取会话记录" : queued ? "续问已排队，本轮结束后发送" :
    running && !here ? "另一对话正在检索" : "";
  status.hidden = !status.textContent;
  byId("force-search").disabled = Boolean(queued || (running && !here));
  byId("fresh-search-control").hidden = thread.settings?.reuse_evidence === false;
  byId("delete-thread").disabled = here;
  slashMenu.sync();
  contextMeter.update(thread.id, question.value);
  contextMeter.setLastResult(thread.turns.findLast((turn) => turn.result)?.result);
}

function showComposerModel(queued) {
  // 模型和强度属于待提交的消息，运行中的模型请求保持提交时的配置。
  const model = byId("composer-model");
  const thinking = byId("composer-thinking");
  const selection = thread.modelOptions;
  const active = modelCatalog.models.find((item) => item.id === selection?.model) ??
    modelCatalog.models.find((item) => item.id === modelCatalog.default);
  model.value = active.id;
  if (thinking.dataset.model !== active.id) {
    thinking.dataset.model = active.id;
    const labels = { off: "关", low: "低", medium: "中", high: "高" };
    thinking.replaceChildren(new Option("思考 · 默认", ""), ...Object.keys(active.thinking).map((level) =>
      new Option("思考 · " + labels[level], level)));
  }
  thinking.value = Object.hasOwn(active.thinking, selection?.thinking) ? selection.thinking : "";
  thinking.disabled = Boolean(queued) || Object.keys(active.thinking).length === 0;
  model.disabled = Boolean(queued);
}

function showChat({ toEnd = false } = {}) {
  const scroll = chatScroll.scrollTop;
  const hasTurns = thread.turns.length > 0;
  byId("thread-title").textContent = titleOf(thread);
  byId("thread-menu").hidden = !hasTurns;
  byId("welcome").hidden = hasTurns;
  const messages = byId("messages");
  messages.hidden = !hasTurns;
  messages.replaceChildren(...thread.turns.map(renderTurn));
  chatScroll.scrollTop = toEnd ? chatScroll.scrollHeight : scroll;
  showComposer();
}

function citationState(turn, source, context) {
  const key = JSON.stringify([turn.id, turn.result.snapshot, source.chunk_id, context]);
  if (citation?.key === key) return citation;
  citation?.controller.abort();
  const controller = new AbortController();
  const entry = { key, controller, data: null, error: "" };
  citation = entry;
  const payload = { source, snapshot: turn.result.snapshot, context };
  json("/api/citation", { ...postJSON(payload), signal: controller.signal })
    .then((data) => { entry.data = data; })
    .catch((error) => { entry.error = error.message; })
    .finally(() => { if (citation === entry && !controller.signal.aborted) showEvidence(); });
  return entry;
}

function showCitations(turn) {
  const sources = turn?.result?.sources ?? [];
  if (!sources.length) {
    let title = "还没有引文";
    let description = "点击回答中的引文编号，这里会显示来源文件、页码和原文。";
    if (turn && !turn.result) {
      title = "正在查找证据";
      description = "回答完成后，可在这里核对实际引用。";
    } else if (turn) {
      title = "本轮没有引用";
      description = "可打开检索过程查看本轮执行情况。";
    }
    const button = turn
      ? action("查看取证记录", "route", "quiet-button", () => setEvidenceTab("trace"))
      : action("浏览文档库", "arrow-right", "quiet-button", () => showView("library"));
    evidenceContent.append(emptyState(title, description, button));
    return;
  }

  const selected = thread.evidence;
  const source = sources.find((item) => item.source_label === selected?.label) ?? sources[0];
  const list = element("ul", "source-list");
  for (const item of sources) {
    const label = element("span", "source-label", item.source_label.replace(/[[\]]/g, ""));
    const file = element("span");
    file.append(element("strong", "", item.file_name), element("small", "", pageRange(item)));
    const button = action("", null, "source-item", () => selectEvidence(turn, "citations", item));
    button.setAttribute("aria-pressed", String(item === source));
    button.append(label, file, icon("chevron-right"));
    const row = element("li");
    row.append(button);
    list.append(row);
  }
  const context = Boolean(selected?.context);
  const result = citationState(turn, source, context);
  const reader = element("div", "citation-reader");
  reader.id = "citation-reader";
  const actions = element("div", "passage-actions");
  actions.append(element("h3", "", "引文原文"));
  if (result.data) {
    const toggle = action(context ? "收起邻块" : "查看邻块", null, "quiet-button", () => {
      thread.evidence = { turnId: turn.id, label: source.source_label, context: !context };
      persist(thread);
      showEvidence();
    });
    toggle.setAttribute("aria-pressed", String(context));
    const copy = action("复制", "copy", "quiet-button", () => copyText(result.data.anchor.content));
    actions.append(element("span"), toggle, copy);
  }
  reader.append(actions);
  if (result.data) {
    for (const previous of result.data.previous) reader.append(passageCard(previous, "前一片段"));
    reader.append(passageCard(result.data.anchor, "引用 " + source.source_label, true));
    for (const following of result.data.following) reader.append(passageCard(following, "后一片段"));
    if (context && !result.data.previous.length && !result.data.following.length) {
      reader.append(element("p", "inline-note", "此引文附近没有已索引的相邻片段。"));
    }
  } else {
    const notice = element("p", "inline-note", result.error || "正在定位原文…");
    notice.setAttribute("role", "status");
    reader.append(notice);
    if (result.error) {
      reader.append(action("重试", "refresh", "quiet-button", () => {
        citation = null;
        showEvidence();
      }));
    }
  }
  evidenceContent.append(list, reader);
}

function passageList(passages, result) {
  const list = element("ul", "evidence-passages");
  for (const passage of passages) {
    if (!passage.file_name) continue;
    const item = element("li");
    const cited = result?.sources.find((source) => source.chunk_id === passage.chunk_id);
    const title = passage.file_name + " · " + pageRange(passage) + (cited ? " · 已引用" : "");
    if (!result?.snapshot) item.textContent = title;
    else {
      const details = element("details");
      const body = element("div", "evidence-inline");
      details.append(element("summary", "", title), body);
      details.addEventListener("toggle", async () => {
        if (!details.open || body.dataset.loaded) return;
        body.dataset.loaded = "true";
        body.textContent = "正在读取原文…";
        try {
          const source = { source_label: passage.source_label ?? "[S1]", document_id: passage.document_id,
            chunk_id: passage.chunk_id, file_name: passage.file_name, page_start: passage.page_start, page_end: passage.page_end };
          const data = await json("/api/citation", postJSON({ snapshot: result.snapshot, source }));
          body.replaceChildren(passageCard(data.anchor, title));
        } catch (error) {
          delete body.dataset.loaded;
          body.textContent = error.message;
        }
      });
      item.append(details);
    }
    list.append(item);
  }
  return list;
}

function showTrace(turn) {
  if (!turn) {
    evidenceContent.append(emptyState("还没有取证记录", "提交问题后，可以在这里查看搜索词、范围和原文。"));
    return;
  }
  const { result } = turn;
  const rows = result?.evidence_actions ?? turn.evidenceActions ?? [];
  const header = element("div", "trace-toolbar");
  header.append(element("strong", "", "取证记录"));
  if (result?.elapsed_ms != null) header.append(element("small", "", duration(result.elapsed_ms)));
  evidenceContent.append(header);

  if (!rows.length) {
    evidenceContent.append(element("p", "inline-note",
      result?.trace ? "详细记录见下方诊断。" : result ? "本轮没有取证记录。" : "等待取证…"));
  }
  const markers = { completed: ["check", "完成"], started: ["route", "进行中"], interrupted: ["close", "中断"] };
  const list = element("ol", "timeline");
  for (const step of rows) {
    const row = element("li");
    const mark = element("span", "timeline-mark " + step.phase);
    mark.setAttribute("role", "img");
    mark.setAttribute("aria-label", markers[step.phase][1]);
    mark.append(icon(markers[step.phase][0]));
    const text = element("div");
    const searchTitle = { wiki: "Wiki 找论文", keyword_search: "搜索正文关键词" };
    const titles = {
      search: searchTitle[step.tool] ?? (step.index > 1 ? "定向补搜" : "首轮检索"),
      lookup: step.tool === "wiki" ? "Wiki 找论文" : "定位章节",
      open: step.table_number ? "回读表 " + step.table_number + " 原文" :
        step.page ? "回读第 " + step.page + " 页" : step.heading_path ? "回读章节" : "阅读原文",
      reuse: "复用会话证据", context: "用于回答的原文",
    };
    text.append(element("strong", "timeline-title", titles[step.kind]));
    if (step.query) text.append(element("p", "evidence-query", step.query));
    if (step.kind === "search") {
      const scope = step.file_name ?? (step.document_id ? "指定文档" : "当前文档库");
      const unit = step.tool === "wiki" ? " 篇候选论文" : " 块";
      const outcome = step.hit_count == null ? "" : " · 命中 " + step.hit_count + unit;
      const added = step.hit_count != null && !searchTitle[step.tool] ? " · 新增 " + step.passages.length + " 块" : "";
      const basis = step.scope_chunk_id ? " · 按实体定义选文" : "";
      text.append(element("small", "timeline-detail", scope + basis + outcome + added));
    }
    if (step.kind === "lookup") {
      const unit = step.tool === "wiki" ? " 篇候选论文" : " 个章节";
      text.append(element("small", "timeline-detail", step.hit_count + unit));
    }
    if (step.anchor) text.append(element("small", "timeline-detail", step.anchor.file_name + " · " + pageRange(step.anchor)));
    if (step.heading_path) {
      text.append(element("small", "timeline-detail", step.heading_path + " · 新增 " + step.new_count + " 段"));
    }
    if (step.kind === "reuse" && result?.searches === 0) text.append(element("small", "timeline-detail", "本轮检索 0 次"));
    if (step.kind === "context") text.append(element("small", "timeline-detail", step.tokens + " token · 未纳入 " + step.skipped + " 块"));
    if (step.branches?.length) {
      const details = element("details", "evidence-branches");
      details.append(element("summary", "", "实际分支查询"));
      for (const branch of step.branches) {
        const scope = branch.file_name ?? (branch.document_id ? "指定文档" : "全库");
        details.append(element("p", "", scope + " · " + branch.query));
      }
      text.append(details);
    }
    if (step.passages?.length) text.append(passageList(step.passages, result));
    row.append(mark, text, element("span", "timeline-time", duration(step.duration_ms)));
    list.append(row);
  }
  evidenceContent.append(list);
  if (result?.trace || result?.settings) {
    const details = element("details", "trace-details");
    details.append(element("summary", "", "诊断与本轮预算"));
    if (result.settings) {
      const budget = element("dl", "evidence-budget");
      for (const [key, value] of Object.entries(result.settings)) {
        if (BUDGET_LABELS[key]) budget.append(element("dt", "", BUDGET_LABELS[key]), element("dd", "", budgetValue(value)));
      }
      details.append(budget);
    }
    if (result.trace) details.append(renderMarkdown(result.trace));
    evidenceContent.append(details);
  }
}

function showEvidence() {
  if (!visibleEvidence()) return;
  const turn = currentEvidence();
  byId("citation-count").textContent = turn?.result?.sources.length ?? 0;
  byId("tab-citations").setAttribute("aria-pressed", String(evidenceTab === "citations"));
  byId("tab-trace").setAttribute("aria-pressed", String(evidenceTab === "trace"));
  evidenceContent.replaceChildren();
  if (turn) {
    const scope = element("div", "evidence-question");
    scope.append(element("strong", "", turn.query));
    scope.title = turn.query;
    evidenceContent.append(scope);
  }
  if (evidenceTab === "citations") showCitations(turn);
  else showTrace(turn);
}

function setEvidenceTab(tab) {
  evidenceTab = tab;
  evidenceContent.scrollTop = 0;
  showEvidence();
}

function openCommandView(buttonId) {
  // 复用现有导航，清除指令文本，避免切回对话时恢复成待发送的草稿。
  question.value = "";
  showComposer();
  byId(buttonId).click();
}

async function compactCurrentThread() {
  const owner = thread;
  if (running?.thread === owner) {
    toast("请在当前问答完成后压缩对话。");
    return;
  }
  const anchor = owner.turns.at(-1);
  question.value = "";
  showComposer();
  try {
    const result = await json(`/api/conversations/${owner.id}/compact`, {
      method: "POST", headers: { "X-EvidenceFlow-Workspace": "1" },
    });
    if (result.compacted && anchor) {
      anchor.manualCompaction = result;
      persist(owner);
    }
    if (thread !== owner) return;
    contextMeter.refresh();
    if (result.compacted && anchor) showChat({ toEnd: true });
    else toast(result.compacted ? "已压缩上下文。" : "当前对话没有需要压缩的历史。");
  } catch (error) {
    toast(error.message);
  }
}

function searchCommand(query) {
  // 发送实际问句，沿用原有检索开关和排队机制。
  question.value = query;
  byId("force-search").checked = true;
  showComposer();
  submit(query);
}

function submit(text, retry, clarificationTurnId) {
  const query = text.trim();
  if (!query || loadingHistory.has(thread) ||
      (running && (running.thread !== thread || running.followUp || running.stopping || retry))) return;
  // 在发送时固定文档身份，重试同一轮时沿用该范围。
  const turn = retry ?? { id: crypto.randomUUID(), query, documentId: thread.draftScope?.document_id,
    clarificationTurnId };
  const modelOptions = modelCatalog ? {
    model: byId("composer-model").value, thinking: byId("composer-thinking").value || undefined,
  } : undefined;
  const task = { turn, retry, settings: thread.settings, modelOptions, forceSearch: byId("force-search").checked };
  byId("force-search").checked = false;
  if (running) {
    // 等已有 SSE 交付结果和会话提交，再用新的请求边界执行续问。
    running.followUp = task;
    thread.pendingFollowUp = task;
    thread.draft = question.value;
    persist(thread);
    showComposer();
    return;
  }
  return runTurn(thread, task);
}

async function runTurn(owner, { turn, retry, settings, modelOptions, forceSearch, resume = false }) {
  turn.steps = [];
  turn.evidenceActions = [];
  turn.result = null;
  turn.saved = false;
  if (retry && !resume) turn.progressOpen = true;
  if (!retry) {
    owner.turns.push(turn);
    if (thread === owner) question.value = "";
    owner.draft = "";
    owner.draftScope = null;
  }
  owner.updated = Date.now();
  threads = [owner, ...threads.filter((item) => item !== owner)];
  owner.evidence = { turnId: turn.id };
  if (thread === owner) evidenceTab = "trace";
  if (!resume) delete turn.runId;
  const run = { thread: owner, id: resume ? turn.runId : null, stopping: false,
    playback: createAnswerPlayback((text) => showAnswerPreview(owner, turn, text)),
    followUp: resume ? (owner.pendingFollowUp ?? null) : null };
  running = run;
  persist(owner);
  showHistory();
  showChat({ toEnd: !retry && thread === owner });
  showEvidence();
  try {
    const payload = { query: turn.query, thread_id: owner.id, turn_id: turn.id,
      document_id: turn.documentId, clarification_turn_id: turn.clarificationTurnId,
      settings, model_options: modelOptions, force_search: forceSearch };
    const result = await askStream(payload, (type, data) => {
      if (type === "start") {
        run.id = data.run_id;
        turn.runId = run.id;
        persist(owner);
        showComposer();
      } else if (type === "progress") {
        turn.steps = data;
        if (thread === run.thread) {
          const panel = byId("turn-" + turn.id)?.querySelector(".run-progress");
          if (panel) {
            const nearBottom = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight < 30;
            updateRunPanel(panel, turn);
            if (nearBottom) chatScroll.scrollTop = chatScroll.scrollHeight;
          }
        }
      } else if (type === "evidence") {
        turn.evidenceActions = data;
        if (thread === run.thread && currentEvidence() === turn && evidenceTab === "trace") showEvidence();
      } else if (type === "answer_preview" && !run.stopping) {
        run.playback.push(data.text);
      }
    }, run.id);
    if (result.answer && !run.stopping && thread === owner) {
      const preview = result.answer.replace(/\s*\[S\d+(?:\s*,\s*S\d+)*\]/g, "").replace(/^#{1,6} +/gm, "");
      await run.playback.finish(preview);
    }
    turn.result = result;
    if (result.saved) {
      turn.saved = true;
      owner.serverSaved = true;
    }
  } catch (error) {
    turn.result = interrupted(turn.steps, error.message);
    turn.evidenceActions = turn.evidenceActions.map((row) =>
      row.phase === "started" ? { ...row, phase: "interrupted" } : row);
  } finally {
    run.playback.dispose();
    answerPreviews.delete(turn);
    turn.steps = turn.result.steps;
    if (turn.result.evidence_actions) delete turn.evidenceActions;
    running = null;
    delete owner.pendingFollowUp;
    if (run.followUp && (run.stopping || ["cancelled", "failed"].includes(turn.result.status))) {
      owner.draft = run.followUp.turn.query;
      if (thread === owner) question.value = owner.draft;
    }
    persist(owner);
    showHistory();
    const nearBottom = chatScroll.scrollHeight - chatScroll.scrollTop - chatScroll.clientHeight < 30;
    showChat({ toEnd: nearBottom && !retry && thread === run.thread });
    showEvidence();
    // SSE 结束后检查点已落盘，刷新该会话的历史用量。
    if (thread === owner) contextMeter.refresh();
  }
  if (run.followUp && !run.stopping && !["cancelled", "failed"].includes(turn.result.status)) {
    return runTurn(owner, run.followUp);
  }
}

async function stopRun() {
  const run = running;
  if (!run?.id || run.stopping) return;
  run.stopping = true;
  run.playback.skip();
  showComposer();
  try {
    await request("/api/runs/" + run.id + "/stop", { method: "POST" });
  } catch (error) {
    run.stopping = false;
    if (running === run) toast(error.message);
    showComposer();
  }
}

function suggest(query, scope = null) {
  showView("chat");
  if (running?.thread === thread && running.followUp) return;
  question.value = query;
  thread.draftScope = scope;
  showComposer();
  question.focus();
}

function threadDialog(mode, item = thread) {
  const deleting = mode === "delete";
  if (deleting && running?.thread === item) return;
  const modal = byId("thread-dialog");
  const input = byId("dialog-input");
  const confirm = byId("dialog-confirm");
  dialogAction = { mode, thread: item };
  byId("thread-menu").open = false;
  byId("dialog-title").textContent = deleting ? "删除对话" : "重命名对话";
  const description = byId("dialog-description");
  description.hidden = !deleting;
  if (deleting) description.textContent = `「${titleOf(item)}」的问答和上下文将永久删除，无法恢复。`;
  byId("dialog-label").hidden = deleting;
  input.required = !deleting;
  input.value = deleting ? "" : titleOf(item);
  confirm.textContent = deleting ? "删除" : "保存";
  confirm.className = deleting ? "button danger" : "button primary";
  modal.showModal();
  if (deleting) modal.querySelector('[value="dismiss"]').focus();
  else input.select();
}

function exportThread() {
  byId("thread-menu").open = false;
  const turns = thread.turns.map((turn) => {
    const result = turn.result;
    const answer = result?.answer || result?.error || (result ? "已停止" : "检索中");
    const citations = (result?.sources ?? []).map((source) => {
      return "- " + source.source_label + " " + source.file_name + " · " + pageRange(source);
    });
    return ["## 问题", turn.query, "## 回答", answer, citations.join("\n")].filter(Boolean).join("\n\n");
  });
  const content = "# " + titleOf(thread) + "\n\n" + turns.join("\n\n---\n\n") + "\n";
  const blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
  const link = element("a");
  link.href = URL.createObjectURL(blob);
  link.download = titleOf(thread).replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_").slice(0, 70) + ".md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

const library = initLibrary({
  onStatus(status, catalog, error) {
    const badge = byId("index-status");
    badge.dataset.status = status;
    badge.title = error ?? catalog?.index.collection_name ?? "";
    byId("index-status-text").textContent = { loading: "正在读取索引", ready: "索引已连接", error: "索引未就绪" }[status];
    byId("sidebar-index-text").textContent = catalog
      ? formatCount.format(catalog.documents.length) + " 篇文档 · " + formatCount.format(catalog.index.chunk_count) + " 个片段"
      : error ? "打开文档库查看详情" : "正在读取文档目录…";
  },
  askAbout(doc) {
    const { document_id, file_name } = doc;
    suggest("请根据《" + file_name + "》概括研究方法和主要结论，并标注引文。", { document_id, file_name });
  },
});
const agentSettings = initAgentSettings({ currentThread: () => thread, titleOf, persist });
byId("nav-settings").addEventListener("click", () => showView("settings"));

byId("new-chat").addEventListener("click", () => {
  openThread(thread.turns.length || thread.serverSaved ? newThread() : thread);
  question.focus();
});
byId("thread-search").addEventListener("input", showHistory);
for (const id of ["nav-library", "open-library", "composer-library"]) {
  byId(id).addEventListener("click", () => showView("library"));
}
for (const id of ["nav-chat", "brand-home"]) byId(id).addEventListener("click", () => showView("chat"));
byId("open-history").addEventListener("click", () => {
  if (drawer === "history") {
    closeDrawer();
    return;
  }
  drawer = "history";
  chrome();
  byId("close-history").focus();
  void loadHistory();
});
byId("toggle-evidence").addEventListener("click", () => {
  if (drawer === "evidence") closeDrawer();
  else if (!medium.matches && evidenceOpen) {
    evidenceOpen = false;
    chrome();
  } else {
    revealEvidence();
    showEvidence();
  }
});
for (const id of ["close-evidence", "close-history", "drawer-backdrop"]) byId(id).addEventListener("click", closeDrawer);
for (const media of [medium, phone]) media.addEventListener("change", () => { drawer = null; chrome(); showEvidence(); });
byId("tab-citations").addEventListener("click", () => setEvidenceTab("citations"));
byId("tab-trace").addEventListener("click", () => setEvidenceTab("trace"));
byId("stop-question").addEventListener("click", stopRun);
byId("composer-model").addEventListener("change", () => {
  thread.modelOptions = { model: byId("composer-model").value };
  persist(thread);
  showComposer();
});
byId("composer-thinking").addEventListener("change", () => {
  thread.modelOptions = { model: byId("composer-model").value, thinking: byId("composer-thinking").value };
  persist(thread);
  showComposer();
});
json("/api/agent/models").then((catalog) => {
  if (!catalog.models.some((item) => item.id === catalog.default)) return;
  modelCatalog = catalog;
  byId("composer-model").replaceChildren(...catalog.models.map((item) => new Option(item.id, item.id)));
  byId("composer-models").hidden = false;
  showComposer();
}).catch(() => { /* 工作台可继续使用服务默认模型。 */ });
byId("clear-document-scope").addEventListener("click", () => {
  thread.draftScope = null;
  showComposer();
  question.focus();
});
document.querySelectorAll("[data-prompt]").forEach((card) => card.addEventListener("click", () => suggest(card.dataset.prompt)));
question.addEventListener("input", showComposer);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.defaultPrevented && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!byId("send-question").disabled) byId("composer").requestSubmit();
  }
});
byId("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!slashMenu.submit()) submit(question.value);
});
byId("rename-thread").addEventListener("click", () => threadDialog("rename"));
byId("delete-thread").addEventListener("click", () => threadDialog("delete"));
byId("export-thread").addEventListener("click", exportThread);
byId("dialog-form").addEventListener("submit", async (event) => {
  if (event.submitter?.value !== "confirm" || !dialogAction) return;
  const { mode, thread: item } = dialogAction;
  if (mode === "rename") {
    event.preventDefault();
    const title = byId("dialog-input").value.trim();
    if (!title) {
      byId("dialog-input").focus();
      return;
    }
    try {
      await request(`/api/conversations/${item.id}`, {
        method: "PATCH", headers: { "Content-Type": "application/json", "X-EvidenceFlow-Workspace": "1" },
        body: JSON.stringify({ title }),
      });
    } catch (error) {
      toast(error.message || "无法保存会话名称。");
      return;
    }
    item.title = title;
    byId("thread-dialog").close();
    persist(item);
    showHistory();
    showChat();
  } else {
    event.preventDefault();
    const confirm = byId("dialog-confirm");
    if (confirm.disabled) return;
    confirm.disabled = true;
    try {
      await request("/api/conversations/" + item.id,
        { method: "DELETE", headers: { "X-EvidenceFlow-Workspace": "1" } });
    } catch (error) {
      toast(error.message || "无法删除此对话。");
      return;
    } finally {
      confirm.disabled = false;
    }
    byId("thread-dialog").close();
    historyRequest += 1;
    forgetThread(item.id);
    if (thread === item) openThread(threads[0] ?? newThread());
    else showHistory();
    if (drawer === "history" || !phone.matches) byId("new-chat").focus();
    toast("对话已永久删除。");
  }
});
// 同源标签页同步删除，切回其他端口时向服务端核对历史。
window.addEventListener("storage", (event) => {
  if (event.newValue !== null || !event.key?.startsWith(THREAD_KEY)) return;
  const id = event.key.slice(THREAD_KEY.length);
  if (running?.thread.id === id) return;
  historyRequest += 1;
  forgetThread(id);
  if (thread.id === id) openThread(threads[0] ?? newThread());
  else showHistory();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) void loadHistory();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    if (byId("thread-dialog").open) return;
    if (drawer) closeDrawer();
    byId("thread-menu").open = false;
  }
});
document.addEventListener("click", (event) => {
  if (!byId("thread-menu").contains(event.target)) byId("thread-menu").open = false;
});

openThread(thread);
void loadHistory();
library.load();
// 每个页面同一时间恢复一条曾订阅的任务，其他对话仍可正常浏览。
const pendingOwner = [thread, ...threads.filter((item) => item !== thread)]
  .find((item) => !item.turns.at(-1)?.result && item.turns.at(-1)?.runId);
if (pendingOwner) runTurn(pendingOwner, { turn: pendingOwner.turns.at(-1), retry: true, resume: true });
