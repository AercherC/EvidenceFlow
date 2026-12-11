/* 显示规划窗口占用和已完成回合的模型调用用量。 */
import { byId, element, formatCount, json, postJSON } from "./ui.js";

const formatPercent = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });
const percent = (tokens, capacity) => `${formatPercent.format(tokens * 100 / capacity)}%`;
const count = (value) => formatCount.format(value);

function toolTokenText(tokens, missing, estimated) {
  if (!tokens && missing) return "未记录";
  return `${tokens && estimated ? "≈" : ""}${count(tokens)}`;
}

export function renderModelUsage(usage) {
  if (!usage.total.calls) return element("p", "model-usage-note", "本轮未调用模型。");
  const table = element("table", "model-usage-table");
  table.setAttribute("aria-label", "本轮模型用量（tokens）");
  const heading = element("tr");
  for (const label of ["阶段", "输入", "输出", "其中证据"]) {
    const cell = element("th", "", label);
    cell.scope = "col";
    heading.append(cell);
  }
  const head = element("thead");
  head.append(heading);
  const body = element("tbody");
  const stages = [["意图规划", usage.stages.intent], ["工具决策", usage.stages.decision],
    ["回答生成", usage.stages.generation], ["合计", usage.total]];
  for (const [label, stage] of stages) {
    const row = element("tr");
    const name = element("th", "", label);
    name.scope = "row";
    name.title = `${count(stage.calls)} 次模型调用`;
    row.append(name, element("td", "", count(stage.input_tokens)), element("td", "", count(stage.output_tokens)),
      element("td", "", stage.evidence_tokens ? `≈${count(stage.evidence_tokens)}` : "0"));
    body.append(row);
  }
  table.append(head, body);
  const section = element("div", "model-usage-content");
  const notes = ["单位为 token。证据含入模的工具结果，已包含在输入中。"];
  if (usage.total.estimated_calls) notes.push(`${count(usage.total.estimated_calls)} 次调用的用量含估算。`);
  if (usage.total.unreported_calls) notes.push(`${count(usage.total.unreported_calls)} 次调用缺少用量，合计为已知部分。`);
  section.append(table, element("p", "model-usage-note", notes.join("")));
  return section;
}

export function initContextMeter() {
  const root = byId("context-meter");
  const trigger = byId("context-meter-trigger");
  const panel = byId("context-meter-panel");
  const toolLabel = byId("context-tool-label");
  const toolUsage = byId("context-tool-usage");
  let current = null;
  let timer;
  let controller;
  let latestResult;

  function setOpen(open) {
    panel.hidden = !open;
    trigger.setAttribute("aria-expanded", String(open));
  }

  function render(data) {
    const { used_tokens: used, window_tokens: capacity, compaction_threshold_tokens: threshold } = data;
    const occupied = percent(used, capacity);
    const thresholdPercent = percent(threshold, capacity);
    root.hidden = false;
    root.dataset.nearLimit = String(used >= threshold);
    root.style.setProperty("--context-fill", `${Math.min(100, used * 100 / capacity)}%`);
    byId("context-meter-percent").textContent = occupied;
    trigger.setAttribute("aria-label", `查询规划上下文已用 ${occupied}，查看用量明细`);
    byId("context-meter-total").textContent = `${count(used)} / ${count(capacity)} tokens`;

    const parts = [
      ["系统提示词与输出格式", data.prompt_tokens + data.history_format_tokens, "prompt"],
      [`对话历史 · ${data.recent_turns} 轮`, data.recent_tokens, "recent"],
      [`历史摘要 · ${data.summarized_turns} 条`, data.summary_tokens, "summary"],
      ["当前输入", data.draft_tokens, "draft"],
    ];
    const bar = byId("context-meter-bar");
    bar.style.setProperty("--compact-line", `${threshold * 100 / capacity}%`);
    bar.replaceChildren(...parts.map(([, tokens, part]) => {
      const segment = element("span", "context-segment");
      segment.dataset.part = part;
      segment.style.inlineSize = `${tokens * 100 / capacity}%`;
      return segment;
    }));
    byId("context-meter-details").replaceChildren(...parts.flatMap(([label, tokens, part]) => {
      const term = element("dt", "", label);
      term.dataset.part = part;
      return [term, element("dd", "", count(tokens))];
    }), toolLabel, toolUsage);
    // 阈值和预留空间单列，避免在输入构成中重复计算。
    const limits = [
      ["自动压缩阈值", `${count(threshold)} · ${thresholdPercent}`],
      ["压缩前可用输入", count(Math.max(0, threshold - used))],
      ["预留输出空间", count(data.output_reserve_tokens)],
    ];
    byId("context-meter-budget").replaceChildren(...limits.flatMap(([label, value]) =>
      [element("dt", "", label), element("dd", "", value)],
    ));
    byId("context-evidence-budget").textContent = `${count(data.evidence_budget_tokens)} tokens`;
    const note = byId("context-meter-note");
    note.textContent = data.prompt_tokens + data.draft_tokens >= threshold
      ? "当前输入和系统提示已占满输入预算，本轮将暂时省略对话历史。"
      : used > threshold ? "发送时会自动压缩较早的对话。" : "";
    note.hidden = !note.textContent;
  }

  function schedule(delay = 0) {
    clearTimeout(timer);
    controller?.abort();
    const pending = current;
    if (!pending) return;
    controller = new AbortController();
    const { signal } = controller;
    timer = setTimeout(async () => {
      try {
        const data = await json(`/api/conversations/${pending.threadId}/context`, {
          ...postJSON({ draft: pending.draft }), signal,
        });
        if (!signal.aborted && data.window_tokens > 0) render(data);
      } catch (error) {
        if (!signal.aborted) {
          root.hidden = true;
          setOpen(false);
        }
      }
    }, delay);
  }

  trigger.addEventListener("click", () => {
    setOpen(panel.hidden);
  });
  root.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || panel.hidden) return;
    event.stopPropagation();
    setOpen(false);
    trigger.focus();
  });
  document.addEventListener("pointerdown", (event) => {
    if (!panel.hidden && !root.contains(event.target)) setOpen(false);
  });

  return {
    update(threadId, draft) {
      draft = draft.trim();
      if (current?.threadId === threadId && current.draft === draft) return;
      if (current?.threadId !== threadId) {
        root.hidden = true;
        setOpen(false);
      }
      current = { threadId, draft };
      schedule(draft ? 250 : 0);
    },
    refresh: () => schedule(),
    setLastResult(result) {
      if (result === latestResult) return;
      latestResult = result;
      const usage = result?.model_usage;
      // 上一轮的分项只用于显示，不计入下一次规划窗口的占比。
      if (!usage) {
        toolUsage.textContent = result ? "未记录" : "—";
        return;
      }
      const { total, stages: { decision } } = usage;
      const input = toolTokenText(total.evidence_tokens, total.unreported_calls, true);
      const output = toolTokenText(decision.output_tokens, decision.unreported_calls, decision.estimated_calls);
      toolUsage.textContent = `输入 ${input} · 输出 ${output}`;
    },
  };
}
