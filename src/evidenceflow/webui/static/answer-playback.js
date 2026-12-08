/* 按浏览器绘制节奏播放答文，吸收网络批量到达的 SSE 快照。 */
const segmenter = new Intl.Segmenter(undefined, { granularity: "grapheme" });

export function createAnswerPlayback(render) {
  let target = [];
  let shown = [];
  let frame = null;
  let drained = null;

  function skip() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    const resolve = drained;
    drained = null;
    resolve?.();
  }

  function schedule() {
    if (frame === null) frame = requestAnimationFrame(tick);
  }

  function tick() {
    frame = null;
    const backlog = target.length - shown.length;
    if (backlog === 0) {
      skip();
      return;
    }
    // 短段逐字播放。长段集中到达时加快节奏，避免终稿已到却长时间等待。
    const count = Math.max(1, Math.ceil(backlog / 90));
    shown = target.slice(0, shown.length + count);
    render(shown.join(""));
    schedule();
  }

  function push(text) {
    const next = Array.from(segmenter.segment(text), ({ segment }) => segment);
    // 生成器可能重新生成草稿。保留已读文字，终稿统一替换修订内容。
    target = shown.every((part, index) => part === next[index]) ? next : shown;
    if (document.hidden) {
      shown = target;
      render(shown.join(""));
      skip();
    } else if (shown.length < target.length) {
      schedule();
    }
  }

  function finish(answer) {
    // 同帧收到终稿时，用已校验正文补齐队列。修订了已读前缀时直接交付终稿。
    push(answer);
    if (document.hidden || frame === null) return Promise.resolve();
    // 最后一批文字先占一个绘制帧，再换成带引文的正式排版。
    return new Promise((resolve) => { drained = resolve; });
  }

  function settleInBackground() {
    if (document.hidden) skip();
  }
  document.addEventListener("visibilitychange", settleInBackground);

  return { push, finish, skip, dispose() {
    document.removeEventListener("visibilitychange", settleInBackground);
    skip();
  } };
}
