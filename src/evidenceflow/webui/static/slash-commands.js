/* 在输入开头补全指令，保留输入焦点和原有发送快捷键。 */
import { element } from "./ui.js";

export function initSlashCommands(input, menu, commands, notify) {
  let matches = [];
  let selected = 0;
  let dismissed = null;

  function close() {
    matches = [];
    menu.hidden = true;
    input.removeAttribute("aria-activedescendant");
  }

  function highlight(scroll = false) {
    Array.from(menu.children).forEach((option, index) => {
      option.setAttribute("aria-selected", String(index === selected));
    });
    const active = menu.children[selected];
    input.setAttribute("aria-activedescendant", active.id);
    if (scroll) active.scrollIntoView({ block: "nearest" });
  }

  function execute(command, argument = "") {
    close();
    if (command.argument && !argument) {
      input.value = `/${command.name} `;
      input.focus();
      input.dispatchEvent(new Event("input"));
      return;
    }
    if (!command.argument && argument) {
      notify(`/${command.name} 不接受参数。`);
      return;
    }
    command.run(argument);
  }

  function sync() {
    const prefix = /^\s*\/([a-z-]*)$/i.exec(input.value);
    if (!prefix || input.readOnly || document.activeElement !== input || input.value === dismissed) {
      close();
      return;
    }
    const next = commands.filter(({ name }) => name.startsWith(prefix[1].toLowerCase()));
    if (!next.length) {
      close();
      return;
    }
    selected = Math.max(0, next.indexOf(matches[selected]));
    matches = next;
    menu.replaceChildren(...matches.map((command, index) => {
      const option = element("div", "slash-command");
      option.id = `slash-command-${index}`;
      option.setAttribute("role", "option");
      option.append(element("code", "", `/${command.name}${command.argument ? " <问题>" : ""}`),
        element("span", "", command.description));
      option.addEventListener("pointerdown", (event) => event.preventDefault());
      option.addEventListener("click", () => execute(command));
      return option;
    }));
    menu.hidden = false;
    highlight();
  }

  function submit() {
    if (matches.length) {
      execute(matches[selected]);
      return true;
    }
    const text = input.value.trim();
    if (text === "/") {
      notify("输入指令名称，或从列表中选择。");
      return true;
    }
    const typed = /^\/([a-z-]+)(?:\s+([\s\S]*))?$/i.exec(text);
    if (!typed) return false;
    const command = commands.find(({ name }) => name === typed[1].toLowerCase());
    if (command) execute(command, typed[2]);
    else notify("未找到该指令。输入 / 查看可用指令。");
    return true;
  }

  input.addEventListener("input", () => { dismissed = null; });
  input.addEventListener("focus", sync);
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (event) => {
    if (!matches.length || event.isComposing || event.shiftKey) return;
    const { key } = event;
    if (!["ArrowDown", "ArrowUp", "Escape", "Tab", "Enter"].includes(key)) return;
    event.preventDefault();
    if (key === "Escape") {
      event.stopPropagation();
      dismissed = input.value;
      close();
    } else if (key === "Tab") {
      input.value = `/${matches[selected].name} `;
      input.dispatchEvent(new Event("input"));
    } else if (key === "Enter") {
      execute(matches[selected]);
    } else {
      const offset = key === "ArrowDown" ? 1 : -1;
      selected = (selected + offset + matches.length) % matches.length;
      highlight(true);
    }
  });
  return { sync, submit };
}
