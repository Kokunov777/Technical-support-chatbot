/* Чат-бот технической поддержки — клиентская логика (vanilla JS). */
"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const state = {
  user: null,
  config: null,
  chats: [],
  activeChatId: null,
  messages: [],
  docs: [],
  stats: null,
  sources: [],
  rag: true,
  busy: false,
  authMode: "login",
  adminMode: "admin",
  adminTab: "documents",
  lastLogId: null,
};

const STORAGE_THEME = "support-ai-theme";

function icon(name) {
  return `<svg aria-hidden="true"><use href="#i-${name}"></use></svg>`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function initials(name) {
  const clean = String(name || "?").trim();
  return clean.slice(0, 2).toUpperCase();
}

function formatTime(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const now = new Date();
  const sameDay = date.toDateString() === now.toDateString();
  if (sameDay) {
    return date.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit" });
}

function formatDateTime(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString("ru-RU", {
    day: "2-digit", month: "2-digit", year: "numeric",
    hour: "2-digit", minute: "2-digit",
  });
}

function formatBytes(bytes) {
  const value = Number(bytes || 0);
  if (value < 1024) return `${value} Б`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} КБ`;
  return `${(value / 1024 / 1024).toFixed(1)} МБ`;
}

function plural(count, forms) {
  const n = Math.abs(Number(count) || 0);
  const mod100 = n % 100;
  const mod10 = n % 10;
  if (mod100 >= 11 && mod100 <= 14) return forms[2];
  if (mod10 === 1) return forms[0];
  if (mod10 >= 2 && mod10 <= 4) return forms[1];
  return forms[2];
}

function toast(title, message = "", type = "info", timeout = 4200) {
  const container = $("#toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.innerHTML = `<div><b>${escapeHtml(title)}</b>${message ? `<span>${escapeHtml(message)}</span>` : ""}</div>`;
  container.appendChild(el);
  window.setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateX(18px)";
    window.setTimeout(() => el.remove(), 220);
  }, timeout);
}

class ApiError extends Error {
  constructor(message, status, detail) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function api(path, options = {}) {
  const opts = {
    method: options.method || "GET",
    credentials: "same-origin",
    headers: {},
  };
  if (options.body !== undefined) {
    if (options.isForm) {
      opts.body = options.body;
    } else {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(options.body);
    }
  }
  let response;
  try {
    response = await fetch(path, opts);
  } catch (error) {
    throw new ApiError("Нет соединения с сервером", 0, null);
  }
  let data = null;
  const text = await response.text();
  if (text) {
    try { data = JSON.parse(text); } catch { data = { detail: text }; }
  }
  if (!response.ok) {
    let detail = data && data.detail;
    let message;
    if (detail && typeof detail === "object") {
      message = detail.message || JSON.stringify(detail);
    } else {
      message = detail || `Ошибка ${response.status}`;
    }
    if (response.status === 401 && state.user) {
      state.user = null;
      showAuth();
      toast("Сессия завершена", "Войдите в систему снова", "warning");
    }
    throw new ApiError(message, response.status, detail);
  }
  return data;
}

/* ============================== Theme ============================== */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem(STORAGE_THEME, theme);
}

function toggleTheme() {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
}

/* ============================== Auth ============================== */
function setAuthMode(mode) {
  state.authMode = mode;
  $$(".auth-tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.authTab === mode));
  const isLogin = mode === "login";
  $("#auth-title").textContent = isLogin ? "Вход в систему" : "Создание аккаунта";
  $("#auth-subtitle").textContent = isLogin
    ? "Введите логин и пароль, чтобы продолжить"
    : "Зарегистрируйтесь, чтобы задавать вопросы по документации";
  $("#auth-submit").textContent = isLogin ? "Войти" : "Зарегистрироваться";
  $("#auth-password").autocomplete = isLogin ? "current-password" : "new-password";
  $("#auth-error").hidden = true;
}

function showAuth() {
  $("#app-view").hidden = true;
  $("#auth-view").hidden = false;
  $("#auth-error").hidden = true;
  window.setTimeout(() => $("#auth-username")?.focus(), 80);
}

function showApp() {
  $("#auth-view").hidden = true;
  $("#app-view").hidden = false;
}

function updateUserUI() {
  if (!state.user) return;
  $("#user-name").textContent = state.user.username;
  $("#user-role").textContent = state.user.role === "admin" ? "Администратор" : "Пользователь";
  $("#user-avatar").textContent = initials(state.user.username);
  const isAdmin = state.user.role === "admin";
  $("#admin-btn").hidden = !isAdmin;
  $("#admin-btn-top").hidden = !isAdmin;
}

async function submitAuth(event) {
  event.preventDefault();
  const username = $("#auth-username").value.trim();
  const password = $("#auth-password").value;
  const errorEl = $("#auth-error");
  const submit = $("#auth-submit");
  errorEl.hidden = true;
  submit.disabled = true;
  submit.textContent = state.authMode === "login" ? "Входим…" : "Создаём аккаунт…";
  try {
    const data = await api(state.authMode === "login" ? "/api/auth/login" : "/api/auth/register", {
      method: "POST",
      body: { username, password },
    });
    state.user = data.user;
    showApp();
    updateUserUI();
    await initApp();
    toast(
      state.authMode === "login" ? "Добро пожаловать" : "Аккаунт создан",
      state.user.username,
      "success",
    );
  } catch (error) {
    errorEl.textContent = error.message || "Не удалось выполнить вход";
    errorEl.hidden = false;
  } finally {
    submit.disabled = false;
    setAuthMode(state.authMode);
  }
}

async function logout() {
  try { await api("/api/auth/logout", { method: "POST" }); } catch { /* ignore */ }
  state.user = null;
  state.chats = [];
  state.messages = [];
  state.docs = [];
  state.sources = [];
  state.activeChatId = null;
  $("#chat-list").innerHTML = "";
  $("#messages").innerHTML = "";
  closeSources();
  showAuth();
  toast("Вы вышли из системы", "", "info");
}

/* ============================== Config / UI ============================== */
function updateProviderUI() {
  const config = state.config || {};
  const llm = config.llm || {};
  const indexInfo = config.index || {};
  const pill = $("#provider-pill");
  const label = llm.generative
    ? `LLM: ${llm.label || llm.provider || "подключена"}`
    : "Демо-режим · локальный поиск";
  pill.classList.toggle("demo", !llm.generative);
  pill.innerHTML = `<span class="pulse"></span><span>${escapeHtml(label)}</span>`;
  pill.title = [
    `LLM: ${llm.label || "—"}`,
    `Эмбеддинги: ${indexInfo.backend || "—"}`,
    `Чанков: ${indexInfo.chunks ?? 0}`,
  ].join("\n");

  const badge = $("#rag-badge");
  badge.className = `badge ${state.rag ? "badge-rag" : "badge-off"}`;
  badge.innerHTML = `<span class="dot"></span>${state.rag ? "RAG" : "без RAG"}`;
  badge.title = state.rag
    ? "Ответ формируется по базе знаний и содержит источники"
    : "Ответ формируется без доступа к базе знаний";

  if (config.max_upload_mb) $("#upload-limit").textContent = config.max_upload_mb;
}

function applyConfig() {
  const config = state.config || {};
  if (config.app_title) {
    document.title = `${config.app_title} — ассистент по документации`;
    $("#brand-title").textContent = config.app_title;
  }
  if (config.product_name) $("#brand-product").textContent = config.product_name;
  updateProviderUI();
}

function updateRagUI() {
  $("#rag-toggle").checked = state.rag;
  updateProviderUI();
}

async function refreshConfig() {
  try {
    state.config = await api("/api/config");
    applyConfig();
  } catch { /* ignore */ }
}

async function refreshStats() {
  if (!state.user) return;
  try {
    const data = await api("/api/stats");
    state.stats = data.stats;
    if (state.config) state.config.index = data.index || state.config.index;
    updateProviderUI();
    const count = data.stats?.documents ?? state.docs.length;
    $("#doc-count-badge").textContent = count;
    if (!state.messages.length) renderMessages();
  } catch { /* ignore */ }
}

/* ============================== App init ============================== */
async function bootstrap() {
  applyTheme(localStorage.getItem(STORAGE_THEME) || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  setAuthMode("login");
  bindEvents();
  try {
    state.config = await api("/api/config");
    applyConfig();
  } catch {
    toast("Сервер недоступен", "Проверьте, запущено ли приложение", "error");
  }
  try {
    const me = await api("/api/auth/me");
    if (me?.user) {
      state.user = me.user;
      showApp();
      updateUserUI();
      await initApp();
      return;
    }
  } catch { /* ignore */ }
  showAuth();
}

async function initApp() {
  updateUserUI();
  closeSidebar();
  await Promise.all([loadChats(), loadDocuments(), refreshStats()]);
  if (state.chats.length) {
    await openChat(state.chats[0].id, { silent: true });
  } else {
    state.activeChatId = null;
    state.messages = [];
    state.sources = [];
    renderMessages();
    renderSources();
    updateChatHeader();
    closeSources();
  }
  $("#message-input").focus();
}

/* ============================== Chats ============================== */
async function loadChats() {
  try {
    const data = await api("/api/chats");
    state.chats = data.chats || [];
    renderChatList();
  } catch (error) {
    if (error.status !== 401) toast("Не удалось загрузить диалоги", error.message, "error");
  }
}

function renderChatList() {
  const list = $("#chat-list");
  $("#chat-count").textContent = state.chats.length;
  if (!state.chats.length) {
    list.innerHTML = '<div class="chat-empty">Пока нет диалогов.<br>Задайте первый вопрос — он появится здесь.</div>';
    return;
  }
  list.innerHTML = state.chats.map((chat) => `
    <button class="chat-item ${chat.id === state.activeChatId ? "active" : ""}" data-chat-id="${escapeHtml(chat.id)}" title="${escapeHtml(chat.title)}">
      <span class="chat-icon">${icon("book")}</span>
      <span class="chat-body">
        <span class="chat-name">${escapeHtml(chat.title || "Новый диалог")}</span>
        <span class="chat-time">${formatTime(chat.updated_at)} · ${chat.message_count ?? 0} сообщ.</span>
      </span>
      <span class="chat-del" role="button" tabindex="0" data-delete-chat="${escapeHtml(chat.id)}" title="Удалить диалог">${icon("trash")}</span>
    </button>
  `).join("");
}

function newChat() {
  state.activeChatId = null;
  state.messages = [];
  state.sources = [];
  renderChatList();
  renderMessages();
  renderSources();
  updateChatHeader();
  closeSources();
  closeSidebar();
  updateRagUI();
  $("#message-input").focus();
}

async function openChat(chatId, options = {}) {
  if (!chatId) return;
  if (state.busy) {
    toast("Подождите", "Ассистент ещё формирует ответ", "warning");
    return;
  }
  state.activeChatId = chatId;
  renderChatList();
  closeSidebar();
  try {
    const data = await api(`/api/chats/${encodeURIComponent(chatId)}/messages`);
    if (state.activeChatId !== chatId) return;
    state.messages = data.messages || [];
    const lastAnswer = [...state.messages].reverse().find((m) => m.role === "assistant" && m.citations?.length);
    state.sources = lastAnswer ? lastAnswer.citations : [];
    renderMessages();
    renderSources();
    updateChatHeader();
    if (!options.silent) $("#message-input").focus();
  } catch (error) {
    if (error.status === 404) {
      state.activeChatId = null;
      await loadChats();
      newChat();
    } else if (error.status !== 401) {
      toast("Не удалось открыть диалог", error.message, "error");
    }
  }
}

async function deleteChat(chatId) {
  if (!window.confirm("Удалить этот диалог вместе с историей сообщений?")) return;
  try {
    await api(`/api/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" });
    if (state.activeChatId === chatId) {
      state.activeChatId = null;
      state.messages = [];
      state.sources = [];
      renderMessages();
      renderSources();
      updateChatHeader();
    }
    await loadChats();
    toast("Диалог удалён", "", "success");
  } catch (error) {
    toast("Не удалось удалить диалог", error.message, "error");
  }
}

function updateChatHeader() {
  const chat = state.chats.find((item) => item.id === state.activeChatId);
  $("#chat-title").textContent = chat?.title || "Новый диалог";
  if (state.messages.length) {
    const noun = plural(state.messages.length, ["сообщение", "сообщения", "сообщений"]);
    $("#chat-status").textContent = `${state.messages.length} ${noun} · ${state.rag ? "поиск по базе знаний" : "без базы знаний"}`;
  } else {
    $("#chat-status").textContent = "Готов помочь с документацией";
  }
}

/* ============================== Messages ============================== */
function renderMessages() {
  const container = $("#messages");
  if (!state.messages.length) {
    container.innerHTML = welcomeHtml();
    return;
  }
  const inner = document.createElement("div");
  inner.className = "messages-inner";
  state.messages.forEach((message, index) => {
    inner.appendChild(buildMessageElement(message, index));
  });
  container.innerHTML = "";
  container.appendChild(inner);
  scrollToBottom(false);
}

function welcomeHtml() {
  const stats = state.stats || {};
  const docs = stats.documents ?? state.docs.length ?? 0;
  const chunks = stats.chunks ?? state.config?.index?.chunks ?? 0;
  const suggestions = [
    ["Как сбросить пароль пользователя?", "Пошаговая инструкция для администратора", "shield"],
    ["Что делать при ошибке ERR-101?", "Нет соединения с сервером", "clock"],
    ["Не приходят уведомления на email", "Проверка SMTP и настроек профиля", "spark"],
    ["Как обновить АРМ «Диспетчер»?", "Резервная копия и порядок обновления", "book"],
  ];
  return `
    <div class="messages-inner">
      <div class="welcome">
        <div class="welcome-hero">
          <span class="welcome-kicker">${icon("spark")} RAG-ассистент</span>
          <h2>Чем помочь по документации?</h2>
          <p>Задайте вопрос по использованию ПО или типовой проблеме. Ассистент найдёт релевантные фрагменты руководств, сформирует ответ и покажет источники.</p>
          <div class="welcome-stats">
            <div class="welcome-stat"><b>${docs}</b><span>документов</span></div>
            <div class="welcome-stat"><b>${chunks}</b><span>фрагментов</span></div>
            <div class="welcome-stat"><b>${state.config?.llm?.generative ? "LLM" : "Local"}</b><span>режим ответа</span></div>
          </div>
        </div>
        <div class="suggestions">
          <p class="suggestions-title">Попробуйте спросить</p>
          <div class="suggestion-grid">
            ${suggestions.map(([question, hint, ico]) => `
              <button class="suggestion" data-question="${escapeHtml(question)}">
                ${icon(ico)}
                <span><b>${escapeHtml(question)}</b><span>${escapeHtml(hint)}</span></span>
              </button>
            `).join("")}
          </div>
        </div>
      </div>
    </div>
  `;
}

function buildMessageElement(message, index) {
  const wrapper = document.createElement("div");
  const isAssistant = message.role === "assistant";
  wrapper.className = `message ${isAssistant ? "assistant" : "user"}${message._error ? " error" : ""}`;

  const avatar = document.createElement("span");
  avatar.className = `avatar ${isAssistant ? "avatar-bot" : "avatar-user"}`;
  if (isAssistant) avatar.innerHTML = icon("logo");
  else avatar.textContent = initials(state.user?.username || "Я");

  const bubbleWrap = document.createElement("div");
  bubbleWrap.className = "bubble-wrap";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (isAssistant) {
    bubble.innerHTML = renderMarkdown(message.content || "", message.citations || [], index);
  } else {
    bubble.textContent = message.content || "";
  }
  bubbleWrap.appendChild(bubble);

  if (isAssistant && message.citations?.length) {
    bubbleWrap.appendChild(buildCitationChips(message.citations, index));
  }

  const meta = document.createElement("div");
  meta.className = "message-meta";
  const providerLabel = message._providerLabel || providerName(message.provider);
  meta.innerHTML = [
    isAssistant ? `<span>${escapeHtml(providerLabel)}</span>` : `<span>${formatTime(message.created_at) || "сейчас"}</span>`,
    isAssistant ? `<span class="sep"></span><span>${Math.round(Number(message.latency_ms || 0))} мс</span>` : "",
    isAssistant ? `<span class="sep"></span><span class="${message._useRag === false ? "" : "meta-rag"}">${message._useRag === false ? "без RAG" : "RAG"}</span>` : "",
  ].join("");
  if (isAssistant && message._error) {
    meta.innerHTML += `<span class="sep"></span><span style="color:var(--danger)">ошибка LLM</span>`;
  }

  const actions = document.createElement("div");
  actions.className = "message-actions";
  actions.innerHTML = `
    <button class="icon-btn" data-copy="${index}" title="Скопировать ответ" aria-label="Скопировать">${icon("copy")}</button>
    ${isAssistant && message._logId ? `
      <button class="icon-btn" data-feedback="1" data-log="${message._logId}" title="Ответ полезен" aria-label="Ответ полезен">${icon("thumb-up")}</button>
      <button class="icon-btn" data-feedback="-1" data-log="${message._logId}" title="Ответ не помог" aria-label="Ответ не помог">${icon("thumb-down")}</button>
    ` : ""}
  `;
  meta.appendChild(actions);
  bubbleWrap.appendChild(meta);

  if (isAssistant) {
    wrapper.appendChild(avatar);
    wrapper.appendChild(bubbleWrap);
  } else {
    wrapper.appendChild(bubbleWrap);
    wrapper.appendChild(avatar);
  }
  return wrapper;
}

function providerName(provider) {
  const map = {
    openai: "OpenAI GPT",
    yandex: "YandexGPT",
    gigachat: "GigaChat",
    ollama: "Ollama",
    extractive: "Локальный поиск",
  };
  return map[provider] || provider || "Ассистент";
}

function buildCitationChips(citations, messageIndex) {
  const div = document.createElement("div");
  div.className = "message-sources";
  div.innerHTML = `<span>Источники:</span>${citations.map((citation) => `
    <button class="source-chip" data-cite="${citation.index}" data-msg="${messageIndex}" title="${escapeHtml(citation.document_title)}">
      <b>[${citation.index}]</b><span>${escapeHtml(citation.document_title)}</span>
    </button>
  `).join("")}`;
  return div;
}

/* Small safe Markdown renderer: headings, lists, bold, inline code, citations. */
function renderMarkdown(text, citations = [], messageIndex = -1) {
  if (!text) return "";
  const codeBlocks = [];
  let source = escapeHtml(text);
  source = source.replace(/```[a-zA-Zа-яА-Я0-9_-]*\n?([\s\S]*?)```/g, (_, code) => {
    codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return `\u0000CODE${codeBlocks.length - 1}\u0000`;
  });

  const inline = (value) => {
    let result = value;
    result = result.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    result = result.replace(/`([^`]+)`/g, "<code>$1</code>");
    result = result.replace(/\[(\d+)\]/g, (_, number) => {
      const valid = citations.some((citation) => Number(citation.index) === Number(number));
      if (!valid) return `[${number}]`;
      return `<button type="button" class="citation-ref" data-cite="${number}" data-msg="${messageIndex}" title="Показать источник">${number}</button>`;
    });
    result = result.replace(/\u0000CODE(\d+)\u0000/g, (_, n) => codeBlocks[Number(n)] || "");
    return result;
  };

  const lines = source.split(/\r?\n/);
  const blocks = [];
  let paragraph = [];
  let list = null;

  const flushParagraph = () => {
    if (paragraph.length) {
      blocks.push(`<p>${inline(paragraph.join(" "))}</p>`);
      paragraph = [];
    }
  };
  const flushList = () => {
    if (list) {
      blocks.push(`<${list.type}>${list.items.map((item) => `<li>${inline(item)}</li>`).join("")}</${list.type}>`);
      list = null;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushParagraph();
      flushList();
      continue;
    }
    if (/^\u0000CODE\d+\u0000$/.test(line)) {
      flushParagraph();
      flushList();
      blocks.push(line.replace(/\u0000CODE(\d+)\u0000/g, (_, n) => codeBlocks[Number(n)] || ""));
      continue;
    }
    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      flushList();
      const level = Math.min(5, heading[1].length + 2);
      blocks.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      continue;
    }
    if (/^(-{3,}|\*{3,})$/.test(line)) {
      flushParagraph();
      flushList();
      blocks.push("<hr>");
      continue;
    }
    const unordered = line.match(/^[-*•]\s+(.+)$/);
    const ordered = line.match(/^\d+[.)]\s+(.+)$/);
    if (unordered) {
      flushParagraph();
      if (!list || list.type !== "ul") {
        flushList();
        list = { type: "ul", items: [] };
      }
      list.items.push(unordered[1]);
      continue;
    }
    if (ordered) {
      flushParagraph();
      if (!list || list.type !== "ol") {
        flushList();
        list = { type: "ol", items: [] };
      }
      list.items.push(ordered[1]);
      continue;
    }
    flushList();
    paragraph.push(line);
  }
  flushParagraph();
  flushList();
  return blocks.join("");
}

function scrollToBottom(smooth = true) {
  const container = $("#messages");
  if (!container) return;
  window.requestAnimationFrame(() => {
    container.scrollTo({ top: container.scrollHeight, behavior: smooth ? "smooth" : "auto" });
  });
}

function appendTyping() {
  const inner = $(".messages-inner");
  if (!inner) return;
  let typing = $("#typing-indicator");
  if (typing) return;
  typing = document.createElement("div");
  typing.id = "typing-indicator";
  typing.className = "message assistant";
  typing.innerHTML = `<span class="avatar avatar-bot">${icon("logo")}</span><div class="typing"><i></i><i></i><i></i></div>`;
  inner.appendChild(typing);
  scrollToBottom();
}

function setBusy(busy) {
  state.busy = busy;
  $("#send-btn").disabled = busy;
  $("#message-input").disabled = busy;
  $("#send-btn").style.opacity = busy ? ".55" : "";
  if (!busy) $("#message-input").focus();
}

/* ============================== Send ============================== */
async function ensureChat() {
  if (state.activeChatId) return state.activeChatId;
  const data = await api("/api/chats", { method: "POST", body: { title: "Новый диалог" } });
  const chat = data.chat;
  state.chats.unshift({ ...chat, message_count: 0 });
  state.activeChatId = chat.id;
  renderChatList();
  updateChatHeader();
  return chat.id;
}

async function sendMessage() {
  if (state.busy) return;
  const input = $("#message-input");
  const content = input.value.trim();
  if (!content) return;

  setBusy(true);
  input.value = "";
  autoResize(input);

  let chatId = state.activeChatId;
  try {
    chatId = await ensureChat();
  } catch (error) {
    setBusy(false);
    toast("Не удалось создать диалог", error.message, "error");
    return;
  }

  const optimistic = {
    role: "user",
    content,
    created_at: new Date().toISOString(),
    _temp: true,
  };
  state.messages.push(optimistic);
  renderMessages();
  appendTyping();
  updateChatHeader();

  try {
    const data = await api(`/api/chats/${encodeURIComponent(chatId)}/messages`, {
      method: "POST",
      body: { content, use_rag: state.rag },
    });
    state.messages.pop();
    state.messages.push(data.user_message);
    const assistant = data.assistant_message;
    assistant._logId = data.meta?.log_id;
    assistant._providerLabel = data.meta?.provider_label;
    assistant._useRag = data.meta?.use_rag;
    assistant._error = data.meta?.error;
    state.messages.push(assistant);
    state.sources = assistant.citations || [];
    renderMessages();
    renderSources();
    updateChatHeader();
    scrollToBottom();
    await loadChats();
    updateChatHeader();
    if (state.sources.length) {
      $("#sources-toggle").innerHTML = `${icon("book")}<span>Источники (${state.sources.length})</span>`;
    }
    if (data.meta?.error) {
      toast("LLM недоступна", "Ответ собран локально из документов", "warning");
    }
  } catch (error) {
    state.messages.pop();
    try {
      const data = await api(`/api/chats/${encodeURIComponent(chatId)}/messages`);
      state.messages = data.messages || [];
    } catch { /* ignore */ }
    state.messages.push({
      role: "assistant",
      content: `Не удалось получить ответ: ${error.message}. Проверьте соединение и попробуйте ещё раз.`,
      created_at: new Date().toISOString(),
      citations: [],
      _error: true,
    });
    renderMessages();
    updateChatHeader();
    toast("Ошибка запроса", error.message, "error");
  } finally {
    setBusy(false);
    await loadChats();
  }
}

function autoResize(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 180)}px`;
}

/* ============================== Sources ============================== */
function setSources(citations) {
  state.sources = citations || [];
  renderSources();
}

function renderSources() {
  const container = $("#sources-content");
  const sources = state.sources || [];
  $("#sources-count").textContent = `${sources.length} ${plural(sources.length, ["фрагмент", "фрагмента", "фрагментов"])}`;
  $("#sources-toggle").innerHTML = `${icon("book")}<span>Источники${sources.length ? ` (${sources.length})` : ""}</span>`;
  if (!sources.length) {
    container.innerHTML = `<div class="empty-sources">${icon("book")}<p>Здесь появятся фрагменты документов, на которые опирался ассистент.</p></div>`;
    return;
  }
  container.innerHTML = sources.map((source) => {
    const sub = [source.section ? `раздел: ${source.section}` : "", source.page ? `стр. ${source.page}` : ""].filter(Boolean).join(" · ");
    const score = Math.max(0, Math.min(1, Number(source.score || 0)));
    return `
      <div class="source-card" data-source-card="${source.index}">
        <div class="source-card-head">
          <span class="source-num">${source.index}</span>
          <div><h3>${escapeHtml(source.document_title)}</h3><p class="source-sub">${escapeHtml(sub || source.filename || "")}</p></div>
        </div>
        <p class="source-excerpt">${escapeHtml(source.excerpt || "")}</p>
        <div class="source-score">
          <div class="score-bar"><i style="width:${Math.round(score * 100)}%"></i></div>
          <span class="score-text">релевантность ${(score * 100).toFixed(0)}%</span>
        </div>
      </div>
    `;
  }).join("");
}

function openSources() {
  $("#sources-panel").classList.add("open");
  window.setTimeout(() => {
    const first = $(".source-card");
    if (first) first.scrollIntoView({ block: "nearest" });
  }, 260);
}

function closeSources() {
  $("#sources-panel").classList.remove("open");
}

function focusSource(index) {
  const card = $(`[data-source-card="${index}"]`);
  $$(".source-card").forEach((item) => item.classList.toggle("active", item === card));
  if (card) card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function openCitation(messageIndex, citeIndex) {
  const message = state.messages[Number(messageIndex)];
  if (message?.citations?.length) {
    setSources(message.citations);
  }
  openSources();
  window.setTimeout(() => focusSource(citeIndex), 80);
}

/* ============================== Documents ============================== */
async function loadDocuments() {
  try {
    const data = await api("/api/documents");
    state.docs = data.documents || [];
    $("#doc-count-badge").textContent = state.docs.length;
    renderDocuments();
  } catch (error) {
    if (error.status !== 401) {
      $("#documents-list").innerHTML = `<div class="empty-list">Не удалось загрузить документы: ${escapeHtml(error.message)}</div>`;
    }
  }
}

function renderDocuments() {
  const list = $("#documents-list");
  const docs = state.docs || [];
  const totalChunks = docs.reduce((sum, doc) => sum + Number(doc.chunks || 0), 0);
  $("#documents-summary").textContent = docs.length
    ? `${docs.length} документ${docs.length < 5 ? "а" : "ов"} · ${totalChunks} фрагментов`
    : "В базе знаний пока нет документов";
  if (!docs.length) {
    list.innerHTML = '<div class="empty-list">Загрузите руководство пользователя или FAQ, чтобы ассистент мог отвечать по документации.</div>';
    return;
  }
  list.innerHTML = docs.map((doc) => {
    const ext = String(doc.ext || "").replace(".", "").toLowerCase();
    const extClass = ext === "markdown" ? "md" : ext;
    const statusMap = { ready: "Готов", processing: "Индексация", error: "Ошибка" };
    const meta = [
      `${doc.pages || 0} стр.`,
      `${doc.chunks || 0} фрагм.`,
      formatBytes(doc.size),
      doc.uploaded_by_name ? `загрузил ${doc.uploaded_by_name}` : "демо-документ",
      formatDateTime(doc.created_at),
    ].filter(Boolean).join(" · ");
    return `
      <div class="doc-row" data-doc-id="${escapeHtml(doc.id)}">
        <span class="doc-ext ${escapeHtml(extClass)}">${escapeHtml(ext || "file")}</span>
        <div class="doc-main">
          <strong title="${escapeHtml(doc.filename)}">${escapeHtml(doc.title || doc.filename)}</strong>
          <span>${escapeHtml(meta)} <span class="status ${escapeHtml(doc.status)}">${statusMap[doc.status] || doc.status}</span></span>
          ${doc.status === "error" && doc.error ? `<span class="doc-error">${escapeHtml(doc.error)}</span>` : ""}
        </div>
        ${state.user?.role === "admin" ? `<button class="icon-btn danger" data-delete-doc="${escapeHtml(doc.id)}" title="Удалить документ">${icon("trash")}</button>` : ""}
      </div>
    `;
  }).join("");
}

async function deleteDocument(docId) {
  if (!window.confirm("Удалить документ из базы знаний? Чанки и эмбеддинги будут удалены.")) return;
  try {
    await api(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    toast("Документ удалён", "", "success");
    await loadDocuments();
    await refreshStats();
    await refreshConfig();
  } catch (error) {
    toast("Не удалось удалить документ", error.message, "error");
  }
}

function uploadRow(name) {
  const container = $("#upload-status");
  container.hidden = false;
  const row = document.createElement("div");
  row.className = "upload-item";
  row.innerHTML = `<span class="spin"></span><span>${escapeHtml(name)} — загрузка…</span>`;
  container.appendChild(row);
  return row;
}

function finishUploadRow(row, ok, text) {
  row.className = `upload-item ${ok ? "ok" : "err"}`;
  row.innerHTML = `<span>${ok ? "✓" : "✕"}</span><span>${escapeHtml(text)}</span>`;
  window.setTimeout(() => {
    row.remove();
    if (!$("#upload-status").children.length) $("#upload-status").hidden = true;
  }, 5500);
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const allowed = new Set(["pdf", "docx", "txt", "md", "markdown"]);
  const maxMb = Number(state.config?.max_upload_mb || 25);
  for (const file of files) {
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    if (!allowed.has(ext)) {
      toast("Формат не поддерживается", `${file.name}: нужен PDF, DOCX, TXT или MD`, "error");
      continue;
    }
    if (file.size > maxMb * 1024 * 1024) {
      toast("Файл слишком большой", `${file.name}: максимум ${maxMb} МБ`, "error");
      continue;
    }
    const row = uploadRow(file.name);
    const form = new FormData();
    form.append("file", file);
    try {
      const data = await api("/api/documents", { method: "POST", body: form, isForm: true });
      finishUploadRow(row, true, `${file.name} — ${data.document?.chunks || 0} фрагментов`);
      toast("Документ добавлен", file.name, "success");
    } catch (error) {
      finishUploadRow(row, false, `${file.name} — ${error.message}`);
      toast("Не удалось загрузить", `${file.name}: ${error.message}`, "error", 6000);
    }
  }
  $("#file-input").value = "";
  await loadDocuments();
  await refreshStats();
  await refreshConfig();
}

/* ============================== Admin ============================== */
function openAdmin(tab = "documents") {
  if (state.user?.role !== "admin") return;
  state.adminMode = "admin";
  $("#admin-title").textContent = "Админ-панель";
  $("#admin-subtitle").textContent = "Документы, статистика и журнал запросов";
  $$(".admin-only").forEach((el) => { el.hidden = false; });
  $$(".admin-tab").forEach((button) => { button.hidden = false; });
  switchAdminTab(tab);
  const dialog = $("#admin-dialog");
  if (!dialog.open) dialog.showModal();
  loadDocuments();
}

function openKnowledge() {
  state.adminMode = "knowledge";
  $("#admin-title").textContent = "База знаний";
  $("#admin-subtitle").textContent = "Документы, по которым отвечает ассистент";
  $$(".admin-only").forEach((el) => { el.hidden = true; });
  $$(".admin-tab").forEach((button) => {
    button.hidden = button.dataset.adminTab !== "documents";
  });
  switchAdminTab("documents");
  const dialog = $("#admin-dialog");
  if (!dialog.open) dialog.showModal();
  loadDocuments();
}

function switchAdminTab(tab) {
  if (state.adminMode !== "admin" && tab !== "documents") tab = "documents";
  state.adminTab = tab;
  $$(".admin-tab").forEach((button) => button.classList.toggle("active", button.dataset.adminTab === tab));
  $$(".admin-pane").forEach((pane) => pane.classList.toggle("active", pane.id === `pane-${tab}`));
  if (tab === "stats") loadAdminStats();
  if (tab === "logs") loadLogs();
}

async function loadAdminStats() {
  const cards = $("#stats-cards");
  cards.innerHTML = '<div class="stat-card"><span>Загрузка…</span><b>—</b></div>';
  try {
    const data = await api("/api/admin/stats");
    const stats = data.stats || {};
    const index = data.index || {};
    const totalFeedback = (stats.feedback_good || 0) + (stats.feedback_bad || 0);
    const goodPercent = totalFeedback ? Math.round((stats.feedback_good / totalFeedback) * 100) : 0;
    cards.innerHTML = [
      ["Документы", stats.documents ?? 0, "в базе знаний"],
      ["Фрагменты", stats.chunks ?? 0, "векторный индекс"],
      ["Запросы", stats.queries ?? 0, `пользователей: ${stats.users ?? 0}`],
      ["Средний ответ", `${stats.avg_latency_ms ?? 0} мс`, `сообщений: ${stats.messages ?? 0}`],
    ].map(([label, value, sub]) => `<div class="stat-card"><span>${label}</span><b>${value}</b><small>${sub}</small></div>`).join("");

    const indexRows = [
      ["Провайдер", index.backend || "—"],
      ["Чанков", index.chunks ?? 0],
      ["Размерность", index.dimensions ?? 0],
      ["Статус", index.loaded ? "загружен" : "не загружен"],
      ["Обновлён", formatDateTime(index.updated_at)],
      ["Отпечаток", index.fingerprint || "—"],
    ];
    $("#index-info").innerHTML = indexRows.map(([k, v]) => `<span class="k">${escapeHtml(k)}</span><span class="v">${escapeHtml(v)}</span>`).join("");

    const providers = stats.providers || [];
    const maxCount = Math.max(1, ...providers.map((item) => item.count));
    $("#provider-stats").innerHTML = providers.length
      ? providers.map((item) => `
          <div class="provider-row">
            <span title="${escapeHtml(item.provider)}">${escapeHtml(providerName(item.provider))}</span>
            <span class="provider-track"><i style="width:${Math.round((item.count / maxCount) * 100)}%"></i></span>
            <b>${item.count}</b>
          </div>
        `).join("")
      : '<p class="empty-list">Пока нет запросов.</p>';

    $("#feedback-stats").innerHTML = `
      <div class="feedback-stat feedback-good">${icon("thumb-up")}<b>${stats.feedback_good ?? 0}</b><span>полезно</span></div>
      <div class="feedback-stat feedback-bad">${icon("thumb-down")}<b>${stats.feedback_bad ?? 0}</b><span>не помогло</span></div>
      <div class="feedback-ratio">
        <div class="bar"><i style="width:${goodPercent}%"></i><i style="width:${100 - goodPercent}%"></i></div>
        <p>${totalFeedback ? `${goodPercent}% положительных оценок` : "Оценок пока нет — поставьте лайк под ответом ассистента"}</p>
      </div>
    `;
  } catch (error) {
    cards.innerHTML = `<div class="empty-list">Не удалось загрузить статистику: ${escapeHtml(error.message)}</div>`;
  }
}

async function loadLogs() {
  const container = $("#logs-list");
  container.innerHTML = '<div class="empty-list">Загрузка…</div>';
  try {
    const data = await api("/api/admin/logs?limit=150");
    const logs = data.logs || [];
    if (!logs.length) {
      container.innerHTML = '<div class="empty-list">Запросов пока нет.</div>';
      return;
    }
    container.innerHTML = logs.map((log) => {
      const feedback = log.feedback === 1 ? "good" : log.feedback === -1 ? "bad" : "";
      const feedbackLabel = log.feedback === 1 ? "👍" : log.feedback === -1 ? "👎" : "—";
      const retrieved = (log.retrieved || []).map((item) => `${escapeHtml(item.filename)} (${item.score})`).join(", ") || "—";
      return `
        <details class="log-row">
          <summary>
            <span class="log-time">${formatDateTime(log.created_at)}</span>
            <span class="log-user">${escapeHtml(log.username || "—")}</span>
            <span class="log-question">${escapeHtml(log.question)}</span>
            <span class="log-provider">${escapeHtml(providerName(log.provider))}</span>
            <span class="log-flag ${log.use_rag ? "" : "no"}">${log.use_rag ? "RAG" : "noRAG"}</span>
          </summary>
          <dl class="log-body">
            <dt>Вопрос</dt><dd>${escapeHtml(log.question)}</dd>
            <dt>Ответ</dt><dd class="answer">${escapeHtml(log.answer)}</dd>
            <dt>Найденные фрагменты</dt><dd>${retrieved}</dd>
            <dt>Метаданные</dt><dd>${escapeHtml(log.provider || "—")} · ${Math.round(Number(log.latency_ms || 0))} мс · оценка: ${feedbackLabel}</dd>
          </dl>
        </details>
      `;
    }).join("");
  } catch (error) {
    container.innerHTML = `<div class="empty-list">Не удалось загрузить журнал: ${escapeHtml(error.message)}</div>`;
  }
}

async function runCompare(event) {
  event.preventDefault();
  const question = $("#compare-input").value.trim();
  if (!question) return;
  const result = $("#compare-result");
  result.innerHTML = '<div class="compare-empty">Сравниваем ответы… Это может занять несколько секунд.</div>';
  try {
    const data = await api("/api/compare", { method: "POST", body: { question } });
    const renderCard = (item, noRag) => `
      <article class="compare-card ${noRag ? "no-rag" : ""}">
        <header><strong>${noRag ? "Без RAG" : "С RAG"}</strong><span>${escapeHtml(item.provider_label || item.provider)} · ${Math.round(item.latency_ms)} мс</span></header>
        <div class="compare-body">${renderMarkdown(item.answer || "")}</div>
        <div class="compare-citations">${(item.citations || []).length ? `Источников: ${item.citations.length}` : "Источники не использовались"}</div>
      </article>
    `;
    result.innerHTML = renderCard(data.rag, false) + renderCard(data.no_rag, true);
  } catch (error) {
    result.innerHTML = `<div class="compare-empty">Не удалось выполнить сравнение: ${escapeHtml(error.message)}</div>`;
  }
}

/* ============================== Sidebar / mobile ============================== */
function openSidebar() {
  $("#sidebar").classList.add("open");
  $("#mobile-overlay").classList.add("open");
}

function closeSidebar() {
  $("#sidebar").classList.remove("open");
  $("#mobile-overlay").classList.remove("open");
}

/* ============================== Events ============================== */
function bindEvents() {
  $$(".auth-tab").forEach((tab) => tab.addEventListener("click", () => setAuthMode(tab.dataset.authTab)));
  $("#auth-form").addEventListener("submit", submitAuth);
  $("#logout-btn").addEventListener("click", logout);
  $("#theme-btn").addEventListener("click", toggleTheme);

  $("#new-chat-btn").addEventListener("click", newChat);
  $("#chat-list").addEventListener("click", (event) => {
    const deleteButton = event.target.closest("[data-delete-chat]");
    if (deleteButton) {
      event.stopPropagation();
      deleteChat(deleteButton.dataset.deleteChat);
      return;
    }
    const chatButton = event.target.closest("[data-chat-id]");
    if (chatButton) openChat(chatButton.dataset.chatId);
  });
  $("#chat-list").addEventListener("keydown", (event) => {
    const deleteButton = event.target.closest("[data-delete-chat]");
    if (deleteButton && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      event.stopPropagation();
      deleteChat(deleteButton.dataset.deleteChat);
    }
  });

  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage();
  });
  const input = $("#message-input");
  input.addEventListener("input", () => autoResize(input));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendMessage();
    }
  });
  $("#rag-toggle").addEventListener("change", (event) => {
    state.rag = event.target.checked;
    updateRagUI();
    updateChatHeader();
  });

  $("#messages").addEventListener("click", (event) => {
    const suggestion = event.target.closest("[data-question]");
    if (suggestion) {
      input.value = suggestion.dataset.question;
      autoResize(input);
      sendMessage();
      return;
    }
    const citation = event.target.closest("[data-cite]");
    if (citation) {
      openCitation(citation.dataset.msg ?? -1, citation.dataset.cite);
      return;
    }
    const copy = event.target.closest("[data-copy]");
    if (copy) {
      const message = state.messages[Number(copy.dataset.copy)];
      if (message?.content) {
        navigator.clipboard?.writeText(message.content).then(
          () => toast("Скопировано", "Текст ответа в буфере обмена", "success", 2200),
          () => toast("Не удалось скопировать", "", "error"),
        );
      }
      return;
    }
    const feedback = event.target.closest("[data-feedback]");
    if (feedback) {
      sendFeedback(Number(feedback.dataset.log), Number(feedback.dataset.feedback), feedback);
    }
  });

  $("#sources-toggle").addEventListener("click", () => {
    if ($("#sources-panel").classList.contains("open")) closeSources();
    else openSources();
  });
  $("#sources-close").addEventListener("click", closeSources);

  $("#knowledge-btn").addEventListener("click", openKnowledge);
  $("#admin-btn").addEventListener("click", () => openAdmin("documents"));
  $("#admin-btn-top").addEventListener("click", () => openAdmin("documents"));
  $("#admin-close").addEventListener("click", () => $("#admin-dialog").close());
  $("#admin-dialog").addEventListener("click", (event) => {
    if (event.target === $("#admin-dialog")) $("#admin-dialog").close();
  });
  $$(".admin-tab").forEach((button) => {
    button.addEventListener("click", () => switchAdminTab(button.dataset.adminTab));
  });

  $("#browse-btn").addEventListener("click", (event) => {
    event.stopPropagation();
    $("#file-input").click();
  });
  $("#upload-zone").addEventListener("click", (event) => {
    if (!event.target.closest("button")) $("#file-input").click();
  });
  $("#file-input").addEventListener("change", (event) => uploadFiles(event.target.files));
  ["dragenter", "dragover"].forEach((type) => {
    $("#upload-zone").addEventListener(type, (event) => {
      event.preventDefault();
      $("#upload-zone").classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((type) => {
    $("#upload-zone").addEventListener(type, (event) => {
      event.preventDefault();
      $("#upload-zone").classList.remove("dragover");
    });
  });
  $("#upload-zone").addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));

  $("#documents-list").addEventListener("click", (event) => {
    const button = event.target.closest("[data-delete-doc]");
    if (button) deleteDocument(button.dataset.deleteDoc);
  });

  $("#reindex-btn").addEventListener("click", async () => {
    if (!window.confirm("Переиндексировать все документы? Это может занять некоторое время.")) return;
    const button = $("#reindex-btn");
    button.disabled = true;
    button.textContent = "Индексация…";
    try {
      const result = await api("/api/documents/reindex", { method: "POST" });
      toast("Переиндексация завершена", `Успешно: ${result.ok}, ошибок: ${result.failed}`, result.failed ? "warning" : "success");
      await loadDocuments();
      await refreshStats();
      await refreshConfig();
    } catch (error) {
      toast("Ошибка переиндексации", error.message, "error");
    } finally {
      button.disabled = false;
      button.textContent = "Переиндексировать";
    }
  });

  $("#logs-refresh").addEventListener("click", loadLogs);
  $("#compare-form").addEventListener("submit", runCompare);

  $("#mobile-menu-btn").addEventListener("click", openSidebar);
  $("#mobile-overlay").addEventListener("click", closeSidebar);

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeSidebar();
      closeSources();
    }
  });
  window.addEventListener("resize", () => {
    if (window.innerWidth > 920) closeSidebar();
  });
}

async function sendFeedback(logId, value, button) {
  if (!logId) return;
  const wrap = button.closest(".message-actions");
  $$("[data-feedback]", wrap).forEach((item) => {
    item.classList.remove("active", "active-down");
  });
  if (value === 1) button.classList.add("active");
  else if (value === -1) button.classList.add("active-down");
  try {
    await api(`/api/feedback/${logId}`, { method: "POST", body: { value } });
    toast(value === 1 ? "Спасибо за оценку" : "Спасибо, учтём", "", "success", 2200);
  } catch (error) {
    toast("Не удалось сохранить оценку", error.message, "error");
  }
}

bootstrap();
