"use strict";

const appTitleEl = document.getElementById("app-title");
const badgeBackendEl = document.getElementById("badge-backend");
const badgeDatabaseEl = document.getElementById("badge-database");
const badgeGeminiEl = document.getElementById("badge-gemini");
const badgeChatbotEl = document.getElementById("badge-chatbot");
const refreshStatusBtn = document.getElementById("refresh-status-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const setupBannerEl = document.getElementById("setup-banner");
const setupBannerTextEl = document.getElementById("setup-banner-text");
const messagesEl = document.getElementById("messages");
const chatFormEl = document.getElementById("chat-form");
const messageInputEl = document.getElementById("message-input");
const sendBtnEl = document.getElementById("send-btn");

function createSessionId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `sess-${Date.now().toString(36)}-${Math.random().toString(16).slice(2, 10)}`;
}

let activeSessionId = (() => {
  try {
    const existing = sessionStorage.getItem("chatbot_session_id");
    if (existing) return existing;
    const created = createSessionId();
    sessionStorage.setItem("chatbot_session_id", created);
    return created;
  } catch {
    return createSessionId();
  }
})();

function resetConversationSession() {
  activeSessionId = createSessionId();
  try {
    sessionStorage.setItem("chatbot_session_id", activeSessionId);
  } catch {
    // Ignore storage unavailability
  }
  messagesEl.innerHTML = "";
  appendMessage(
    "system",
    "Welcome",
    "Started a new conversation. Ask a question in English, Hindi, or Hinglish."
  );
}

function setBadgeState(element, text, variant) {
  element.textContent = text;
  element.className = `status-pill status-${variant}`;
}

function appendInlineNodes(parent, text) {
  const tokenRegex = /(`[^`]+`|\*\*[^*]+\*\*|<br\s*\/?>)/gi;
  let lastIndex = 0;
  let match;
  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (/^<br\s*\/?>$/i.test(token)) {
      parent.appendChild(document.createElement("br"));
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    } else if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    }
    lastIndex = tokenRegex.lastIndex;
  }
  if (lastIndex < text.length) {
    parent.appendChild(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderFormattedText(container, rawText) {
  const lines = String(rawText || "").replace(/\r\n/g, "\n").split("\n");
  let idx = 0;

  while (idx < lines.length) {
    const line = lines[idx];
    const trimmed = line.trim();

    if (!trimmed) {
      idx += 1;
      continue;
    }

    // Markdown table block
    if (
      trimmed.startsWith("|") &&
      idx + 1 < lines.length &&
      /^\|?[\s:|-]+\|/.test(lines[idx + 1].trim())
    ) {
      const table = document.createElement("table");
      table.className = "md-table";
      const parseRow = (rowLine) =>
        rowLine
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((cell) => cell.trim());

      const thead = document.createElement("thead");
      const headTr = document.createElement("tr");
      parseRow(lines[idx]).forEach((cell) => {
        const th = document.createElement("th");
        appendInlineNodes(th, cell);
        headTr.appendChild(th);
      });
      thead.appendChild(headTr);
      table.appendChild(thead);

      idx += 2; // Skip header & separator line
      const tbody = document.createElement("tbody");
      while (idx < lines.length && lines[idx].trim().startsWith("|")) {
        const tr = document.createElement("tr");
        parseRow(lines[idx]).forEach((cell) => {
          const td = document.createElement("td");
          appendInlineNodes(td, cell);
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
        idx += 1;
      }
      table.appendChild(tbody);
      container.appendChild(table);
      continue;
    }

    // Markdown headings
    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = Math.min(4, Math.max(2, headingMatch[1].length));
      const h = document.createElement(`h${level}`);
      h.className = "md-heading";
      appendInlineNodes(h, headingMatch[2]);
      container.appendChild(h);
      idx += 1;
      continue;
    }

    // Unordered list
    if (/^[-*•]\s+/.test(trimmed)) {
      const ul = document.createElement("ul");
      ul.className = "md-list";
      while (idx < lines.length && /^[-*•]\s+/.test(lines[idx].trim())) {
        const li = document.createElement("li");
        appendInlineNodes(li, lines[idx].trim().replace(/^[-*•]\s+/, ""));
        ul.appendChild(li);
        idx += 1;
      }
      container.appendChild(ul);
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const ol = document.createElement("ol");
      ol.className = "md-list";
      while (idx < lines.length && /^\d+\.\s+/.test(lines[idx].trim())) {
        const li = document.createElement("li");
        appendInlineNodes(li, lines[idx].trim().replace(/^\d+\.\s+/, ""));
        ol.appendChild(li);
        idx += 1;
      }
      container.appendChild(ol);
      continue;
    }

    // Regular paragraph lines grouped cleanly
    const paraLines = [];
    while (
      idx < lines.length &&
      lines[idx].trim() &&
      !/^#{1,4}\s+/.test(lines[idx].trim()) &&
      !/^[-*•]\s+/.test(lines[idx].trim()) &&
      !/^\d+\.\s+/.test(lines[idx].trim()) &&
      !(lines[idx].trim().startsWith("|") && idx + 1 < lines.length && /^\|?[\s:|-]+\|/.test(lines[idx + 1].trim()))
    ) {
      paraLines.push(lines[idx].trim());
      idx += 1;
    }
    const p = document.createElement("p");
    p.className = "md-paragraph";
    appendInlineNodes(p, paraLines.join(" "));
    container.appendChild(p);
  }
}

function isSafeHttpUrl(value) {
  if (typeof value !== "string") return false;
  const trimmed = value.trim();
  return /^https?:\/\//i.test(trimmed);
}

function formatPublishedDate(rawDate) {
  if (typeof rawDate !== "string" || !rawDate.trim()) return "";
  const cleaned = rawDate.trim();
  const parsed = new Date(cleaned);
  if (Number.isNaN(parsed.getTime())) {
    return cleaned;
  }
  return parsed.toISOString().slice(0, 10);
}

function renderSourcesSection(article, sources, sourceSummary, status) {
  if (status === "conversational" || status === "clarification_needed") {
    return;
  }

  const section = document.createElement("section");
  section.className = "message-sources";
  section.setAttribute("aria-label", "Sources and References");

  const heading = document.createElement("div");
  heading.className = "sources-heading";
  heading.textContent = "Sources & References";
  section.appendChild(heading);

  const list = Array.isArray(sources) ? sources : [];
  if (list.length === 0 || sourceSummary?.has_sources === false) {
    const note = document.createElement("div");
    note.className = "sources-note";
    note.textContent =
      sourceSummary?.status_message ||
      "This answer could not be linked to a specific reliable source.";
    section.appendChild(note);
    article.appendChild(section);
    return;
  }

  const articleSources = list.filter((s) => s.source_type === "article");
  const dbSources = list.filter(
    (s) => s.source_type === "database" || s.source_type === "unavailable"
  );
  const otherSources = list.filter(
    (s) =>
      s.source_type !== "article" &&
      s.source_type !== "database" &&
      s.source_type !== "unavailable"
  );

  if (articleSources.length === 0) {
    const note = document.createElement("div");
    note.className = "sources-note";
    note.textContent =
      sourceSummary?.status_message ||
      "Article-level source information is unavailable. Showing available database/source details instead.";
    section.appendChild(note);
  }

  if (articleSources.length > 0) {
    const ol = document.createElement("ol");
    ol.className = "sources-list";

    articleSources.forEach((item) => {
      const li = document.createElement("li");
      li.className = "source-item";

      const titleRow = document.createElement("div");
      titleRow.className = "source-title-row";
      const displayTitle = item.title || item.url || "Untitled article";

      if (isSafeHttpUrl(item.url)) {
        const link = document.createElement("a");
        link.className = "source-link";
        link.href = item.url.trim();
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = displayTitle;
        titleRow.appendChild(link);
      } else {
        const span = document.createElement("span");
        span.className = "source-title-text";
        span.textContent = displayTitle;
        titleRow.appendChild(span);
      }
      li.appendChild(titleRow);

      const metaParts = [];
      if (item.publisher) {
        metaParts.push(item.publisher);
      } else if (item.source_name) {
        metaParts.push(item.source_name);
      }
      if (item.source_name && item.publisher && item.source_name !== item.publisher) {
        metaParts.push(`Source: ${item.source_name}`);
      }
      const dateStr = formatPublishedDate(item.published_at);
      if (dateStr) {
        metaParts.push(dateStr);
      }
      if (item.database || item.table) {
        const dbTag = [item.database, item.table].filter(Boolean).join(" • ");
        metaParts.push(dbTag);
      }
      if (item.details) {
        metaParts.push(item.details);
      }

      if (metaParts.length > 0) {
        const metaLine = document.createElement("div");
        metaLine.className = "source-meta";
        metaLine.textContent = metaParts.join(" | ");
        li.appendChild(metaLine);
      }

      ol.appendChild(li);
    });

    section.appendChild(ol);
  }

  const remainingDb = [...dbSources, ...otherSources];
  if (remainingDb.length > 0) {
    const dbBox = document.createElement("div");
    dbBox.className = "sources-db-summary";
    remainingDb.forEach((item) => {
      const row = document.createElement("div");
      row.className = "source-db-item";
      const parts = [];
      if (item.database) parts.push(`Database: ${item.database}`);
      if (item.table) parts.push(`Table: ${item.table}`);
      if (typeof item.matched_rows === "number") {
        parts.push(`Matched records: ${item.matched_rows}`);
      }
      if (item.details) parts.push(item.details);
      if (parts.length === 0 && item.source) parts.push(`Source: ${item.source}`);
      row.textContent = parts.join(" • ");
      if (row.textContent) {
        dbBox.appendChild(row);
      }
    });
    if (dbBox.childElementCount > 0) {
      section.appendChild(dbBox);
    }
  }

  article.appendChild(section);
}

function appendMessage(role, label, text, options = {}) {
  const {
    sources = [],
    sourceSummary = null,
    status = "conversational",
  } = options;

  const article = document.createElement("article");
  article.className = `message message-${role}`;

  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = label;

  const body = document.createElement("div");
  body.className = role === "assistant" ? "message-body message-markdown" : "message-body";
  if (role === "assistant") {
    renderFormattedText(body, text);
  } else {
    body.textContent = text;
  }

  article.appendChild(meta);
  article.appendChild(body);

  if (role === "assistant") {
    renderSourcesSection(article, sources, sourceSummary, status);
  }

  messagesEl.appendChild(article);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function fetchHealthStatus() {
  try {
    const response = await fetch("/api/health", {
      method: "GET",
      headers: { Accept: "application/json" },
    });

    if (!response.ok) {
      throw new Error(`Health check returned HTTP ${response.status}`);
    }

    const data = await response.json();
    if (data.app_name) {
      appTitleEl.textContent = data.app_name;
      document.title = data.app_name;
    }

    if (data.application_ready !== false) {
      setBadgeState(badgeBackendEl, "Application: Ready", "ok");
    } else {
      setBadgeState(badgeBackendEl, "Application: Not Ready", "warn");
    }

    if (data.gemini_configured) {
      setBadgeState(badgeGeminiEl, "Gemini: Configured", "ok");
    } else {
      setBadgeState(badgeGeminiEl, "Gemini: Not Configured", "warn");
    }

    if (data.database && data.database.connected) {
      const sourceLabel = data.database.source_type ? ` (${data.database.source_type})` : "";
      setBadgeState(badgeDatabaseEl, `Database: Connected${sourceLabel}`, "ok");
    } else {
      setBadgeState(badgeDatabaseEl, "Database: Not Connected", "warn");
    }

    const chatbotReady = Boolean(data.chatbot_ready ?? data.rag_ready);
    if (chatbotReady) {
      setBadgeState(badgeChatbotEl, "Chatbot: Ready", "ok");
      setupBannerEl.hidden = true;
    } else {
      setBadgeState(badgeChatbotEl, "Chatbot: Not Ready", "warn");
      setupBannerEl.hidden = false;
      const dbMessage = data.database?.message || "No database is connected yet.";
      const geminiNote = data.gemini_configured
        ? "Gemini API key is configured."
        : "Gemini API key is not configured yet in .env.";
      setupBannerTextEl.textContent =
        `${dbMessage} ${geminiNote} Chatbot cannot provide database-grounded answers until a database is connected.`;
    }
  } catch (error) {
    setBadgeState(badgeBackendEl, "Application: Unreachable", "error");
    setBadgeState(badgeGeminiEl, "Gemini: Unknown", "neutral");
    setBadgeState(badgeDatabaseEl, "Database: Unknown", "neutral");
    setBadgeState(badgeChatbotEl, "Chatbot: Not Ready", "error");
    setupBannerEl.hidden = false;
    setupBannerTextEl.textContent = `Unable to reach backend health endpoint (${error.message}).`;
  }
}

function autoResizeInput() {
  messageInputEl.style.height = "auto";
  messageInputEl.style.height = `${Math.min(messageInputEl.scrollHeight, 150)}px`;
}

async function handleChatSubmit(event) {
  event.preventDefault();
  const question = messageInputEl.value.trim();
  if (!question) {
    return;
  }

  appendMessage("user", "You", question);
  messageInputEl.value = "";
  autoResizeInput();
  sendBtnEl.disabled = true;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ message: question, session_id: activeSessionId }),
    });

    const data = await response.json().catch(() => ({}));
    if (data.session_id) {
      activeSessionId = data.session_id;
    }

    const requestTag = data.request_id ? ` [ID: ${data.request_id.slice(0, 12)}]` : "";

    if (response.status === 503 && data.status === "not_ready") {
      appendMessage(
        "notice",
        `Setup Required${requestTag}`,
        data.message || "The chatbot is not ready for database-grounded answers yet."
      );
      return;
    }

    if (data.status === "clarification_needed") {
      appendMessage(
        "notice",
        `Clarification Needed${requestTag}`,
        data.answer || "Could you clarify your question?"
      );
      return;
    }

    if (!response.ok) {
      appendMessage(
        "error",
        `Error${requestTag}`,
        data.message || data.detail || `Request failed with status ${response.status}.`
      );
      return;
    }

    const assistantLabel =
      data.query_understanding?.asks_technical_details && data.model
        ? `Assistant (${data.model})`
        : "Assistant";
    appendMessage("assistant", assistantLabel, data.answer, {
      sources: data.sources || [],
      sourceSummary: data.source_summary || null,
      status: data.status || "answered",
    });
  } catch (error) {
    appendMessage("error", "Network Error", `Could not contact backend: ${error.message}`);
  } finally {
    sendBtnEl.disabled = false;
    messageInputEl.focus();
  }
}

messageInputEl.addEventListener("input", autoResizeInput);
messageInputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatFormEl.requestSubmit();
  }
});

chatFormEl.addEventListener("submit", handleChatSubmit);
refreshStatusBtn.addEventListener("click", fetchHealthStatus);
if (newChatBtn) {
  newChatBtn.addEventListener("click", resetConversationSession);
}

document.addEventListener("DOMContentLoaded", fetchHealthStatus);
