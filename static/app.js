(() => {
  const sidebar = document.getElementById("sidebar");
  const toggleSidebarBtn = document.getElementById("toggle-sidebar-btn");
  const subjectInput = document.getElementById("subject-input");
  const levelSelect = document.getElementById("level-select");
  const modeSelect = document.getElementById("mode-select");
  const modelSelect = document.getElementById("model-select");
  const apiKeyInput = document.getElementById("api-key-input");
  const keyStatus = document.getElementById("key-status");
  const resetBtn = document.getElementById("reset-btn");

  const activeTopicLabel = document.getElementById("active-topic-label");
  const activeLevelLabel = document.getElementById("active-level-label");
  const activeModeLabel = document.getElementById("active-mode-label");

  const messagesEl = document.getElementById("messages");
  const welcomeCard = document.getElementById("welcome-card");
  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const sendBtn = document.getElementById("send-btn");

  const SESSION_STORAGE_KEY = "tutor_session_id";
  const API_KEY_STORAGE_KEY = "tutor_gemini_api_key";

  function getOrCreateSessionId() {
    let id = sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (!id) {
      id = (crypto.randomUUID && crypto.randomUUID()) || `sess-${Date.now()}`;
      sessionStorage.setItem(SESSION_STORAGE_KEY, id);
    }
    return id;
  }

  let sessionId = getOrCreateSessionId();
  let envHasApiKey = false;
  let defaultLiveModel = "gemini-4-hydrogen";
  let isStreaming = false;

  const savedKey = sessionStorage.getItem(API_KEY_STORAGE_KEY);
  if (savedKey) {
    apiKeyInput.value = savedKey;
  }

  function escapeHtml(text) {
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInline(rawText) {
    const parts = rawText.split(/(`[^`]+`)/g);
    return parts
      .map((part) => {
        if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
          return `<code>${escapeHtml(part.slice(1, -1))}</code>`;
        }
        return escapeHtml(part)
          .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
          .replace(/\*([^*]+)\*/g, "<em>$1</em>");
      })
      .join("");
  }

  function renderMarkdown(rawText) {
    const text = (rawText || "").replace(/\r\n/g, "\n");
    const segments = text.split(/```/);
    const htmlParts = [];

    for (let i = 0; i < segments.length; i += 1) {
      if (i % 2 === 1) {
        const lines = segments[i].split("\n");
        if (lines.length > 1 && /^[a-zA-Z0-9_+-]+$/.test(lines[0].trim())) {
          lines.shift();
        }
        htmlParts.push(`<pre><code>${escapeHtml(lines.join("\n"))}</code></pre>`);
        continue;
      }

      const blocks = segments[i].trim().split(/\n{2,}/);
      for (const block of blocks) {
        const trimmed = block.trim();
        if (!trimmed) continue;
        const lines = trimmed.split("\n");
        const isUnordered = lines.every((l) => /^\s*[-*]\s+/.test(l));
        const isOrdered = lines.every((l) => /^\s*\d+\.\s+/.test(l));

        if (isUnordered) {
          const items = lines
            .map((l) => `<li>${formatInline(l.replace(/^\s*[-*]\s+/, ""))}</li>`)
            .join("");
          htmlParts.push(`<ul>${items}</ul>`);
        } else if (isOrdered) {
          const items = lines
            .map((l) => `<li>${formatInline(l.replace(/^\s*\d+\.\s+/, ""))}</li>`)
            .join("");
          htmlParts.push(`<ol>${items}</ol>`);
        } else if (trimmed === "---") {
          htmlParts.push("<hr />");
        } else {
          const formatted = lines.map((l) => formatInline(l)).join("<br />");
          htmlParts.push(`<p>${formatted}</p>`);
        }
      }
    }

    return htmlParts.join("") || "<p></p>";
  }

  function updateSummaryPills() {
    const topic = subjectInput.value.trim() || "Any Topic";
    const modeMap = {
      socratic: "Socratic",
      explain_quiz: "Explain + Quiz",
      practice: "Practice Coach",
    };
    activeTopicLabel.textContent = `Topic: ${topic}`;
    activeLevelLabel.textContent = levelSelect.value;
    activeModeLabel.textContent = modeMap[modeSelect.value] || "Socratic";
  }

  function updateKeyStatus() {
    const hasUiKey = apiKeyInput.value.trim().length > 0;
    const isDemo = modelSelect.value === "demo-offline";
    if (hasUiKey) {
      keyStatus.textContent = "Using tab key";
      keyStatus.className = "status-pill status-ok";
    } else if (envHasApiKey) {
      keyStatus.textContent = "Loaded from .env";
      keyStatus.className = "status-pill status-ok";
    } else if (isDemo) {
      keyStatus.textContent = "Demo mode (offline)";
      keyStatus.className = "status-pill status-ok";
    } else {
      keyStatus.textContent = "Key required";
      keyStatus.className = "status-pill status-warn";
    }
  }

  function hideWelcome() {
    if (welcomeCard) {
      welcomeCard.style.display = "none";
    }
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function appendMessage(role, initialText) {
    hideWelcome();
    const wrapper = document.createElement("div");
    wrapper.className = `message ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    if (role === "tutor") {
      const avatar = document.createElement("div");
      avatar.className = "avatar";
      avatar.textContent = "AI";
      wrapper.appendChild(avatar);
      bubble.innerHTML = initialText
        ? renderMarkdown(initialText)
        : '<span class="typing">Thinking...</span>';
    } else {
      bubble.innerHTML = renderMarkdown(initialText);
    }

    wrapper.appendChild(bubble);
    messagesEl.appendChild(wrapper);
    scrollToBottom();
    return { wrapper, bubble };
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      envHasApiKey = Boolean(data.has_env_api_key);
      if (data.default_model) {
        defaultLiveModel = data.default_model;
      }
      if (!envHasApiKey && !apiKeyInput.value.trim()) {
        modelSelect.value = "demo-offline";
      } else {
        modelSelect.value = defaultLiveModel;
      }
      updateKeyStatus();
    } catch {
      keyStatus.textContent = "Server offline";
      keyStatus.className = "status-pill status-warn";
    }
  }

  async function sendMessage(text) {
    const prompt = text.trim();
    if (!prompt || isStreaming) return;

    isStreaming = true;
    sendBtn.disabled = true;
    messageInput.value = "";
    sidebar.classList.remove("open");

    appendMessage("user", prompt);
    const { wrapper: tutorRow, bubble: tutorBubble } = appendMessage("tutor", "");

    let accumulated = "";
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          message: prompt,
          subject: subjectInput.value.trim() || "Any Topic",
          level: levelSelect.value,
          mode: modeSelect.value,
          model: modelSelect.value,
          api_key: apiKeyInput.value.trim() || null,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const dataLine = frame
            .split("\n")
            .find((line) => line.startsWith("data: "));
          if (!dataLine) continue;

          const event = JSON.parse(dataLine.slice(6));
          if (event.type === "delta" && event.text) {
            accumulated += event.text;
            tutorBubble.innerHTML = renderMarkdown(accumulated);
            scrollToBottom();
          } else if (event.type === "error") {
            tutorRow.classList.add("error");
            tutorBubble.innerHTML = renderMarkdown(event.message || "An error occurred.");
          } else if (event.type === "done") {
            if (!accumulated) {
              tutorBubble.innerHTML = renderMarkdown("_(No text returned.)_");
            }
            if (event.usage && typeof event.usage.total_tokens === "number") {
              const meta = document.createElement("div");
              meta.className = "msg-meta";
              meta.textContent = `${event.usage.total_tokens} tokens`;
              tutorBubble.appendChild(meta);
            }
          }
        }
      }
    } catch (err) {
      tutorRow.classList.add("error");
      tutorBubble.innerHTML = renderMarkdown(`Connection error: ${err.message}`);
    } finally {
      isStreaming = false;
      sendBtn.disabled = false;
      messageInput.focus();
      scrollToBottom();
    }
  }

  async function resetSession() {
    if (isStreaming) return;
    try {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
    } catch {
      // Clear local transcript even if server reset fails.
    }

    sessionId = `sess-${Date.now()}`;
    sessionStorage.setItem(SESSION_STORAGE_KEY, sessionId);

    for (const node of Array.from(messagesEl.querySelectorAll(".message"))) {
      node.remove();
    }
    if (welcomeCard) {
      welcomeCard.style.display = "";
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(messageInput.value);
  });

  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(messageInput.value);
    }
  });

  apiKeyInput.addEventListener("input", () => {
    const val = apiKeyInput.value.trim();
    if (val) {
      sessionStorage.setItem(API_KEY_STORAGE_KEY, val);
      if (modelSelect.value === "demo-offline") {
        modelSelect.value = defaultLiveModel;
      }
    } else {
      sessionStorage.removeItem(API_KEY_STORAGE_KEY);
    }
    updateKeyStatus();
  });

  modelSelect.addEventListener("change", updateKeyStatus);

  subjectInput.addEventListener("input", updateSummaryPills);
  levelSelect.addEventListener("change", updateSummaryPills);
  modeSelect.addEventListener("change", updateSummaryPills);
  resetBtn.addEventListener("click", resetSession);

  toggleSidebarBtn.addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });

  for (const btn of document.querySelectorAll(".topic-chip")) {
    btn.addEventListener("click", () => {
      subjectInput.value = btn.dataset.topic || "Any Topic";
      updateSummaryPills();
    });
  }

  for (const btn of document.querySelectorAll(".starter-btn, .action-chip")) {
    btn.addEventListener("click", () => {
      const prompt = btn.dataset.prompt || "";
      if (prompt) sendMessage(prompt);
    });
  }

  updateSummaryPills();
  loadHealth();
})();
