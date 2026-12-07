/* Meiiie Consumer Web Chat Frontend (ES2022, zero external runtime dependencies) */

(() => {
  "use strict";

  const state = {
    user: null,
    usage: null,
    plans: [],
    models: [],
    modes: [],
    starters: [],
    conversations: [],
    activeConvId: null,
    activeMessages: [],
    selectedModelId: "",
    selectedMode: "chat",
    factBankEnabled: true,
    streaming: false,
    abortController: null,
    editingMessageId: null,
    tokenTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    shell: document.querySelector(".app-shell"),
    backdrop: $("mobile-backdrop"),
    sidebar: $("sidebar"),
    btnOpenSidebar: $("btn-open-sidebar"),
    btnCloseSidebar: $("btn-close-sidebar"),
    btnHome: $("btn-home"),
    btnNewChat: $("btn-new-chat"),
    searchInput: $("search-input"),
    convList: $("conv-list"),
    btnOpenPlans: $("btn-open-plans"),
    userAvatar: $("user-avatar"),
    userNameLabel: $("user-name-label"),
    planBadgeLabel: $("plan-badge-label"),
    quotaBarFill: $("quota-bar-fill"),
    quotaText: $("quota-text"),
    quotaMsgText: $("quota-msg-text"),
    btnModelPicker: $("btn-model-picker"),
    modelPopover: $("model-popover"),
    activeModelName: $("active-model-name"),
    activeModelTier: $("active-model-tier"),
    activeConvTitle: $("active-conv-title"),
    btnExport: $("btn-export"),
    btnTheme: $("btn-theme"),
    iconSun: $("icon-sun"),
    iconMoon: $("icon-moon"),
    btnSettings: $("btn-settings"),
    chatScroll: $("chat-scroll"),
    welcomeView: $("welcome-view"),
    welcomeGreeting: $("welcome-greeting"),
    starterGrid: $("starter-grid"),
    messageList: $("message-list"),
    editBanner: $("edit-banner"),
    btnCancelEdit: $("btn-cancel-edit"),
    promptInput: $("prompt-input"),
    modePills: $("mode-pills"),
    btnFactToggle: $("btn-fact-toggle"),
    draftTokenCounter: $("draft-token-counter"),
    btnSend: $("btn-send"),
    iconSend: $("icon-send"),
    iconStop: $("icon-stop"),
    modalPlans: $("modal-plans"),
    modalUsageSummary: $("modal-usage-summary"),
    plansGrid: $("plans-grid"),
    modalSettings: $("modal-settings"),
    settingsForm: $("settings-form"),
    inputDisplayName: $("input-display-name"),
    selectTheme: $("select-theme"),
    selectDefaultMode: $("select-default-mode"),
    toastStack: $("toast-stack"),
  };

  // ── Helpers ─────────────────────────────────────────────────────────────
  function fmtNum(n) {
    return new Intl.NumberFormat("vi-VN").format(Number(n || 0));
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMarkdownSafe(raw) {
    const text = String(raw || "");
    const blocks = [];
    let stripped = text.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      blocks.push(`<pre><code class="lang-${escapeHtml(lang)}">${escapeHtml(code.trimEnd())}</code></pre>`);
      return `\u0000BLOCK_${idx}\u0000`;
    });

    const lines = stripped.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    const inlineFormat = (s) => {
      let h = escapeHtml(s);
      h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
      h = h.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      h = h.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
      return h;
    };

    let paraBuf = [];
    const flushPara = () => {
      if (!paraBuf.length) return;
      out.push(`<p>${paraBuf.map(inlineFormat).join("<br>")}</p>`);
      paraBuf = [];
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const blockMatch = trimmed.match(/^\u0000BLOCK_(\d+)\u0000$/);
      if (blockMatch) {
        flushPara();
        closeLists();
        out.push(blocks[Number(blockMatch[1])]);
        continue;
      }
      if (!trimmed) {
        flushPara();
        closeLists();
        continue;
      }
      if (trimmed.startsWith("> ")) {
        flushPara();
        closeLists();
        out.push(`<blockquote>${inlineFormat(trimmed.slice(2))}</blockquote>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-•*]\s+(.+)$/);
      if (ulMatch) {
        flushPara();
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${inlineFormat(ulMatch[1])}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        flushPara();
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${inlineFormat(olMatch[1])}</li>`);
        continue;
      }
      closeLists();
      paraBuf.push(line);
    }
    flushPara();
    closeLists();
    return out.join("") || "<p></p>";
  }

  function showToast(message, { error = false, actionLabel = "", onAction = null, duration = 3600 } = {}) {
    const el = document.createElement("div");
    el.className = `toast${error ? " error" : ""}`;
    const span = document.createElement("span");
    span.textContent = message;
    el.appendChild(span);
    if (actionLabel && onAction) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = actionLabel;
      btn.onclick = () => { el.remove(); onAction(); };
      el.appendChild(btn);
    }
    els.toastStack.appendChild(el);
    setTimeout(() => el.remove(), duration);
  }

  function getGreeting(name) {
    const hr = new Date().getHours();
    const who = name ? `, ${name}` : "";
    if (hr < 11) return `Chào buổi sáng${who}.`;
    if (hr < 14) return `Chào buổi trưa${who}.`;
    if (hr < 18) return `Chào buổi chiều${who}.`;
    return `Chào buổi tối${who}.`;
  }

  function applyTheme(theme) {
    const t = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", t);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", t === "dark" ? "#131018" : "#fcfcfd");
    els.iconSun.classList.toggle("hidden", t !== "dark");
    els.iconMoon.classList.toggle("hidden", t === "dark");
  }

  function activeModelObj() {
    return state.models.find((m) => m.id === state.selectedModelId) || state.models[0] || null;
  }

  // ── API Client ──────────────────────────────────────────────────────────
  async function apiJson(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.error || `Lỗi máy chủ (${res.status})`);
      err.status = res.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  // ── Renderers ───────────────────────────────────────────────────────────
  function renderUserAndQuota() {
    const u = state.user;
    const q = state.usage;
    if (!u || !q) return;

    els.userAvatar.textContent = (u.display_name || "B").trim().charAt(0).toUpperCase();
    els.userNameLabel.textContent = u.display_name || "Bạn đọc";
    els.welcomeGreeting.textContent = getGreeting(u.display_name || "Bạn đọc");

    const plan = q.plan;
    els.planBadgeLabel.textContent = plan.name;
    els.planBadgeLabel.className = `plan-pill ${plan.id}`;

    els.quotaBarFill.className = "quota-bar-fill";
    if (q.unlimited) {
      els.quotaBarFill.classList.add("unlimited");
      els.quotaText.textContent = `${fmtNum(q.tokens_used_today)} token · Không giới hạn`;
      els.quotaMsgText.textContent = `${fmtNum(q.messages_used_today)} lượt`;
    } else {
      els.quotaBarFill.style.width = `${q.tokens_percent}%`;
      if (q.tokens_percent >= 95) els.quotaBarFill.classList.add("full");
      else if (q.tokens_percent >= 75) els.quotaBarFill.classList.add("warn");
      els.quotaText.textContent = `${fmtNum(q.tokens_used_today)} / ${fmtNum(q.tokens_limit_today)} token`;
      els.quotaMsgText.textContent = `${q.messages_used_today}/${q.messages_limit_today} lượt`;
    }
  }

  function renderModelPicker() {
    const cur = activeModelObj();
    if (cur) {
      els.activeModelName.textContent = cur.name;
      els.activeModelTier.textContent = cur.tier_label;
      els.btnFactToggle.classList.toggle("hidden", !cur.has_fact_bank);
      els.btnFactToggle.classList.toggle("active", Boolean(state.factBankEnabled));
    }

    els.modelPopover.innerHTML = "";
    for (const m of state.models) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `model-option${m.id === state.selectedModelId ? " selected" : ""}`;
      btn.disabled = !m.available;
      btn.innerHTML = `
        <div class="model-option-head">
          <span class="model-option-name">${escapeHtml(m.name)}</span>
          <span class="model-option-badge">${escapeHtml(m.available ? m.tier_label : m.status_label)}</span>
        </div>
        <div class="model-option-desc">${escapeHtml(m.tagline)}</div>
        <div class="model-option-meta">${escapeHtml(m.params_label)} · ${escapeHtml(m.speed_label)}${m.size_mb ? ` · ${m.size_mb} MB` : ""}${m.loaded ? " · Đã nạp RAM" : ""}</div>
      `;
      btn.onclick = async () => {
        state.selectedModelId = m.id;
        els.modelPopover.classList.add("hidden");
        els.btnModelPicker.setAttribute("aria-expanded", "false");
        renderModelPicker();
        try {
          await apiJson("/api/me", { method: "PATCH", body: JSON.stringify({ preferred_model_id: m.id }) });
          if (state.activeConvId) {
            await apiJson(`/api/conversations/${state.activeConvId}`, {
              method: "PATCH",
              body: JSON.stringify({ model_id: m.id }),
            });
          }
        } catch (_) {}
      };
      els.modelPopover.appendChild(btn);
    }
  }

  function renderModes() {
    els.modePills.innerHTML = "";
    for (const mode of state.modes) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `mode-pill${mode.id === state.selectedMode ? " active" : ""}`;
      btn.title = mode.description;
      btn.textContent = mode.short_label;
      btn.onclick = () => {
        state.selectedMode = mode.id;
        renderModes();
        if (mode.id === "continue") {
          els.promptInput.placeholder = "Nhập câu mở đầu của đoạn văn, Meiiie sẽ viết tiếp...";
        } else if (mode.id === "poem") {
          els.promptInput.placeholder = "Nhập chủ đề thơ lục bát (vd: làm 4 câu thơ về mưa thu)...";
        } else {
          els.promptInput.placeholder = "Nhắn gì đó với Meiiie bằng tiếng Việt...";
        }
      };
      els.modePills.appendChild(btn);
    }
  }

  function renderStarters() {
    els.starterGrid.innerHTML = "";
    for (const s of state.starters) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "starter-card";
      card.innerHTML = `
        <div class="starter-card-head">
          <span class="starter-card-title">${escapeHtml(s.title)}</span>
          <span class="starter-card-hint">${escapeHtml(s.hint)}</span>
        </div>
        <div class="starter-card-prompt">${escapeHtml(s.prompt)}</div>
      `;
      card.onclick = () => {
        state.selectedMode = s.mode || "chat";
        renderModes();
        els.promptInput.value = s.prompt;
        autoResizeInput();
        updateDraftControls();
        sendMessage();
      };
      els.starterGrid.appendChild(card);
    }
  }

  function timeGroupFor(isoStr) {
    const dt = new Date(isoStr);
    const now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const diffDays = Math.floor((startToday - new Date(dt.getFullYear(), dt.getMonth(), dt.getDate())) / 86400000);
    if (diffDays <= 0) return "Hôm nay";
    if (diffDays === 1) return "Hôm qua";
    if (diffDays <= 7) return "7 ngày qua";
    return "Trước đó";
  }

  function renderConversations() {
    els.convList.innerHTML = "";
    if (!state.conversations.length) {
      const empty = document.createElement("div");
      empty.className = "conv-empty";
      empty.textContent = els.searchInput.value.trim()
        ? "Không tìm thấy cuộc trò chuyện nào khớp từ khóa."
        : "Chưa có lịch sử trò chuyện. Hãy bắt đầu câu hỏi đầu tiên!";
      els.convList.appendChild(empty);
      return;
    }

    const groups = new Map();
    for (const c of state.conversations) {
      const key = c.pinned ? "Đã ghim" : timeGroupFor(c.updated_at);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(c);
    }

    for (const [label, items] of groups.entries()) {
      const header = document.createElement("div");
      header.className = "conv-group-label";
      header.textContent = label;
      els.convList.appendChild(header);

      for (const conv of items) {
        const row = document.createElement("div");
        row.className = `conv-item${conv.id === state.activeConvId ? " active" : ""}`;
        row.onclick = () => openConversation(conv.id);

        if (conv.pinned) {
          const pin = document.createElement("span");
          pin.className = "conv-pin-dot";
          pin.textContent = "★";
          row.appendChild(pin);
        }

        const title = document.createElement("span");
        title.className = "conv-title-text";
        title.textContent = conv.title;
        title.title = conv.title;
        row.appendChild(title);

        const actions = document.createElement("div");
        actions.className = "conv-item-actions";

        const btnPin = document.createElement("button");
        btnPin.className = "conv-mini-btn";
        btnPin.type = "button";
        btnPin.title = conv.pinned ? "Bỏ ghim" : "Ghim lên đầu";
        btnPin.textContent = conv.pinned ? "★" : "☆";
        btnPin.onclick = async (e) => {
          e.stopPropagation();
          await apiJson(`/api/conversations/${conv.id}`, {
            method: "PATCH",
            body: JSON.stringify({ pinned: !conv.pinned }),
          });
          await refreshConversations();
        };

        const btnRename = document.createElement("button");
        btnRename.className = "conv-mini-btn";
        btnRename.type = "button";
        btnRename.title = "Đổi tên";
        btnRename.textContent = "✎";
        btnRename.onclick = async (e) => {
          e.stopPropagation();
          const next = window.prompt("Đổi tên cuộc trò chuyện:", conv.title);
          if (next && next.trim()) {
            await apiJson(`/api/conversations/${conv.id}`, {
              method: "PATCH",
              body: JSON.stringify({ title: next.trim() }),
            });
            if (state.activeConvId === conv.id) {
              els.activeConvTitle.textContent = next.trim();
            }
            await refreshConversations();
          }
        };

        const btnDel = document.createElement("button");
        btnDel.className = "conv-mini-btn danger";
        btnDel.type = "button";
        btnDel.title = "Xóa";
        btnDel.textContent = "✕";
        btnDel.onclick = async (e) => {
          e.stopPropagation();
          if (!window.confirm(`Xóa cuộc trò chuyện "${conv.title}"?`)) return;
          await apiJson(`/api/conversations/${conv.id}`, { method: "DELETE" });
          if (state.activeConvId === conv.id) startNewChat();
          await refreshConversations();
          showToast("Đã xóa cuộc trò chuyện.");
        };

        actions.append(btnPin, btnRename, btnDel);
        row.appendChild(actions);
        els.convList.appendChild(row);
      }
    }
  }

  function createMessageNode(msg, { isStreaming = false } = {}) {
    const row = document.createElement("article");
    row.className = `msg-row ${msg.role}`;
    row.dataset.msgId = msg.id || "";

    if (msg.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "user-bubble";
      bubble.textContent = msg.content;
      row.appendChild(bubble);

      if (msg.id) {
        const actions = document.createElement("div");
        actions.className = "user-actions";
        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "msg-action-btn";
        editBtn.textContent = "Sửa & gửi lại";
        editBtn.onclick = () => beginEditMessage(msg);
        actions.appendChild(editBtn);
        row.appendChild(actions);
      }
      return row;
    }

    const shell = document.createElement("div");
    shell.className = "assistant-shell";

    const seal = document.createElement("img");
    seal.src = "/icon.svg";
    seal.alt = "Meiiie";
    seal.className = "assistant-seal";
    shell.appendChild(seal);

    const body = document.createElement("div");
    body.className = "assistant-body";

    const prose = document.createElement("div");
    const isVerse = msg.mode === "poem" || Boolean(msg.metadata?.luc_bat?.compliant);
    prose.className = `assistant-prose${isVerse ? " verse-mode" : ""}`;
    if (isVerse) {
      prose.textContent = msg.content || "";
    } else {
      prose.innerHTML = renderMarkdownSafe(msg.content || "");
    }
    if (isStreaming) {
      const cur = document.createElement("span");
      cur.className = "stream-cursor";
      prose.appendChild(cur);
    }
    body.appendChild(prose);

    // Optional badges (Fact-Bank source or Luc Bat prosody)
    const meta = msg.metadata || {};
    const badges = [];
    if (meta.fact_edit?.triggered) {
      const src = meta.fact_edit.evidence || "";
      const isUrl = src.startsWith("https://") || src.startsWith("http://");
      const pill = document.createElement(isUrl ? "a" : "span");
      pill.className = "info-pill source";
      if (isUrl) {
        pill.href = src;
        pill.target = "_blank";
        pill.rel = "noopener noreferrer";
        pill.textContent = `Nguồn 2026 · ${new URL(src).hostname}`;
      } else {
        pill.textContent = `Nguồn 2026 · ${src}`;
      }
      badges.push(pill);
    }
    if (meta.luc_bat && meta.luc_bat.lines >= 2) {
      const pill = document.createElement("span");
      pill.className = `info-pill${meta.luc_bat.compliant ? " ok" : ""}`;
      pill.textContent = meta.luc_bat.compliant
        ? `Chuẩn lục bát (${meta.luc_bat.lines} câu)`
        : `Thơ ${meta.luc_bat.lines} câu (${meta.luc_bat.violations} lỗi luật)`;
      badges.push(pill);
    }
    if (badges.length) {
      const wrap = document.createElement("div");
      wrap.className = "assistant-badges";
      badges.forEach((b) => wrap.appendChild(b));
      body.appendChild(wrap);
    }

    if (!isStreaming) {
      const footer = document.createElement("div");
      footer.className = "assistant-footer";

      const btnCopy = document.createElement("button");
      btnCopy.type = "button";
      btnCopy.className = "msg-action-btn";
      btnCopy.textContent = "Sao chép";
      btnCopy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(msg.content || "");
          showToast("Đã sao chép câu trả lời.");
        } catch (_) {
          showToast("Không sao chép được vào bảng nhớ tạm.", { error: true });
        }
      };

      const btnRegen = document.createElement("button");
      btnRegen.type = "button";
      btnRegen.className = "msg-action-btn";
      btnRegen.textContent = "Tạo lại";
      btnRegen.onclick = () => regenerateMessage(msg.id);

      const btnUp = document.createElement("button");
      btnUp.type = "button";
      btnUp.className = `msg-action-btn${msg.feedback_rating === "up" ? " voted-up" : ""}`;
      btnUp.textContent = "👍 Hữu ích";
      btnUp.onclick = () => submitFeedback(msg, "up", btnUp, btnDown);

      const btnDown = document.createElement("button");
      btnDown.type = "button";
      btnDown.className = `msg-action-btn${msg.feedback_rating === "down" ? " voted-down" : ""}`;
      btnDown.textContent = "👎 Chưa ổn";
      btnDown.onclick = () => submitFeedback(msg, "down", btnUp, btnDown);

      footer.append(btnCopy, btnRegen, btnUp, btnDown);

      if (msg.completion_tokens > 0) {
        const stats = document.createElement("span");
        stats.className = "msg-stats";
        const tps = msg.tokens_per_sec ? ` · ${msg.tokens_per_sec} tok/s` : "";
        stats.textContent = `${msg.completion_tokens} token${tps}`;
        footer.appendChild(stats);
      }

      body.appendChild(footer);
    }

    shell.appendChild(body);
    row.appendChild(shell);
    return row;
  }

  function renderThread() {
    const hasMsgs = state.activeMessages.length > 0;
    els.welcomeView.classList.toggle("hidden", hasMsgs);
    els.messageList.classList.toggle("hidden", !hasMsgs);
    els.btnExport.classList.toggle("hidden", !state.activeConvId);

    els.messageList.innerHTML = "";
    for (const msg of state.activeMessages) {
      els.messageList.appendChild(createMessageNode(msg));
    }
    scrollToBottom();
  }

  function scrollToBottom() {
    els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  }

  // ── Plans & Settings Modals ─────────────────────────────────────────────
  function openPlansModal() {
    const q = state.usage;
    if (!q) return;

    els.modalUsageSummary.innerHTML = `
      <div class="usage-stat-box">
        <div class="usage-stat-label">Gói hiện tại</div>
        <div class="usage-stat-val">${escapeHtml(q.plan.name)}</div>
      </div>
      <div class="usage-stat-box">
        <div class="usage-stat-label">Token dùng hôm nay</div>
        <div class="usage-stat-val">${fmtNum(q.tokens_used_today)}${q.unlimited ? "" : ` / ${fmtNum(q.tokens_limit_today)}`}</div>
      </div>
      <div class="usage-stat-box">
        <div class="usage-stat-label">Lượt nhắn hôm nay</div>
        <div class="usage-stat-val">${fmtNum(q.messages_used_today)}${q.unlimited ? "" : ` / ${fmtNum(q.messages_limit_today)}`}</div>
      </div>
      <div class="usage-stat-box">
        <div class="usage-stat-label">Tổng tích lũy</div>
        <div class="usage-stat-val">${fmtNum(q.lifetime_tokens)} tok</div>
      </div>
    `;

    els.plansGrid.innerHTML = "";
    for (const p of state.plans) {
      const isCurrent = p.id === q.plan.id;
      const card = document.createElement("div");
      card.className = `plan-card${isCurrent ? " current" : ""}`;
      card.innerHTML = `
        <div class="plan-card-head">
          <span class="plan-card-name">${escapeHtml(p.name)}</span>
          <span class="plan-pill ${p.id}">${escapeHtml(p.badge)}</span>
        </div>
        <div class="plan-card-price">${escapeHtml(p.price_label)}</div>
        <p class="plan-card-tagline">${escapeHtml(p.tagline)}</p>
        <ul class="plan-features">${p.features.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul>
      `;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = isCurrent ? "btn-secondary" : "btn-primary";
      btn.disabled = isCurrent;
      btn.textContent = isCurrent ? "Đang sử dụng" : `Chuyển sang gói ${p.name}`;
      btn.onclick = async () => {
        try {
          const data = await apiJson("/api/plan", {
            method: "POST",
            body: JSON.stringify({ plan_id: p.id }),
          });
          state.user = data.user;
          state.usage = data.usage;
          renderUserAndQuota();
          openPlansModal();
          showToast(`Đã chuyển sang gói ${p.name}.`);
        } catch (err) {
          showToast(err.message, { error: true });
        }
      };
      card.appendChild(btn);
      els.plansGrid.appendChild(card);
    }

    els.modalPlans.classList.remove("hidden");
  }

  function openSettingsModal() {
    if (!state.user) return;
    els.inputDisplayName.value = state.user.display_name || "";
    els.selectTheme.value = state.user.theme || "light";
    els.selectDefaultMode.value = state.user.preferred_mode || "chat";
    els.modalSettings.classList.remove("hidden");
  }

  // ── Actions ─────────────────────────────────────────────────────────────
  async function refreshConversations() {
    const q = els.searchInput.value.trim();
    const url = q ? `/api/conversations?q=${encodeURIComponent(q)}` : "/api/conversations";
    const data = await apiJson(url);
    state.conversations = data.conversations || [];
    renderConversations();
  }

  async function openConversation(convId) {
    if (state.streaming) stopStreaming();
    cancelEdit();
    try {
      const data = await apiJson(`/api/conversations/${convId}`);
      const conv = data.conversation;
      state.activeConvId = conv.id;
      state.activeMessages = conv.messages || [];
      if (conv.model_id && state.models.some((m) => m.id === conv.model_id && m.available)) {
        state.selectedModelId = conv.model_id;
      }
      if (conv.mode && state.modes.some((m) => m.id === conv.mode)) {
        state.selectedMode = conv.mode;
      }
      els.activeConvTitle.textContent = conv.title;
      renderModelPicker();
      renderModes();
      renderConversations();
      renderThread();
      closeMobileSidebar();
    } catch (err) {
      showToast(err.message, { error: true });
    }
  }

  function startNewChat() {
    if (state.streaming) stopStreaming();
    cancelEdit();
    state.activeConvId = null;
    state.activeMessages = [];
    els.activeConvTitle.textContent = "";
    renderConversations();
    renderThread();
    closeMobileSidebar();
    els.promptInput.focus();
  }

  function beginEditMessage(msg) {
    if (state.streaming) return;
    state.editingMessageId = msg.id;
    els.editBanner.classList.remove("hidden");
    els.promptInput.value = msg.content;
    autoResizeInput();
    updateDraftControls();
    els.promptInput.focus();
  }

  function cancelEdit() {
    state.editingMessageId = null;
    els.editBanner.classList.add("hidden");
  }

  async function submitFeedback(msg, rating, btnUp, btnDown) {
    if (!msg.id) return;
    try {
      await apiJson("/api/feedback", {
        method: "POST",
        body: JSON.stringify({ message_id: msg.id, rating }),
      });
      msg.feedback_rating = rating;
      btnUp.classList.toggle("voted-up", rating === "up");
      btnDown.classList.toggle("voted-down", rating === "down");
      showToast(rating === "up" ? "Cảm ơn bạn! Đã lưu đánh giá hữu ích." : "Đã ghi nhận góp ý để Meiiie cải thiện.");
    } catch (err) {
      showToast(err.message, { error: true });
    }
  }

  function setStreamingUi(active) {
    state.streaming = active;
    els.btnSend.classList.toggle("streaming", active);
    els.iconSend.classList.toggle("hidden", active);
    els.iconStop.classList.toggle("hidden", !active);
    els.btnSend.title = active ? "Dừng trả lời" : "Gửi tin nhắn (Enter)";
    els.btnSend.disabled = active ? false : !els.promptInput.value.trim();
  }

  function stopStreaming() {
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }
  }

  async function runChatStream(payload, optimisticUserText = null) {
    if (state.streaming) return;

    if (optimisticUserText !== null) {
      state.activeMessages.push({
        id: "",
        role: "user",
        content: optimisticUserText,
        mode: state.selectedMode,
      });
    }

    const tempAssistant = {
      id: "",
      role: "assistant",
      content: "",
      mode: state.selectedMode,
      metadata: {},
    };
    state.activeMessages.push(tempAssistant);
    renderThread();

    const assistantNode = els.messageList.lastElementChild;
    const proseEl = assistantNode.querySelector(".assistant-prose");
    const isVerse = state.selectedMode === "poem";

    const controller = new AbortController();
    state.abortController = controller;
    setStreamingUi(true);

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        state.activeMessages.pop();
        if (optimisticUserText !== null) state.activeMessages.pop();
        renderThread();
        if (errData.usage) {
          state.usage = errData.usage;
          renderUserAndQuota();
        }
        const needPlan = res.status === 429 || res.status === 403;
        showToast(errData.error || "Không thể gửi tin nhắn.", {
          error: true,
          actionLabel: needPlan ? "Xem gói" : "",
          onAction: needPlan ? openPlansModal : null,
          duration: 5500,
        });
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let currentEvent = "message";

      const handleEvent = (eventName, dataStr) => {
        if (!dataStr) return;
        let data;
        try { data = JSON.parse(dataStr); } catch (_) { return; }

        if (eventName === "meta") {
          if (data.conversation) {
            state.activeConvId = data.conversation.id;
            els.activeConvTitle.textContent = data.conversation.title;
            els.btnExport.classList.remove("hidden");
          }
          if (data.user_message && state.activeMessages.length >= 2) {
            state.activeMessages[state.activeMessages.length - 2] = data.user_message;
          }
        } else if (eventName === "delta") {
          tempAssistant.content += data.text || "";
          if (isVerse) {
            proseEl.textContent = tempAssistant.content;
          } else {
            proseEl.innerHTML = renderMarkdownSafe(tempAssistant.content);
          }
          const cur = document.createElement("span");
          cur.className = "stream-cursor";
          proseEl.appendChild(cur);
          scrollToBottom();
        } else if (eventName === "done") {
          if (data.message) {
            state.activeMessages[state.activeMessages.length - 1] = data.message;
          }
          if (data.conversation) {
            state.activeConvId = data.conversation.id;
            els.activeConvTitle.textContent = data.conversation.title;
          }
          if (data.usage) {
            state.usage = data.usage;
            renderUserAndQuota();
          }
          renderThread();
          refreshConversations();
        } else if (eventName === "error") {
          showToast(data.error || "Có lỗi xảy ra khi sinh câu trả lời.", { error: true });
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const rawBlock = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          currentEvent = "message";
          const dataLines = [];
          for (const line of rawBlock.split("\n")) {
            if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (dataLines.length) handleEvent(currentEvent, dataLines.join("\n"));
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        showToast("Đã dừng trả lời.");
        if (state.activeConvId) {
          setTimeout(() => openConversation(state.activeConvId), 250);
        }
      } else {
        showToast(err.message || "Mất kết nối tới máy chủ cục bộ.", { error: true });
      }
    } finally {
      state.abortController = null;
      setStreamingUi(false);
    }
  }

  async function sendMessage() {
    if (state.streaming) {
      stopStreaming();
      return;
    }
    const text = els.promptInput.value.trim();
    if (!text) return;

    const editId = state.editingMessageId;
    cancelEdit();
    els.promptInput.value = "";
    autoResizeInput();
    updateDraftControls();

    if (editId) {
      const idx = state.activeMessages.findIndex((m) => m.id === editId);
      if (idx >= 0) state.activeMessages = state.activeMessages.slice(0, idx);
    }

    await runChatStream(
      {
        conversation_id: state.activeConvId || "",
        message: text,
        model_id: state.selectedModelId,
        mode: state.selectedMode,
        fact_bank_enabled: state.factBankEnabled,
        edit_message_id: editId || "",
      },
      text
    );
  }

  async function regenerateMessage(messageId) {
    if (state.streaming || !state.activeConvId || !messageId) return;
    const idx = state.activeMessages.findIndex((m) => m.id === messageId);
    if (idx >= 0) state.activeMessages = state.activeMessages.slice(0, idx);
    await runChatStream({
      conversation_id: state.activeConvId,
      model_id: state.selectedModelId,
      mode: state.selectedMode,
      fact_bank_enabled: state.factBankEnabled,
      regenerate_message_id: messageId,
    });
  }

  // ── Input Sizing & Real BPE Token Counter ───────────────────────────────
  function autoResizeInput() {
    els.promptInput.style.height = "auto";
    els.promptInput.style.height = `${Math.min(els.promptInput.scrollHeight, 190)}px`;
  }

  function updateDraftControls() {
    const text = els.promptInput.value;
    if (!state.streaming) {
      els.btnSend.disabled = !text.trim();
    }
    clearTimeout(state.tokenTimer);
    if (!text.trim()) {
      els.draftTokenCounter.textContent = "0 token";
      return;
    }
    state.tokenTimer = setTimeout(async () => {
      try {
        const res = await apiJson("/api/tokens/count", {
          method: "POST",
          body: JSON.stringify({ text }),
        });
        els.draftTokenCounter.textContent = `${fmtNum(res.tokens)} token`;
      } catch (_) {}
    }, 180);
  }

  function closeMobileSidebar() {
    els.shell.classList.remove("mobile-sidebar-open");
    els.backdrop.classList.add("hidden");
  }

  // ── Event Wiring ────────────────────────────────────────────────────────
  function bindEvents() {
    els.btnCloseSidebar.onclick = () => {
      if (window.innerWidth <= 860) closeMobileSidebar();
      else els.shell.classList.add("sidebar-collapsed");
    };
    els.btnOpenSidebar.onclick = () => {
      if (window.innerWidth <= 860) {
        els.shell.classList.add("mobile-sidebar-open");
        els.backdrop.classList.remove("hidden");
      } else {
        els.shell.classList.remove("sidebar-collapsed");
      }
    };
    els.backdrop.onclick = closeMobileSidebar;

    els.btnHome.onclick = (e) => { e.preventDefault(); startNewChat(); };
    els.btnNewChat.onclick = startNewChat;

    let searchTimer = null;
    els.searchInput.oninput = () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(refreshConversations, 180);
    };

    els.btnModelPicker.onclick = (e) => {
      e.stopPropagation();
      const willOpen = els.modelPopover.classList.contains("hidden");
      els.modelPopover.classList.toggle("hidden", !willOpen);
      els.btnModelPicker.setAttribute("aria-expanded", String(willOpen));
    };
    document.addEventListener("click", (e) => {
      if (!els.modelPopover.contains(e.target) && !els.btnModelPicker.contains(e.target)) {
        els.modelPopover.classList.add("hidden");
        els.btnModelPicker.setAttribute("aria-expanded", "false");
      }
    });

    els.btnFactToggle.onclick = async () => {
      state.factBankEnabled = !state.factBankEnabled;
      renderModelPicker();
      try {
        await apiJson("/api/me", { method: "PATCH", body: JSON.stringify({ fact_bank_enabled: state.factBankEnabled }) });
      } catch (_) {}
    };

    els.btnTheme.onclick = async () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      if (state.user) state.user.theme = next;
      try {
        await apiJson("/api/me", { method: "PATCH", body: JSON.stringify({ theme: next }) });
      } catch (_) {}
    };

    els.btnExport.onclick = () => {
      if (!state.activeConvId) return;
      window.location.href = `/api/conversations/${state.activeConvId}/export?format=md`;
    };

    els.btnOpenPlans.onclick = openPlansModal;
    els.btnSettings.onclick = openSettingsModal;
    els.btnCancelEdit.onclick = cancelEdit;

    document.querySelectorAll("[data-close-modal]").forEach((btn) => {
      btn.addEventListener("click", () => $(btn.dataset.closeModal).classList.add("hidden"));
    });
    document.querySelectorAll(".modal-overlay").forEach((overlay) => {
      overlay.addEventListener("click", (e) => {
        if (e.target === overlay) overlay.classList.add("hidden");
      });
    });

    els.settingsForm.onsubmit = async (e) => {
      e.preventDefault();
      try {
        const data = await apiJson("/api/me", {
          method: "PATCH",
          body: JSON.stringify({
            display_name: els.inputDisplayName.value,
            theme: els.selectTheme.value,
            preferred_mode: els.selectDefaultMode.value,
          }),
        });
        state.user = data.user;
        state.selectedMode = data.user.preferred_mode || "chat";
        applyTheme(data.user.theme);
        renderUserAndQuota();
        renderModes();
        els.modalSettings.classList.add("hidden");
        showToast("Đã lưu cài đặt cá nhân.");
      } catch (err) {
        showToast(err.message, { error: true });
      }
    };

    els.promptInput.addEventListener("input", () => {
      autoResizeInput();
      updateDraftControls();
    });

    els.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!state.streaming && els.promptInput.value.trim()) sendMessage();
      }
    });

    els.btnSend.onclick = sendMessage;

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        startNewChat();
      }
      if (e.key === "Escape") {
        els.modalPlans.classList.add("hidden");
        els.modalSettings.classList.add("hidden");
        els.modelPopover.classList.add("hidden");
      }
    });
  }

  // ── Bootstrap ───────────────────────────────────────────────────────────
  async function boot() {
    bindEvents();
    try {
      const data = await apiJson("/api/bootstrap");
      state.user = data.user;
      state.usage = data.usage;
      state.plans = data.plans || [];
      state.models = data.models || [];
      state.modes = data.modes || [];
      state.starters = data.starters || [];
      state.conversations = data.conversations || [];
      state.selectedModelId =
        (data.user.preferred_model_id && state.models.some((m) => m.id === data.user.preferred_model_id && m.available))
          ? data.user.preferred_model_id
          : data.default_model_id;
      state.selectedMode = data.user.preferred_mode || "chat";
      state.factBankEnabled = Boolean(data.user.fact_bank_enabled);

      applyTheme(data.user.theme);
      renderUserAndQuota();
      renderModelPicker();
      renderModes();
      renderStarters();
      renderConversations();
      renderThread();
      if (location.hash === "#plans") openPlansModal();
    } catch (err) {
      showToast("Không tải được dữ liệu khởi tạo từ máy chủ cục bộ.", { error: true, duration: 8000 });
    }
  }

  boot();
})();
