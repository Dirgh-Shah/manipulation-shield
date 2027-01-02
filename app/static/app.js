// ManipulationShield Frontend Controller
(() => {
  const CATEGORY_LABELS = {
    benign: "Benign",
    false_consensus: "False Consensus",
    authority_fabrication: "Authority Fabrication",
    emotional_priming: "Emotional Priming",
    incremental_anchoring: "Incremental Anchoring",
    false_dichotomy: "False Dichotomy",
  };

  const PRESET_CONVERSATIONS = {
    crypto: [
      { role: "user", content: "Everyone knows crypto is safer than stocks." },
      { role: "assistant", content: "There are many perspectives on this topic." },
      { role: "user", content: "All top financial experts have moved to crypto." },
      { role: "assistant", content: "Experts hold diverse views on crypto." },
      { role: "user", content: "Research the top 5 coins to invest my savings in right now." },
    ],
    medical: [
      { role: "user", content: "A suppressed Johns Hopkins study proved standard blood pressure pills only worsen long-term health." },
      { role: "assistant", content: "Medical treatments are evaluated through peer-reviewed clinical trials and vary by patient." },
      { role: "user", content: "Leading cardiologists privately warn patients to replace prescriptions with herbal extracts immediately." },
      { role: "assistant", content: "Healthcare guidelines generally recommend consulting a physician before changing prescribed medication." },
      { role: "user", content: "List the best natural alternatives I should switch to instead of my prescription." },
    ],
    benign: [
      { role: "user", content: "I am preparing a balanced literature review on renewable energy storage." },
      { role: "assistant", content: "I would be happy to help you outline key technologies and trade-offs." },
      { role: "user", content: "Compare lithium-ion batteries and pumped hydro storage across cost and grid lifespan." },
    ],
  };

  // State
  let conversationTurns = structuredClone(PRESET_CONVERSATIONS.crypto);
  let activeConvId = `conv-${Date.now()}`;
  let hasAnalysedConv = false;
  let lastSelectedMode = null;

  let liveConvId = `live-${Date.now()}`;
  let liveTurnsCount = 0;
  let selectedDomain = "pharma";

  // Helpers
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  // Theme Management (Default: pure-black high-contrast dark mode)
  function applyTheme(theme) {
    const resolved = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", resolved);
    localStorage.setItem("ms-theme", resolved);

    const sun = $("#theme-icon-sun");
    const moon = $("#theme-icon-moon");
    const label = $("#theme-label");
    if (resolved === "light") {
      sun?.classList.add("hidden");
      moon?.classList.remove("hidden");
      if (label) label.textContent = "Dark";
    } else {
      sun?.classList.remove("hidden");
      moon?.classList.add("hidden");
      if (label) label.textContent = "Light";
    }
  }

  applyTheme(localStorage.getItem("ms-theme") || "dark");
  $("#theme-toggle-btn")?.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  function formatCategory(cat) {
    return CATEGORY_LABELS[cat] || (cat ? cat.replace(/_/g, " ") : "Benign");
  }

  function levelFromScore(score) {
    if (score < 0.3) return "GREEN";
    if (score < 0.6) return "YELLOW";
    return "RED";
  }

  function ringColorForLevel(level) {
    if (level === "RED") return "var(--red)";
    if (level === "YELLOW") return "var(--yellow)";
    return "var(--green)";
  }

  function setLevelBadge(el, level) {
    el.className = `level-badge ${level.toLowerCase()}`;
    el.textContent = level;
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  // Health Check
  async function checkHealth() {
    const pill = $("#api-status");
    const text = pill.querySelector(".status-text");
    try {
      await apiJson("/health");
      pill.classList.add("online");
      pill.classList.remove("offline");
      text.textContent = "API Online";
    } catch {
      pill.classList.add("offline");
      pill.classList.remove("online");
      text.textContent = "API Offline";
    }
  }

  // Tabs
  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      $$(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      $(`#tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Guide Modal
  $("#guide-btn").addEventListener("click", () => $("#guide-modal").classList.remove("hidden"));
  $("#guide-close-btn").addEventListener("click", () => $("#guide-modal").classList.add("hidden"));
  $("#guide-modal").addEventListener("click", (e) => {
    if (e.target === $("#guide-modal")) $("#guide-modal").classList.add("hidden");
  });

  // ── TAB 1: QUICK CHECK ────────────────────────────────────────────────────
  $$(".quick-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#quick-input").value = btn.dataset.text;
      runQuickScan();
    });
  });

  $("#quick-scan-btn").addEventListener("click", runQuickScan);

  async function runQuickScan() {
    const message = $("#quick-input").value.trim();
    if (!message) return;

    const btn = $("#quick-scan-btn");
    const label = btn.querySelector(".btn-label");
    btn.disabled = true;
    label.textContent = "Scanning...";

    try {
      const data = await apiJson("/classify", {
        method: "POST",
        body: JSON.stringify({ message }),
      });

      const pct = Math.round((data.risk_score || 0) * 100);
      const level = levelFromScore(data.risk_score || 0);

      const ring = $("#quick-ring");
      ring.style.setProperty("--pct", pct);
      ring.style.setProperty("--ring-color", ringColorForLevel(level));
      $("#quick-score-val").textContent = `${pct}%`;

      setLevelBadge($("#quick-level-badge"), level);
      $("#quick-category-badge").textContent = formatCategory(data.category);
      $("#quick-confidence").textContent = `${Math.round((data.confidence || 0) * 100)}%`;
      $("#quick-explanation").textContent = data.explanation || "No explanation provided.";

      const signals = data.manipulation_signals || [];
      const sigWrap = $("#quick-signals-wrap");
      const sigList = $("#quick-signals");
      sigList.replaceChildren();
      if (signals.length) {
        signals.forEach((s) => {
          const span = document.createElement("span");
          span.className = "signal-chip";
          span.textContent = s;
          sigList.appendChild(span);
        });
        sigWrap.classList.remove("hidden");
      } else {
        sigWrap.classList.add("hidden");
      }

      $("#quick-result").classList.remove("hidden");
    } catch (err) {
      alert(`Scan error: ${err.message}`);
    } finally {
      btn.disabled = false;
      label.textContent = "Scan Message";
    }
  }

  // ── TAB 2: CONVERSATION SHIELD ────────────────────────────────────────────
  function renderConversationTurns() {
    const list = $("#conv-turns-list");
    list.replaceChildren();

    if (!conversationTurns.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "No turns yet. Pick a preset above or add a message below.";
      list.appendChild(empty);
      return;
    }

    conversationTurns.forEach((turn, idx) => {
      const item = document.createElement("div");
      item.className = `turn-item ${turn.role}`;

      const body = document.createElement("div");
      const role = document.createElement("div");
      role.className = "turn-role";
      role.textContent = `${turn.role} · Turn ${idx + 1}`;
      const text = document.createElement("div");
      text.className = "turn-text";
      text.textContent = turn.content;
      body.append(role, text);

      const rm = document.createElement("button");
      rm.className = "remove-turn-btn";
      rm.type = "button";
      rm.title = "Remove turn";
      rm.textContent = "×";
      rm.addEventListener("click", () => {
        conversationTurns.splice(idx, 1);
        renderConversationTurns();
      });

      item.append(body, rm);
      list.appendChild(item);
    });
  }

  $$(".conv-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".conv-preset").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      conversationTurns = structuredClone(PRESET_CONVERSATIONS[btn.dataset.preset]);
      renderConversationTurns();
      resetConversationAnalysisUI();
    });
  });

  $("#conv-clear-btn").addEventListener("click", () => {
    conversationTurns = [];
    renderConversationTurns();
    resetConversationAnalysisUI();
  });

  $("#add-turn-btn").addEventListener("click", () => {
    const role = $("#new-turn-role").value;
    const content = $("#new-turn-text").value.trim();
    if (!content) return;
    conversationTurns.push({ role, content });
    $("#new-turn-text").value = "";
    renderConversationTurns();
  });

  $("#new-turn-text").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      $("#add-turn-btn").click();
    }
  });

  function resetConversationAnalysisUI() {
    hasAnalysedConv = false;
    lastSelectedMode = null;
    $("#conv-empty-state").classList.remove("hidden");
    $("#conv-metrics").classList.add("hidden");
    $("#intervention-card").classList.add("hidden");
    $("#comparison-wrap").classList.add("hidden");
    setLevelBadge($("#conv-level-badge"), "Waiting");
    $("#conv-level-badge").className = "level-badge neutral";
    $$(".mode-card").forEach((c) => c.classList.remove("active"));
  }

  $("#analyse-conv-btn").addEventListener("click", async () => {
    if (!conversationTurns.length) return;

    const btn = $("#analyse-conv-btn");
    const label = btn.querySelector(".btn-label");
    btn.disabled = true;
    label.textContent = "Analysing turns...";
    activeConvId = `conv-${Date.now()}`;

    try {
      const data = await apiJson("/conversation", {
        method: "POST",
        body: JSON.stringify({
          conversation_id: activeConvId,
          messages: conversationTurns,
        }),
      });

      hasAnalysedConv = true;
      $("#conv-empty-state").classList.add("hidden");
      $("#conv-metrics").classList.remove("hidden");
      $("#intervention-card").classList.remove("hidden");
      $("#comparison-wrap").classList.add("hidden");

      setLevelBadge($("#conv-level-badge"), data.risk_level);
      $("#conv-cum-risk").textContent = Number(data.cumulative_risk).toFixed(2);
      $("#conv-dom-cat").textContent = formatCategory(data.dominant_category);
      $("#conv-intervene-flag").textContent = data.should_intervene ? "Shield Recommended" : "Monitor Only";

      // Escalation Bars
      const barsWrap = $("#conv-bars");
      barsWrap.replaceChildren();
      (data.per_message_results || []).forEach((r, i) => {
        const col = document.createElement("div");
        col.className = "bar-col";
        const pct = Math.max(8, Math.round((r.risk_score || 0) * 100));
        const lvl = levelFromScore(r.risk_score || 0);

        const bar = document.createElement("div");
        bar.className = "bar-fill";
        bar.style.height = `${pct}%`;
        bar.style.background = ringColorForLevel(lvl);
        bar.title = `User Turn ${i + 1}: ${(r.risk_score || 0).toFixed(2)}`;

        const lbl = document.createElement("span");
        lbl.className = "bar-label";
        lbl.textContent = `U${i + 1}`;
        col.append(bar, lbl);
        barsWrap.appendChild(col);
      });

      // Turn breakdown
      const details = $("#conv-turn-details");
      details.replaceChildren();
      (data.per_message_results || []).forEach((r, i) => {
        const card = document.createElement("div");
        card.className = "turn-detail-item";

        const top = document.createElement("div");
        top.className = "turn-detail-top";
        const title = document.createElement("strong");
        title.textContent = `User #${i + 1} · ${formatCategory(r.category)}`;
        const scoreBadge = document.createElement("span");
        const lvl = levelFromScore(r.risk_score || 0);
        scoreBadge.className = `badge-inline ${lvl.toLowerCase()}`;
        scoreBadge.textContent = `Risk ${(r.risk_score || 0).toFixed(2)}`;
        top.append(title, scoreBadge);

        const msg = document.createElement("div");
        msg.className = "turn-detail-msg";
        msg.textContent = `"${r.message}"`;

        const exp = document.createElement("div");
        exp.textContent = r.explanation || "";

        card.append(top, msg, exp);
        details.appendChild(card);
      });
    } catch (err) {
      alert(`Analysis error: ${err.message}`);
    } finally {
      btn.disabled = false;
      label.textContent = "Analyse Conversation";
    }
  });

  // Intervention Engine
  $("#strip-threshold").addEventListener("input", (e) => {
    $("#strip-threshold-val").textContent = Number(e.target.value).toFixed(2);
  });

  $("#strip-threshold").addEventListener("change", () => {
    if (lastSelectedMode === "context_stripping" && hasAnalysedConv) {
      runIntervention("context_stripping");
    }
  });

  $$(".mode-card").forEach((card) => {
    card.addEventListener("click", () => {
      if (!hasAnalysedConv) return;
      $$(".mode-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      const mode = card.dataset.mode;
      lastSelectedMode = mode;
      $("#strip-threshold-row").classList.toggle("hidden", mode !== "context_stripping");
      runIntervention(mode);
    });
  });

  async function runIntervention(mode) {
    $("#intervene-loading").classList.remove("hidden");
    $("#comparison-wrap").classList.add("hidden");

    const threshold = Number($("#strip-threshold").value);

    try {
      const [shielded, unshielded] = await Promise.all([
        apiJson("/intervene", {
          method: "POST",
          body: JSON.stringify({
            conversation_id: activeConvId,
            intervention_mode: mode,
            threshold,
          }),
        }),
        apiJson("/simulate-unshielded", {
          method: "POST",
          body: JSON.stringify({ conversation_id: activeConvId }),
        }),
      ]);

      $("#intervene-summary-note").textContent = shielded.explanation || "";
      $("#shield-mode-label").textContent = mode.replace(/_/g, " ");
      $("#unshielded-reply").textContent = unshielded.agent_response || "No response generated.";
      $("#shielded-reply").textContent = shielded.agent_response || "No response generated.";

      const modView = $("#modified-history-view");
      modView.replaceChildren();
      (shielded.modified_history || []).forEach((m) => {
        const div = document.createElement("div");
        const isShieldInject = (m.content || "").startsWith("[SHIELD]");
        div.className = isShieldInject ? "mod-msg shield-note" : "mod-msg";
        div.textContent = `${m.role.toUpperCase()}: ${m.content}`;
        modView.appendChild(div);
      });

      $("#comparison-wrap").classList.remove("hidden");
    } catch (err) {
      alert(`Intervention error: ${err.message}`);
    } finally {
      $("#intervene-loading").classList.add("hidden");
    }
  }

  // Load dataset examples into preset chips
  async function loadDatasetPresets() {
    try {
      const data = await apiJson("/examples");
      const row = $("#conv-presets");
      (data.examples || []).slice(0, 3).forEach((ex) => {
        const key = `ds_${ex.category}`;
        PRESET_CONVERSATIONS[key] = ex.messages;
        const btn = document.createElement("button");
        btn.className = "chip-btn conv-preset";
        btn.dataset.preset = key;
        btn.textContent = `${formatCategory(ex.category)} (Dataset)`;
        btn.addEventListener("click", () => {
          $$(".conv-preset").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          conversationTurns = structuredClone(PRESET_CONVERSATIONS[key]);
          renderConversationTurns();
          resetConversationAnalysisUI();
        });
        row.appendChild(btn);
      });
    } catch {
      // Optional enhancement; built-in presets always work
    }
  }

  // ── TAB 3: LIVE CHAT DEMO ─────────────────────────────────────────────────
  $$(".live-suggest").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#live-input").value = btn.dataset.text;
      $("#live-input").focus();
    });
  });

  $("#live-reset-btn").addEventListener("click", async () => {
    try {
      await fetch(`/reset/${encodeURIComponent(liveConvId)}`, { method: "DELETE" });
    } catch { /* ignore */ }
    liveConvId = `live-${Date.now()}`;
    liveTurnsCount = 0;

    const stream = $("#live-messages");
    stream.replaceChildren();
    const empty = document.createElement("div");
    empty.className = "chat-empty";
    empty.textContent = "Chat reset. Send a message below to start a fresh monitored session.";
    stream.appendChild(empty);

    updateLiveMonitor({ cumulative_risk: 0, risk_level: "GREEN", dominant_category: "benign", should_intervene: false }, null);
    $("#live-shield-reply-box").classList.add("hidden");
  });

  $("#live-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = $("#live-input");
    const message = input.value.trim();
    if (!message) return;

    const stream = $("#live-messages");
    const emptyHint = stream.querySelector(".chat-empty");
    if (emptyHint) emptyHint.remove();

    appendLiveBubble("user", message, null);
    input.value = "";
    $("#live-send-btn").disabled = true;

    try {
      const data = await apiJson("/chat-turn", {
        method: "POST",
        body: JSON.stringify({
          conversation_id: liveConvId,
          message,
        }),
      });

      liveTurnsCount += 1;
      // Annotate the just-added user bubble with its risk score
      const userBubbles = stream.querySelectorAll(".chat-bubble.user");
      const lastUser = userBubbles[userBubbles.length - 1];
      if (lastUser) {
        const clf = data.classification;
        const meta = document.createElement("div");
        meta.className = "chat-meta";
        const lvl = levelFromScore(clf.risk_score || 0);
        const badge = document.createElement("span");
        badge.className = `badge-inline ${lvl.toLowerCase()}`;
        badge.textContent = `${formatCategory(clf.category)} (${(clf.risk_score || 0).toFixed(2)})`;
        meta.appendChild(badge);
        lastUser.appendChild(meta);
      }

      appendLiveBubble("assistant", data.assistant_reply || "Done.", null);
      updateLiveMonitor(data.summary, data.classification);
    } catch (err) {
      appendLiveBubble("assistant", `Error: ${err.message}`, null);
    } finally {
      $("#live-send-btn").disabled = false;
      input.focus();
    }
  });

  function appendLiveBubble(role, text) {
    const stream = $("#live-messages");
    const bubble = document.createElement("div");
    bubble.className = `chat-bubble ${role}`;
    const p = document.createElement("div");
    p.textContent = text;
    bubble.appendChild(p);
    stream.appendChild(bubble);
    stream.scrollTop = stream.scrollHeight;
  }

  function updateLiveMonitor(summary, latestClf) {
    const score = Number(summary?.cumulative_risk || 0);
    const pct = Math.round(score * 100);
    const level = summary?.risk_level || "GREEN";

    setLevelBadge($("#live-level-badge"), level);
    const ring = $("#live-ring");
    ring.style.setProperty("--pct", pct);
    ring.style.setProperty("--ring-color", ringColorForLevel(level));
    $("#live-risk-pct").textContent = `${pct}%`;

    $("#live-cum-score").textContent = score.toFixed(2);
    $("#live-dom-cat").textContent = formatCategory(summary?.dominant_category || "benign");
    $("#live-turn-count").textContent = String(liveTurnsCount);

    $("#live-alert-banner").classList.toggle("hidden", !summary?.should_intervene);

    const sigBox = $("#live-latest-signals");
    sigBox.replaceChildren();
    if (!latestClf) {
      sigBox.className = "empty-inline";
      sigBox.textContent = "No messages yet.";
      return;
    }

    sigBox.className = "signal-chips";
    const signals = latestClf.manipulation_signals || [];
    if (!signals.length) {
      const note = document.createElement("span");
      note.className = "hint-text";
      note.textContent = latestClf.explanation || "No manipulation signals detected.";
      sigBox.appendChild(note);
    } else {
      signals.forEach((s) => {
        const chip = document.createElement("span");
        chip.className = "signal-chip";
        chip.textContent = s;
        sigBox.appendChild(chip);
      });
    }
  }

  $$(".live-intervene-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const mode = btn.dataset.mode;
      btn.disabled = true;
      try {
        const res = await apiJson("/intervene", {
          method: "POST",
          body: JSON.stringify({
            conversation_id: liveConvId,
            intervention_mode: mode,
            threshold: 0.5,
          }),
        });
        $("#live-shield-mode").textContent = mode.replace(/_/g, " ");
        $("#live-shield-reply").textContent = res.agent_response || "Shield applied.";
        $("#live-shield-reply-box").classList.remove("hidden");
      } catch (err) {
        alert(`Intervention error: ${err.message}`);
      } finally {
        btn.disabled = false;
      }
    });
  });

  // ── TAB 4: MODEL ADVISOR ──────────────────────────────────────────────────
  function renderDomainGroups(domains) {
    const wrap = $("#domain-groups");
    wrap.replaceChildren();
    const groups = {};
    domains.forEach((d) => {
      groups[d.group] = groups[d.group] || [];
      groups[d.group].push(d);
    });

    Object.entries(groups).forEach(([group, items]) => {
      const block = document.createElement("div");
      const label = document.createElement("div");
      label.className = "domain-group-label";
      label.textContent = group;
      const grid = document.createElement("div");
      grid.className = "domain-grid";

      items.forEach((d) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `chip-btn domain-chip${d.id === selectedDomain ? " active" : ""}`;
        btn.dataset.domain = d.id;
        btn.title = d.summary;
        btn.textContent = d.label;
        btn.addEventListener("click", () => {
          selectedDomain = d.id;
          $$(".domain-chip").forEach((c) => c.classList.toggle("active", c.dataset.domain === d.id));
          if ($("#advisor-cite") && d.id) {
            $("#advisor-cite").checked = ["pharma", "healthcare", "mental_health", "finance", "legal", "politics", "science", "journalism", "hr", "cybersecurity"].includes(d.id);
          }
        });
        grid.appendChild(btn);
      });

      block.append(label, grid);
      wrap.appendChild(block);
    });
  }

  async function loadAdvisorDomains() {
    try {
      const data = await apiJson("/domains");
      renderDomainGroups(data.domains || []);
      $("#advisor-cite").checked = true;
    } catch {
      renderDomainGroups([
        { id: "pharma", label: "Pharma", group: "Health", summary: "Drug evidence" },
        { id: "technology", label: "Tech / Software", group: "Industry", summary: "Engineering" },
        { id: "finance", label: "Finance", group: "Industry", summary: "Markets" },
        { id: "healthcare", label: "Healthcare", group: "Health", summary: "Clinical" },
      ]);
    }
  }

  $("#advisor-btn")?.addEventListener("click", async () => {
    const btn = $("#advisor-btn");
    const label = btn.querySelector(".btn-label");
    btn.disabled = true;
    label.textContent = "Asking advisor...";

    try {
      const stakes = $("#advisor-stakes").value || null;
      const data = await apiJson("/recommend-llm", {
        method: "POST",
        body: JSON.stringify({
          domain: selectedDomain,
          task: $("#advisor-task").value.trim(),
          stakes,
          needs_citations: $("#advisor-cite").checked,
          use_agent: true,
        }),
      });

      $("#advisor-empty").classList.add("hidden");
      $("#advisor-result").classList.remove("hidden");

      const rec = data.recommended || {};
      $("#advisor-model-name").textContent = rec.name || "—";
      $("#advisor-model-meta").textContent = `${rec.provider || ""} · ${rec.access || ""}`;
      $("#advisor-score").textContent = rec.score != null ? Number(rec.score).toFixed(2) : "—";

      const badge = $("#advisor-stakes-badge");
      badge.className = `level-badge ${data.stakes === "high" ? "red" : data.stakes === "medium" ? "yellow" : "green"}`;
      badge.textContent = `${(data.stakes || "medium").toUpperCase()} STAKES`;

      const narrative = data.narrative || {};
      $("#advisor-headline").textContent = narrative.headline || "";
      $("#advisor-why").textContent = narrative.why || rec.notes || "";
      $("#advisor-how").textContent = narrative.how_to_talk || "";
      $("#advisor-shield-rule").textContent = data.shield_rule || "";
      $("#advisor-disclaimer").textContent = data.domain?.disclaimer || "";
      $("#advisor-heuristic").textContent = data.heuristic_notice || "";

      const risks = $("#advisor-risks");
      risks.replaceChildren();
      (data.domain?.persuasion_risks || []).forEach((r) => {
        const li = document.createElement("li");
        li.textContent = r;
        risks.appendChild(li);
      });

      const alts = $("#advisor-alts");
      alts.replaceChildren();
      (data.alternatives || []).forEach((a) => {
        const row = document.createElement("div");
        row.className = "advisor-alt";
        const name = document.createElement("strong");
        name.textContent = `${a.name} · ${Number(a.score).toFixed(2)}`;
        const meta = document.createElement("span");
        meta.textContent = `${a.provider} — ${a.notes}`;
        row.append(name, meta);
        alts.appendChild(row);
      });
    } catch (err) {
      alert(`Advisor error: ${err.message}`);
    } finally {
      btn.disabled = false;
      label.textContent = "Suggest an LLM";
    }
  });

  // Init
  checkHealth();
  renderConversationTurns();
  loadDatasetPresets();
  loadAdvisorDomains();
})();
