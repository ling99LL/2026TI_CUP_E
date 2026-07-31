(() => {
  "use strict";

  const byId = (id) => document.getElementById(id);
  const taskCards = Array.from(document.querySelectorAll(".task-card"));
  const stateRail = Array.from(document.querySelectorAll(".state-rail li"));
  const elements = {
    globalStatus: byId("global-status"),
    globalStatusText: byId("global-status-text"),
    motionMode: byId("motion-mode"),
    countdown: byId("countdown"),
    clockProgress: byId("clock-progress"),
    cameraDot: byId("camera-dot"),
    cameraLabel: byId("camera-label"),
    cameraFps: byId("camera-fps"),
    cameraOffline: byId("camera-offline"),
    stream: byId("camera-stream"),
    pieces: byId("metric-pieces"),
    stability: byId("metric-stability"),
    geometry: byId("metric-geometry"),
    texture: byId("metric-texture"),
    textureFoot: byId("texture-foot"),
    planTime: byId("metric-plan-time"),
    candidates: byId("metric-candidates"),
    runId: byId("run-id"),
    detectionList: byId("detection-list"),
    eventLog: byId("event-log"),
    selectedTaskName: byId("selected-task-name"),
    start: byId("start-button"),
    stop: byId("stop-button"),
    reset: byId("reset-button"),
    background: byId("background-button"),
    stateName: byId("state-name"),
    stateCode: byId("state-code"),
    stateMessage: byId("state-message"),
    progress: byId("progress-fill"),
    planSize: byId("plan-size"),
    planConfidence: byId("plan-confidence"),
    stepList: byId("step-list"),
    serialDot: byId("serial-dot"),
    serialState: byId("serial-state"),
    temperature: byId("temperature"),
    diskFree: byId("disk-free"),
    toast: byId("toast"),
    backgroundDialog: byId("background-dialog"),
  };

  const modeNames = {
    fixed: "固定四片 · 100 × 60 mm",
    geometry: "未知纯白 · 动态 1–4 片",
    texture: "扑克牌纹理 · 几何 + 花纹",
  };

  const stateOrder = [
    "EXPOSURE_SETTLE",
    "DETECT_STABLE",
    "PLAN",
    "EXECUTE",
    "FINAL_VERIFY",
    "DONE",
  ];

  let selectedMode = "fixed";
  let latestStatus = null;
  let pollTimer = null;
  let toastTimer = null;
  let requestPending = false;
  let abortPending = false;
  let pendingMode = null;
  let consecutiveFailures = 0;
  let lastStatusAt = 0;
  let streamHealthy = false;
  let streamRetryTimer = null;
  let lastStreamReconnectAt = Date.now();

  function reconnectStream(markOffline = false) {
    window.clearTimeout(streamRetryTimer);
    lastStreamReconnectAt = Date.now();
    if (markOffline) {
      streamHealthy = false;
      elements.cameraOffline.hidden = false;
    }
    elements.stream.src = `/api/v1/preview.mjpg?reconnect=${Date.now()}`;
  }

  function showToast(message, error = false) {
    window.clearTimeout(toastTimer);
    elements.toast.textContent = message;
    elements.toast.classList.toggle("error", error);
    elements.toast.classList.add("visible");
    toastTimer = window.setTimeout(() => {
      elements.toast.classList.remove("visible");
    }, 2800);
  }

  async function api(path, options = {}, timeoutMs = 5000) {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
    const { headers = {}, ...requestOptions } = options;
    try {
      const response = await fetch(path, {
        cache: "no-store",
        ...requestOptions,
        headers: {
          "Content-Type": "application/json",
          ...headers,
        },
        signal: controller.signal,
      });
      let payload = {};
      try {
        payload = await response.json();
      } catch (_error) {
        payload = { message: `HTTP ${response.status}` };
      }
      if (!response.ok) {
        throw new Error(payload.message || `HTTP ${response.status}`);
      }
      return payload;
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function formatTime(seconds) {
    const value = Math.max(0, Number(seconds) || 0);
    const minutes = Math.floor(value / 60);
    const remaining = value - minutes * 60;
    return `${String(minutes).padStart(2, "0")}:${remaining
      .toFixed(1)
      .padStart(4, "0")}`;
  }

  function score(value) {
    return value === null || value === undefined
      ? "—"
      : Number(value).toFixed(3);
  }

  function selectModeLocally(mode) {
    selectedMode = mode;
    taskCards.forEach((card) => {
      const selected = card.dataset.mode === mode;
      card.classList.toggle("selected", selected);
      card.setAttribute("aria-checked", String(selected));
      card.tabIndex = selected ? 0 : -1;
    });
    elements.selectedTaskName.textContent = modeNames[mode] || mode;
    elements.textureFoot.textContent =
      mode === "texture" ? "纹理连续性参与重排" : "仅纹理模式启用";
  }

  async function chooseMode(mode) {
    if (requestPending || latestStatus?.running || mode === selectedMode) return;
    const previous = selectedMode;
    selectModeLocally(mode);
    requestPending = true;
    pendingMode = mode;
    try {
      const payload = await api("/api/v1/mode", {
        method: "POST",
        body: JSON.stringify({ mode }),
      });
      showToast(payload.message);
    } catch (error) {
      selectModeLocally(previous);
      showToast(error.message, true);
    } finally {
      pendingMode = null;
      requestPending = false;
    }
  }

  function updateGlobalState(status) {
    const className =
      status.state === "ERROR" || status.state === "SAFE_STOP"
        ? "error"
        : status.state === "DONE"
          ? "done"
          : status.running
            ? "running"
            : status.ready
              ? "ready"
              : "waiting";
    elements.globalStatus.className = `status-pill ${className}`;
    elements.globalStatusText.textContent = status.state_label;
    elements.motionMode.textContent = `MOTION / ${status.motion.mode.toUpperCase()}`;
    elements.countdown.textContent = formatTime(status.remaining_seconds);
    const ratio = Math.max(
      0,
      Math.min(1, status.remaining_seconds / status.time_limit_seconds),
    );
    elements.clockProgress.style.width = `${ratio * 100}%`;
    elements.clockProgress.style.background =
      ratio < 0.2 ? "var(--red)" : "var(--amber)";

    elements.stateName.textContent = status.state_label;
    elements.stateCode.textContent = status.state;
    elements.stateMessage.textContent = status.message;
    elements.progress.style.width = `${Math.round(status.progress * 100)}%`;
    elements.runId.textContent = status.run_id
      ? `RUN / ${status.run_id}`
      : "RUN / STANDBY";
  }

  function updateCamera(status) {
    const camera = status.camera;
    elements.cameraDot.classList.toggle("online", camera.connected);
    elements.cameraLabel.textContent = camera.connected
      ? `${camera.width}×${camera.height} / ${camera.backend.toUpperCase()}`
      : "CAMERA OFFLINE";
    elements.cameraFps.textContent = `${Number(camera.fps || 0).toFixed(1)} FPS`;
    elements.cameraOffline.hidden = camera.connected && streamHealthy;
  }

  function updateMetrics(status) {
    const vision = status.vision;
    const plan = status.plan;
    elements.pieces.textContent = String(vision.pieces);
    if (!vision.paper_detected) {
      elements.stability.textContent = "未检测到 A4 工作区";
    } else if (vision.stable) {
      elements.stability.textContent = "场景已锁定";
    } else {
      elements.stability.textContent = `稳定帧 ${vision.stable_count}`;
    }
    elements.geometry.textContent = score(plan?.geometry_score);
    elements.texture.textContent =
      status.mode === "texture" ? score(plan?.texture_score) : "N/A";
    elements.planTime.textContent =
      plan?.elapsed_ms === undefined ? "—" : String(plan.elapsed_ms);
    elements.candidates.textContent = plan
      ? `候选 ${plan.candidate_count} · 节点 ${plan.nodes}`
      : "候选 —";
  }

  function updateStateRail(status) {
    const normalizedState =
      status.state === "CAPTURE_BURST" ? "EXPOSURE_SETTLE" : status.state;
    const activeIndex = stateOrder.indexOf(normalizedState);
    stateRail.forEach((item, index) => {
      item.classList.toggle("active", index === activeIndex);
      const passed =
        normalizedState === "DONE" ? true : activeIndex >= 0 && index < activeIndex;
      item.classList.toggle("passed", passed);
    });
  }

  function updateDetections(status) {
    elements.detectionList.replaceChildren();
    if (!status.detections.length) {
      const empty = document.createElement("div");
      empty.className = "empty-row";
      empty.textContent = "等待检测碎片";
      elements.detectionList.appendChild(empty);
      return;
    }
    status.detections.forEach((piece) => {
      const row = document.createElement("div");
      row.className = "detection-row";
      const id = document.createElement("strong");
      id.className = "detection-id";
      id.textContent = `P${piece.id}`;
      const position = document.createElement("span");
      position.textContent = `X ${piece.pick_mm[0].toFixed(1)} · Y ${piece.pick_mm[1].toFixed(1)}`;
      const vertices = document.createElement("b");
      vertices.textContent = `${piece.vertices}V`;
      const angle = document.createElement("b");
      angle.textContent = `${piece.angle_degrees >= 0 ? "+" : ""}${piece.angle_degrees.toFixed(1)}°`;
      row.append(id, position, vertices, angle);
      elements.detectionList.appendChild(row);
    });
  }

  function updateEvents(status) {
    const events = status.events.slice(-10).reverse();
    elements.eventLog.replaceChildren();
    if (!events.length) {
      const row = document.createElement("div");
      row.className = "event-row muted";
      row.innerHTML = "<time>--:--:--</time><span>等待系统事件</span>";
      elements.eventLog.appendChild(row);
      return;
    }
    events.forEach((event) => {
      const row = document.createElement("div");
      row.className = `event-row ${event.level || ""}`;
      const time = document.createElement("time");
      time.textContent = event.time;
      const message = document.createElement("span");
      message.textContent = event.message;
      row.append(time, message);
      elements.eventLog.appendChild(row);
    });
  }

  function updatePlan(status) {
    const plan = status.plan;
    elements.stepList.replaceChildren();
    if (!plan || !plan.steps.length) {
      elements.planSize.textContent = "等待规划";
      elements.planConfidence.textContent = "CONF —";
      const empty = document.createElement("div");
      empty.className = "empty-plan";
      const icon = document.createElement("span");
      icon.textContent = "＋";
      const text = document.createElement("p");
      text.textContent = "稳定检测后自动生成搬运路径";
      empty.append(icon, text);
      elements.stepList.appendChild(empty);
      return;
    }
    elements.planSize.textContent = `${plan.long_side_mm.toFixed(1)} × ${plan.short_side_mm.toFixed(1)} mm · ${plan.steps.length} 步`;
    elements.planConfidence.textContent = `CONF ${(plan.confidence * 100).toFixed(0)}%`;
    plan.steps.forEach((step) => {
      const row = document.createElement("div");
      row.className = "step-row";
      if (status.current_step === step.order && status.running) {
        row.classList.add("active");
      } else if (
        status.current_step > step.order ||
        status.state === "DONE" ||
        status.state === "FINAL_VERIFY"
      ) {
        row.classList.add("done");
      }
      const order = document.createElement("span");
      order.className = "step-order";
      order.textContent = String(step.order).padStart(2, "0");
      const main = document.createElement("span");
      main.className = "step-main";
      const title = document.createElement("strong");
      title.textContent = `P${step.piece_id} · 移动 ${step.distance_mm.toFixed(1)} mm`;
      const coordinates = document.createElement("span");
      coordinates.textContent = `(${step.source_mm[0]}, ${step.source_mm[1]}) → (${step.target_mm[0]}, ${step.target_mm[1]})`;
      main.append(title, coordinates);
      const rotation = document.createElement("span");
      rotation.className = "step-rotation";
      rotation.textContent = `R ${step.rotation_degrees >= 0 ? "+" : ""}${step.rotation_degrees.toFixed(1)}°`;
      row.append(order, main, rotation);
      elements.stepList.appendChild(row);
    });
  }

  function updateHardware(status) {
    const motion = status.motion;
    elements.serialDot.classList.toggle("online", motion.connected);
    elements.serialState.textContent = `STM32 / ${motion.stm32}`;
    elements.temperature.textContent =
      status.system.temperature_c === null
        ? "TEMP / --"
        : `TEMP / ${status.system.temperature_c.toFixed(1)}°C`;
    elements.diskFree.textContent =
      status.system.disk_free_gb === null
        ? "DISK / --"
        : `DISK / ${status.system.disk_free_gb.toFixed(1)}G`;
  }

  function updateControls(status) {
    const controls = status.controls || {};
    const modeLocked = status.running || Boolean(pendingMode);
    taskCards.forEach((card) => {
      card.disabled = modeLocked;
    });
    elements.start.disabled = !controls.can_start || requestPending;
    elements.stop.disabled = !controls.can_abort || abortPending;
    elements.reset.disabled = !controls.can_reset || requestPending;
    elements.background.disabled =
      !controls.can_capture_background || requestPending;

    const startStrong = elements.start.querySelector("strong");
    const startSmall = elements.start.querySelector("small");
    if (status.running) {
      startStrong.textContent = "任务执行中";
      startSmall.textContent = `${status.current_phase} · STEP ${status.current_step}/${status.steps_total}`;
    } else if (status.state === "DONE") {
      startStrong.textContent = "再次执行";
      startSmall.textContent = "START NEW MISSION · SPACE";
    } else {
      startStrong.textContent = "开始执行";
      startSmall.textContent = "START MISSION · SPACE";
    }
  }

  function render(status) {
    latestStatus = status;
    consecutiveFailures = 0;
    lastStatusAt = Date.now();
    if (!pendingMode) selectModeLocally(status.mode);
    updateGlobalState(status);
    updateCamera(status);
    updateMetrics(status);
    updateStateRail(status);
    updateDetections(status);
    updateEvents(status);
    updatePlan(status);
    updateHardware(status);
    updateControls(status);
  }

  async function poll() {
    try {
      const status = await api("/api/v1/status", {}, 1800);
      render(status);
    } catch (error) {
      consecutiveFailures += 1;
      if (consecutiveFailures >= 1) markStale();
    } finally {
      pollTimer = window.setTimeout(poll, 450);
    }
  }

  async function startMission() {
    if (requestPending || elements.start.disabled) return;
    requestPending = true;
    updateControls(latestStatus || { camera: { connected: false }, state: "", running: false });
    // Emergency stop must remain reachable while the start request is in flight.
    elements.stop.disabled = false;
    try {
      const key = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
      const payload = await api("/api/v1/runs", {
        method: "POST",
        headers: { "Idempotency-Key": key },
        body: JSON.stringify({ mode: selectedMode }),
      });
      showToast(`${payload.message} · ${payload.run_id}`);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      requestPending = false;
    }
  }

  async function stopMission() {
    if (abortPending || !latestStatus) return;
    abortPending = true;
    elements.stop.disabled = true;
    try {
      const payload = await api("/api/v1/runs/abort", {
        method: "POST",
        body: JSON.stringify({ reason: "网页安全停止" }),
      });
      showToast(payload.message);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      abortPending = false;
    }
  }

  async function resetSystem() {
    if (requestPending || elements.reset.disabled) return;
    requestPending = true;
    try {
      const payload = await api("/api/v1/reset", {
        method: "POST",
        body: "{}",
      });
      showToast(payload.message);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      requestPending = false;
    }
  }

  async function captureBackground() {
    if (
      requestPending ||
      !latestStatus?.controls?.can_capture_background
    ) return;
    requestPending = true;
    try {
      const payload = await api("/api/v1/calibration/background", {
        method: "POST",
        body: "{}",
      });
      showToast(payload.message);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      requestPending = false;
    }
  }

  taskCards.forEach((card) => {
    card.addEventListener("click", () => chooseMode(card.dataset.mode));
    card.addEventListener("keydown", (event) => {
      if (!["ArrowDown", "ArrowRight", "ArrowUp", "ArrowLeft"].includes(event.key)) {
        return;
      }
      event.preventDefault();
      const direction = ["ArrowDown", "ArrowRight"].includes(event.key) ? 1 : -1;
      const currentIndex = taskCards.indexOf(card);
      const next = taskCards[
        (currentIndex + direction + taskCards.length) % taskCards.length
      ];
      next.focus();
      chooseMode(next.dataset.mode);
    });
  });
  elements.start.addEventListener("click", startMission);
  elements.stop.addEventListener("click", stopMission);
  elements.reset.addEventListener("click", resetSystem);
  elements.background.addEventListener("click", () => {
    elements.backgroundDialog.returnValue = "";
    if (typeof elements.backgroundDialog.showModal === "function") {
      elements.backgroundDialog.showModal();
    } else if (window.confirm("确认空工作区内没有碎片后采集背景？")) {
      captureBackground();
    }
  });
  elements.backgroundDialog.addEventListener("close", () => {
    if (
      elements.backgroundDialog.returnValue === "confirm" &&
      latestStatus?.controls?.can_capture_background
    ) {
      captureBackground();
    }
  });
  elements.stream.addEventListener("error", () => {
    streamHealthy = false;
    elements.cameraOffline.hidden = false;
    window.clearTimeout(streamRetryTimer);
    streamRetryTimer = window.setTimeout(() => {
      reconnectStream(false);
    }, 1400);
  });
  elements.stream.addEventListener("load", () => {
    streamHealthy = true;
    if (latestStatus?.camera.connected) elements.cameraOffline.hidden = true;
  });
  window.setInterval(() => {
    if (
      document.visibilityState === "visible" &&
      latestStatus?.camera.connected &&
      Date.now() - lastStreamReconnectAt >= 25000
    ) {
      reconnectStream(false);
    }
  }, 5000);
  document.addEventListener("visibilitychange", () => {
    if (
      document.visibilityState === "visible" &&
      latestStatus?.camera.connected &&
      Date.now() - lastStreamReconnectAt >= 3000
    ) {
      reconnectStream(false);
    }
  });

  window.addEventListener("keydown", (event) => {
    const interactiveTarget =
      event.target instanceof HTMLElement &&
      Boolean(
        event.target.closest(
          "button, a, [role='radio'], input, textarea, select, [contenteditable='true']",
        ),
      );
    if (
      event.target instanceof HTMLInputElement ||
      event.target instanceof HTMLTextAreaElement ||
      elements.backgroundDialog.open
    ) {
      return;
    }
    if (event.key === "1") chooseMode("fixed");
    if (event.key === "2") chooseMode("geometry");
    if (event.key === "3") chooseMode("texture");
    if (event.code === "Space" && !interactiveTarget) {
      event.preventDefault();
      startMission();
    }
    if (event.key === "Escape") stopMission();
  });

  selectModeLocally("fixed");
  poll();

  function markStale() {
    elements.globalStatus.className = "status-pill error";
    elements.globalStatusText.textContent = "JETSON 数据中断";
    elements.cameraOffline.hidden = false;
    elements.serialDot.classList.remove("online");
    taskCards.forEach((card) => {
      card.disabled = true;
    });
    elements.start.disabled = true;
    elements.reset.disabled = true;
    elements.background.disabled = true;
    // A stop request remains available when the last known state was running.
    elements.stop.disabled = !(latestStatus?.running) || abortPending;
    if (Date.now() - lastStatusAt > 1800) {
      elements.stateMessage.textContent = "状态数据已过期，正在重连本机服务";
    }
  }
})();
