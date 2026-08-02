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
    preview: byId("preview-button"),
    previewClear: byId("preview-clear-button"),
    start: byId("start-button"),
    stop: byId("stop-button"),
    reset: byId("reset-button"),
    background: byId("background-button"),
    stateName: byId("state-name"),
    stateCode: byId("state-code"),
    stateMessage: byId("state-message"),
    progress: byId("progress-fill"),
    planSize: byId("plan-size"),
    planTitle: byId("plan-title"),
    planPanel: byId("plan-panel"),
    planConfidence: byId("plan-confidence"),
    stepList: byId("step-list"),
    serialDot: byId("serial-dot"),
    serialState: byId("serial-state"),
    temperature: byId("temperature"),
    diskFree: byId("disk-free"),
    toast: byId("toast"),
    backgroundDialog: byId("background-dialog"),
    calibration: byId("calibration-button"),
    calibrationDialog: byId("calibration-dialog"),
    calibrationSubmit: byId("calibration-submit"),
    calibrationClear: byId("calibration-clear-btn"),
    calibrationCanvas: byId("calibration-canvas"),
    calibrationPoints: byId("calibration-points"),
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
  let previewPending = false;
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
    if (
      requestPending ||
      previewPending ||
      latestStatus?.running ||
      mode === selectedMode
    ) return;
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
    const timeLimitExceeded = Boolean(status.time_limit_exceeded);
    elements.countdown.textContent = timeLimitExceeded
      ? `+${formatTime(status.overtime_seconds || 0)}`
      : formatTime(status.remaining_seconds);
    elements.countdown.title = timeLimitExceeded
      ? "已超过 120 秒，任务继续执行"
      : "120 秒任务计时";
    elements.countdown.style.color = timeLimitExceeded ? "var(--red)" : "";
    const ratio = Math.max(
      0,
      Math.min(
        1,
        timeLimitExceeded
          ? 0
          : status.remaining_seconds / status.time_limit_seconds,
      ),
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
    const preview = status.preview || {};
    elements.pieces.textContent = String(vision.pieces);
    if (!vision.paper_detected) {
      elements.stability.textContent = "未检测到 A4 工作区";
    } else if (preview.status === "planning") {
      elements.stability.textContent = "正在生成规划预览";
    } else if (preview.active) {
      elements.stability.textContent = "路径已叠加 · NO TX";
    } else if (
      Number(preview.sample_count || 0) < Number(preview.required_samples || 10)
    ) {
      elements.stability.textContent = `预览采样 ${preview.sample_count || 0}/${preview.required_samples || 10}`;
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
    const isPreview = plan?.kind === "preview" || plan?.preview === true;
    elements.planPanel.classList.toggle("preview-active", isPreview);
    elements.stepList.replaceChildren();
    if (!plan || !plan.steps.length) {
      elements.planTitle.textContent = "动作序列";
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
    elements.planTitle.textContent = isPreview
      ? "规划预览 · 未发送下位机"
      : "动作序列";
    elements.planSize.textContent = `${plan.long_side_mm.toFixed(1)} × ${plan.short_side_mm.toFixed(1)} mm · ${plan.steps.length} 步`;
    elements.planConfidence.textContent = `${isPreview ? "PREVIEW" : "CONF"} ${(plan.confidence * 100).toFixed(0)}%`;
    plan.steps.forEach((step) => {
      const motionStep = Array.isArray(status.motion?.plan_steps)
        ? status.motion.plan_steps.find(
          (item) => item.order === step.order && item.piece_id === step.piece_id,
        )
        : null;
      const paperLong = Number(status.motion?.paper_long_mm);
      const canConvertVisionCoordinates =
        Number.isFinite(paperLong) &&
        Array.isArray(step.source_mm) && step.source_mm.length === 2 &&
        Array.isArray(step.target_mm) && step.target_mm.length === 2;
      const derivedSourceBoard = canConvertVisionCoordinates
        ? [Number(step.source_mm[1]), paperLong - Number(step.source_mm[0])]
        : null;
      const derivedTargetBoard = canConvertVisionCoordinates
        ? [Number(step.target_mm[1]), paperLong - Number(step.target_mm[0])]
        : null;
      const sourceBoard =
        step.source_board_mm || motionStep?.source_board_mm || derivedSourceBoard;
      const targetBoard =
        step.target_board_mm || motionStep?.target_board_mm || derivedTargetBoard;
      const hasBoardCoordinates =
        Array.isArray(sourceBoard) && sourceBoard.length === 2 &&
        Array.isArray(targetBoard) && targetBoard.length === 2 &&
        sourceBoard.every((value) => Number.isFinite(Number(value))) &&
        targetBoard.every((value) => Number.isFinite(Number(value)));
      const sourceCoordinates = hasBoardCoordinates ? sourceBoard : step.source_mm;
      const targetCoordinates = hasBoardCoordinates ? targetBoard : step.target_mm;
      const formatCoordinates = (coordinates) =>
        coordinates.map((value) => Number(value).toFixed(1)).join(", ");
      const row = document.createElement("div");
      row.className = "step-row";
      if (!isPreview && status.current_step === step.order && status.running) {
        row.classList.add("active");
      } else if (!isPreview && (
        status.current_step > step.order ||
        status.state === "DONE" ||
        status.state === "FINAL_VERIFY"
      )) {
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
      coordinates.textContent = hasBoardCoordinates
        ? `机床 X/Y (${formatCoordinates(sourceCoordinates)}) → (${formatCoordinates(targetCoordinates)}) mm`
        : `视觉 U/V (${formatCoordinates(sourceCoordinates)}) → (${formatCoordinates(targetCoordinates)}) mm`;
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
    const preview = status.preview || {};
    const modeLocked =
      status.running ||
      Boolean(pendingMode) ||
      previewPending ||
      preview.status === "planning";
    taskCards.forEach((card) => {
      card.disabled = modeLocked;
    });
    elements.start.disabled =
      !controls.can_start || requestPending || previewPending;
    elements.preview.disabled =
      !controls.can_preview || requestPending || previewPending;
    elements.previewClear.disabled =
      !controls.can_clear_preview || requestPending || previewPending;
    elements.stop.disabled = !controls.can_abort || abortPending;
    elements.reset.disabled =
      !controls.can_reset || requestPending || previewPending;
    elements.background.disabled =
      !controls.can_capture_background || requestPending || previewPending;
    elements.calibration.disabled =
      !controls.can_calibrate || requestPending || previewPending;

    const previewStrong = elements.preview.querySelector("strong");
    const previewSmall = elements.preview.querySelector("small");
    if (preview.status === "planning" || previewPending) {
      previewStrong.textContent = "正在规划预览";
      previewSmall.textContent = "VISION ONLY · NO SERIAL TX";
    } else if (preview.active) {
      previewStrong.textContent = "重新规划预览";
      previewSmall.textContent = "LIVE OVERLAY · NO MOTION · NO TX · P";
    } else if (
      Number(preview.sample_count || 0) < Number(preview.required_samples || 10)
    ) {
      previewStrong.textContent = `预览采样 ${preview.sample_count || 0}/${preview.required_samples || 10}`;
      previewSmall.textContent = "KEEP PIECES STILL · NO SERIAL TX";
    } else {
      previewStrong.textContent = "规划预览";
      previewSmall.textContent = "LIVE PATH · NO MOTION · NO SERIAL TX · P";
    }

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

  async function requestPlanPreview() {
    if (previewPending || elements.preview.disabled) return;
    previewPending = true;
    updateControls(latestStatus || {
      controls: {},
      preview: {},
      state: "",
      running: false,
    });
    try {
      const payload = await api("/api/v1/plans/preview", {
        method: "POST",
        body: JSON.stringify({ mode: selectedMode }),
      });
      showToast(`${payload.message} · ${payload.preview_id}`);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      previewPending = false;
    }
  }

  async function clearPlanPreview() {
    if (previewPending || elements.previewClear.disabled) return;
    previewPending = true;
    elements.previewClear.disabled = true;
    try {
      const payload = await api("/api/v1/plans/preview/clear", {
        method: "POST",
        body: "{}",
      });
      showToast(payload.message);
    } catch (error) {
      showToast(error.message, true);
    } finally {
      previewPending = false;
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
  elements.preview.addEventListener("click", requestPlanPreview);
  elements.previewClear.addEventListener("click", clearPlanPreview);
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
      elements.backgroundDialog.open ||
      elements.calibrationDialog.open
    ) {
      return;
    }
    if (event.key === "1") chooseMode("fixed");
    if (event.key === "2") chooseMode("geometry");
    if (event.key === "3") chooseMode("texture");
    if (event.key.toLowerCase() === "p" && !interactiveTarget) {
      requestPlanPreview();
    }
    if (event.code === "Space" && !interactiveTarget) {
      event.preventDefault();
      startMission();
    }
    if (event.key === "Escape") stopMission();
  });


  /* ---- calibration interaction ---- */
  const cal = {
    image: null,
    points: [],
  };
  const CAL_COLORS = ["#FF4444", "#44FF44", "#4488FF", "#FFAA00"];
  const CAL_LABELS = ["\u5de6\u4e0a", "\u53f3\u4e0a", "\u53f3\u4e0b", "\u5de6\u4e0b"];

  async function enterCalibration() {
    try {
      const resp = await fetch("/api/v1/calibration/snapshot", { cache: "no-store" });
      if (!resp.ok) throw new Error("\u6444\u50cf\u5934\u672a\u5c31\u7eea");
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      cal.image = new Image();
      cal.image.src = url;
      const savedPoints = latestStatus?.vision?.manual_paper_quad_px;
      cal.points = Array.isArray(savedPoints)
        ? savedPoints.map((point) => [Number(point[0]), Number(point[1])])
        : [];
      cal.image.onload = function () {
        const canvas = elements.calibrationCanvas;
        canvas.width = cal.image.naturalWidth;
        canvas.height = cal.image.naturalHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(cal.image, 0, 0);
        if (cal.points.length) {
          redrawCalibration();
          updateCalibrationBadges();
        }
      };
      elements.calibrationSubmit.disabled = cal.points.length !== 4;
      updateCalibrationBadges();
      elements.calibrationDialog.showModal();
    } catch (e) {
      showToast(e.message, true);
    }
  }

  elements.calibrationCanvas.addEventListener("click", function (e) {
    if (!cal.image || cal.points.length >= 4) return;
    const canvas = elements.calibrationCanvas;
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / rect.width;
    const sy = canvas.height / rect.height;
    const x = (e.clientX - rect.left) * sx;
    const y = (e.clientY - rect.top) * sy;
    cal.points.push([Math.round(x), Math.round(y)]);
    redrawCalibration();
    updateCalibrationBadges();
    if (cal.points.length === 4) {
      elements.calibrationSubmit.disabled = false;
    }
  });

  elements.calibrationCanvas.addEventListener("contextmenu", function (e) {
    e.preventDefault();
    if (cal.points.length > 0) {
      cal.points.pop();
      redrawCalibration();
      updateCalibrationBadges();
      elements.calibrationSubmit.disabled = true;
    }
  });

  elements.calibrationCanvas.addEventListener("wheel", function (e) {
    if (cal.points.length > 0) {
      e.preventDefault();
      cal.points.pop();
      redrawCalibration();
      updateCalibrationBadges();
      elements.calibrationSubmit.disabled = true;
    }
  });

  function redrawCalibration() {
    const canvas = elements.calibrationCanvas;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (cal.image) ctx.drawImage(cal.image, 0, 0);

    if (cal.points.length >= 2) {
      ctx.strokeStyle = "rgba(0, 178, 255, 0.7)";
      ctx.lineWidth = 2.5;
      ctx.setLineDash([8, 4]);
      ctx.beginPath();
      cal.points.forEach(function (p, i) {
        i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]);
      });
      if (cal.points.length === 4) ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
    }

    cal.points.forEach(function (p, i) {
      var c = CAL_COLORS[i];
      ctx.shadowColor = c;
      ctx.shadowBlur = 12;
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.arc(p[0], p[1], 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;

      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(p[0] - 16, p[1]);
      ctx.lineTo(p[0] + 16, p[1]);
      ctx.moveTo(p[0], p[1] - 16);
      ctx.lineTo(p[0], p[1] + 16);
      ctx.stroke();

      ctx.fillStyle = c;
      ctx.font = "bold 18px monospace";
      ctx.fillText(CAL_LABELS[i], p[0] + 16, p[1] - 8);
    });
  }

  function updateCalibrationBadges() {
    elements.calibrationPoints.innerHTML = CAL_LABELS.map(function (label, i) {
      var pt = cal.points[i];
      var text = pt ? "X:" + pt[0] + " Y:" + pt[1] : "\u7b49\u5f85\u70b9\u51fb\u2026";
      return '<span style="color:' + CAL_COLORS[i] + ';font-weight:bold">\u25cf ' + label + "</span> <span style=\"color:#888\">" + text + "</span>";
    }).join("\u00a0\u00a0|\u00a0\u00a0");
  }

  async function submitCalibration() {
    try {
      var payload = await api("/api/v1/calibration/paper", {
        method: "POST",
        body: JSON.stringify({ corners: cal.points }),
      });
      showToast(payload.message);
      elements.calibrationDialog.close();
    } catch (e) {
      showToast(e.message, true);
    }
  }

  async function clearCalibration() {
    try {
      var payload = await api("/api/v1/calibration/paper/clear", {
        method: "POST",
        body: JSON.stringify({}),
      });
      showToast(payload.message);
      cal.points = [];
      redrawCalibration();
      updateCalibrationBadges();
      elements.calibrationDialog.close();
    } catch (e) {
      showToast(e.message, true);
    }
  }

  elements.calibration.addEventListener("click", enterCalibration);
  elements.calibrationSubmit.addEventListener("click", function (e) {
    e.preventDefault();
    submitCalibration();
  });
  elements.calibrationClear.addEventListener("click", function (e) {
    e.preventDefault();
    clearCalibration();
  });
  elements.calibrationDialog.addEventListener("close", function () {
    if (cal.image && cal.image.src) URL.revokeObjectURL(cal.image.src);
    cal.image = null;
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
