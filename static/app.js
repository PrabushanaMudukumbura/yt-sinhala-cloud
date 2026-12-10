(() => {
  "use strict";

  const GEMINI_OUTPUT_SAMPLE_RATE = 24000;
  const INITIAL_JITTER_BUFFER_SEC = 0.08;
  const WS_HEARTBEAT_MS = 25000;

  // DOM Elements
  const urlInput = document.getElementById("youtubeUrl");
  const clearUrlBtn = document.getElementById("clearUrlBtn");
  const startBtn = document.getElementById("startBtn");
  const stopBtn = document.getElementById("stopBtn");
  const statusPill = document.getElementById("statusPill");
  const statusBadgeText = document.getElementById("statusBadgeText");
  const statusMessage = document.getElementById("statusMessage");
  const videoTitleEl = document.getElementById("videoTitle");
  const modelTag = document.getElementById("modelTag");
  const ytIframe = document.getElementById("ytPlayer");
  const videoPlaceholder = document.getElementById("videoPlaceholder");
  const volumeSlider = document.getElementById("volumeSlider");
  const volumeValue = document.getElementById("volumeValue");
  const audioMeter = document.getElementById("audioMeter");
  const meterBars = Array.from(audioMeter.querySelectorAll("span"));
  const transcriptCard = document.getElementById("transcriptCard");
  const transcriptText = document.getElementById("transcriptText");
  const installBtn = document.getElementById("installBtn");

  // State
  let ws = null;
  let wsHeartbeatTimer = null;
  let reconnectTimer = null;
  let isTranslating = false;
  let pendingStartUrl = null;
  let activeVideoId = null;

  // Web Audio API State (24kHz 16-bit PCM Queue Player)
  let audioCtx = null;
  let gainNode = null;
  let analyserNode = null;
  let nextPlayTime = 0;
  let pcmCarryByte = null;
  const activeSources = new Set();
  let meterRafId = null;
  let transcriptBuffer = "";

  // ---------------------------------------------------------------------------
  // YouTube URL Parsing & Muted Iframe Embed Control
  // ---------------------------------------------------------------------------
  function parseYouTubeVideo(rawUrl) {
    if (!rawUrl || typeof rawUrl !== "string") return null;
    let candidate = rawUrl.trim();
    if (!/^https?:\/\//i.test(candidate)) {
      candidate = "https://" + candidate;
    }
    let parsed;
    try {
      parsed = new URL(candidate);
    } catch {
      return null;
    }

    const host = parsed.hostname.toLowerCase();
    const validHosts = new Set([
      "youtube.com",
      "www.youtube.com",
      "m.youtube.com",
      "music.youtube.com",
      "youtu.be",
      "www.youtu.be",
      "youtube-nocookie.com",
      "www.youtube-nocookie.com",
    ]);
    if (!validHosts.has(host)) return null;

    const segments = parsed.pathname.split("/").filter(Boolean);
    let videoId = null;

    if (host === "youtu.be" || host === "www.youtu.be") {
      videoId = segments[0] || null;
    } else if (parsed.searchParams.get("v")) {
      videoId = parsed.searchParams.get("v");
    } else if (
      segments.length >= 2 &&
      ["shorts", "live", "embed", "v"].includes(segments[0])
    ) {
      videoId = segments[1];
    }

    if (!videoId || !/^[A-Za-z0-9_-]{11}$/.test(videoId)) {
      return null;
    }

    const rawStart =
      parsed.searchParams.get("t") || parsed.searchParams.get("start") || "0";
    const startSeconds = parseTimestampSeconds(rawStart);
    return { videoId, startSeconds };
  }

  function parseTimestampSeconds(raw) {
    if (!raw) return 0;
    const clean = String(raw).trim().toLowerCase();
    if (/^\d+$/.test(clean)) return parseInt(clean, 10);
    const match = clean.match(/^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$/);
    if (!match) return 0;
    const h = parseInt(match[1] || "0", 10);
    const m = parseInt(match[2] || "0", 10);
    const s = parseInt(match[3] || "0", 10);
    return h * 3600 + m * 60 + s;
  }

  function loadMutedYouTubeEmbed(videoId, startSeconds = 0, autoplay = true) {
    if (!videoId) return;
    activeVideoId = videoId;

    const params = new URLSearchParams({
      autoplay: autoplay ? "1" : "0",
      mute: "1",
      playsinline: "1",
      enablejsapi: "1",
      rel: "0",
      modestbranding: "1",
      origin: window.location.origin,
    });
    if (startSeconds > 0) {
      params.set("start", String(startSeconds));
    }

    const embedSrc = `https://www.youtube.com/embed/${encodeURIComponent(
      videoId
    )}?${params.toString()}`;

    if (ytIframe.getAttribute("src") !== embedSrc) {
      ytIframe.setAttribute("src", embedSrc);
    }
    videoPlaceholder.classList.add("hidden");
    ytIframe.classList.remove("hidden");
  }

  function sendYouTubeCommand(func, args = []) {
    if (!ytIframe || !ytIframe.contentWindow || ytIframe.classList.contains("hidden")) {
      return;
    }
    ytIframe.contentWindow.postMessage(
      JSON.stringify({ event: "command", func, args }),
      "*"
    );
  }

  // ---------------------------------------------------------------------------
  // Web Audio API (Smooth 24kHz 16-bit Signed Little-Endian Mono PCM Queue)
  // ---------------------------------------------------------------------------
  function ensureAudioContext() {
    if (!audioCtx) {
      const AudioContextCtor = window.AudioContext || window.webkitAudioContext;
      try {
        audioCtx = new AudioContextCtor({ sampleRate: GEMINI_OUTPUT_SAMPLE_RATE });
      } catch {
        audioCtx = new AudioContextCtor();
      }

      gainNode = audioCtx.createGain();
      gainNode.gain.value = Number(volumeSlider.value) / 100;

      analyserNode = audioCtx.createAnalyser();
      analyserNode.fftSize = 64;
      analyserNode.smoothingTimeConstant = 0.72;

      gainNode.connect(analyserNode);
      analyserNode.connect(audioCtx.destination);
    }

    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
    startAudioMeterLoop();
  }

  function enqueuePcm24kChunk(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength === 0) return;
    ensureAudioContext();

    let incoming = new Uint8Array(arrayBuffer);

    // Re-attach any leftover byte so 16-bit sample boundaries stay strictly aligned
    if (pcmCarryByte !== null) {
      const merged = new Uint8Array(incoming.byteLength + 1);
      merged[0] = pcmCarryByte;
      merged.set(incoming, 1);
      incoming = merged;
      pcmCarryByte = null;
    }

    if (incoming.byteLength < 2) {
      if (incoming.byteLength === 1) {
        pcmCarryByte = incoming[0];
      }
      return;
    }

    if (incoming.byteLength % 2 === 1) {
      pcmCarryByte = incoming[incoming.byteLength - 1];
      incoming = incoming.subarray(0, incoming.byteLength - 1);
    }

    const sampleCount = incoming.byteLength / 2;
    const view = new DataView(
      incoming.buffer,
      incoming.byteOffset,
      incoming.byteLength
    );
    const floatSamples = new Float32Array(sampleCount);

    for (let i = 0; i < sampleCount; i++) {
      // Little-endian signed 16-bit PCM -> normalized [-1.0, 1.0] float32
      floatSamples[i] = view.getInt16(i * 2, true) / 32768.0;
    }

    const audioBuffer = audioCtx.createBuffer(
      1,
      sampleCount,
      GEMINI_OUTPUT_SAMPLE_RATE
    );
    audioBuffer.getChannelData(0).set(floatSamples);

    const source = audioCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(gainNode);

    const now = audioCtx.currentTime;
    if (nextPlayTime < now) {
      nextPlayTime = now + INITIAL_JITTER_BUFFER_SEC;
    }

    source.start(nextPlayTime);
    nextPlayTime += audioBuffer.duration;

    activeSources.add(source);
    source.onended = () => {
      activeSources.delete(source);
    };
  }

  function flushAudioQueue() {
    pcmCarryByte = null;
    nextPlayTime = 0;

    for (const source of activeSources) {
      try {
        source.onended = null;
        source.stop();
        source.disconnect();
      } catch {
        // Ignore already stopped buffer nodes
      }
    }
    activeSources.clear();
  }

  function startAudioMeterLoop() {
    if (meterRafId !== null) return;
    const freqData = new Uint8Array(16);

    const tick = () => {
      if (!analyserNode || activeSources.size === 0) {
        audioMeter.classList.remove("active");
        for (const bar of meterBars) {
          bar.style.height = "4px";
        }
      } else {
        analyserNode.getByteFrequencyData(freqData);
        audioMeter.classList.add("active");
        for (let i = 0; i < meterBars.length; i++) {
          const val = freqData[i + 1] || 0;
          const heightPx = Math.max(4, Math.min(18, Math.round((val / 255) * 18)));
          meterBars[i].style.height = `${heightPx}px`;
        }
      }
      meterRafId = window.requestAnimationFrame(tick);
    };

    meterRafId = window.requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------------------
  // Dynamic WebSocket Connection (wss:// on HTTPS, ws:// on HTTP)
  // ---------------------------------------------------------------------------
  function buildWebSocketUrl() {
    const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${wsProtocol}//${window.location.host}/ws/translate`;
  }

  function connectWebSocket() {
    if (
      ws &&
      (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }

    window.clearTimeout(reconnectTimer);
    const wsUrl = buildWebSocketUrl();
    ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";

    ws.addEventListener("open", () => {
      startHeartbeat();
      if (pendingStartUrl) {
        const urlToStart = pendingStartUrl;
        pendingStartUrl = null;
        ws.send(JSON.stringify({ action: "start", url: urlToStart }));
      }
    });

    ws.addEventListener("message", (event) => {
      if (event.data instanceof ArrayBuffer) {
        if (isTranslating) {
          enqueuePcm24kChunk(event.data);
        }
        return;
      }

      if (typeof event.data === "string") {
        try {
          const payload = JSON.parse(event.data);
          handleServerControlMessage(payload);
        } catch (err) {
          console.error("Invalid JSON frame from server:", err);
        }
      }
    });

    ws.addEventListener("close", () => {
      stopHeartbeat();
      if (isTranslating) {
        isTranslating = false;
        flushAudioQueue();
        syncButtonStates();
        updateStatusUI("error", "Disconnected", "Connection interrupted. Reconnecting...");
      } else {
        updateStatusUI("connecting-ws", "Reconnecting", "Reconnecting to server...");
      }
      reconnectTimer = window.setTimeout(connectWebSocket, 2200);
    });

    ws.addEventListener("error", () => {
      // Handled via close listener for automatic retry
    });
  }

  function startHeartbeat() {
    stopHeartbeat();
    wsHeartbeatTimer = window.setInterval(() => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ action: "ping" }));
      }
    }, WS_HEARTBEAT_MS);
  }

  function stopHeartbeat() {
    if (wsHeartbeatTimer !== null) {
      window.clearInterval(wsHeartbeatTimer);
      wsHeartbeatTimer = null;
    }
  }

  function handleServerControlMessage(payload) {
    if (payload.type === "pong") return;

    if (payload.type === "transcript" && payload.text) {
      transcriptBuffer = (transcriptBuffer + " " + payload.text).trim();
      if (transcriptBuffer.length > 320) {
        transcriptBuffer = "…" + transcriptBuffer.slice(-300);
      }
      transcriptText.textContent = transcriptBuffer;
      transcriptCard.classList.remove("hidden");
      return;
    }

    if (payload.type !== "status") return;

    const state = payload.state || "ready";
    const message = payload.message || "";

    if (payload.title) {
      videoTitleEl.textContent = payload.title;
      videoTitleEl.classList.remove("hidden");
    }

    if (payload.model) {
      modelTag.textContent = `${payload.model} • 24 kHz`;
    }

    switch (state) {
      case "ready":
        if (!isTranslating) {
          updateStatusUI("ready", "Ready", message);
        }
        break;

      case "extracting":
        isTranslating = true;
        syncButtonStates();
        updateStatusUI("extracting", "Extracting", message);
        break;

      case "connecting":
        isTranslating = true;
        syncButtonStates();
        updateStatusUI("connecting", "Connecting AI", message);
        break;

      case "streaming":
        isTranslating = true;
        syncButtonStates();
        updateStatusUI("streaming", "Live Sinhala", message);
        if (payload.video_id) {
          loadMutedYouTubeEmbed(
            payload.video_id,
            Number(payload.start_seconds || 0),
            true
          );
          // Belt-and-suspenders: keep original YouTube audio muted
          window.setTimeout(() => {
            sendYouTubeCommand("mute");
            sendYouTubeCommand("playVideo");
          }, 400);
        }
        break;

      case "stopped":
        isTranslating = false;
        flushAudioQueue();
        sendYouTubeCommand("pauseVideo");
        syncButtonStates();
        updateStatusUI("stopped", "Stopped", message || "Translation stopped.");
        break;

      case "ended":
        isTranslating = false;
        syncButtonStates();
        updateStatusUI("ended", "Finished", message || "Video translation completed.");
        break;

      case "error":
        isTranslating = false;
        flushAudioQueue();
        sendYouTubeCommand("pauseVideo");
        syncButtonStates();
        updateStatusUI("error", "Error", message || "Unable to translate this stream.");
        break;

      default:
        updateStatusUI(state, state, message);
    }
  }

  // ---------------------------------------------------------------------------
  // UI Actions & Event Listeners
  // ---------------------------------------------------------------------------
  function updateStatusUI(state, badgeLabel, detailText) {
    statusPill.dataset.state = state;
    statusBadgeText.textContent = badgeLabel;
    statusMessage.textContent = detailText;
  }

  function syncButtonStates() {
    startBtn.disabled = isTranslating;
    stopBtn.disabled = !isTranslating;
    urlInput.disabled = isTranslating;
  }

  function startTranslation() {
    const rawUrl = urlInput.value.trim();
    const parsed = parseYouTubeVideo(rawUrl);
    if (!parsed) {
      updateStatusUI(
        "error",
        "Invalid URL",
        "Please enter a valid YouTube link (e.g. youtu.be/... or youtube.com/watch?v=...)."
      );
      urlInput.focus();
      return;
    }

    // Unlock Web Audio playback inside user tap gesture (required on mobile browsers)
    ensureAudioContext();
    flushAudioQueue();

    transcriptBuffer = "";
    transcriptText.textContent = "";
    transcriptCard.classList.add("hidden");
    videoTitleEl.classList.add("hidden");

    // Preload muted player preview without autoplay until live stream starts
    if (activeVideoId !== parsed.videoId) {
      loadMutedYouTubeEmbed(parsed.videoId, parsed.startSeconds, false);
    }

    isTranslating = true;
    syncButtonStates();
    updateStatusUI("extracting", "Starting", "Preparing YouTube audio stream...");

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "start", url: rawUrl }));
    } else {
      pendingStartUrl = rawUrl;
      connectWebSocket();
    }
  }

  function stopTranslation() {
    pendingStartUrl = null;
    isTranslating = false;
    flushAudioQueue();
    sendYouTubeCommand("pauseVideo");
    syncButtonStates();
    updateStatusUI("stopped", "Stopped", "Translation stopped.");

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "stop" }));
    }
  }

  startBtn.addEventListener("click", startTranslation);
  stopBtn.addEventListener("click", stopTranslation);

  urlInput.addEventListener("input", () => {
    clearUrlBtn.classList.toggle("hidden", urlInput.value.trim().length === 0);
  });

  urlInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !isTranslating) {
      event.preventDefault();
      startTranslation();
    }
  });

  clearUrlBtn.addEventListener("click", () => {
    if (isTranslating) return;
    urlInput.value = "";
    clearUrlBtn.classList.add("hidden");
    urlInput.focus();
  });

  volumeSlider.addEventListener("input", () => {
    const pct = Number(volumeSlider.value);
    volumeValue.textContent = `${pct}%`;
    if (gainNode && audioCtx) {
      gainNode.gain.setTargetAtTime(pct / 100, audioCtx.currentTime, 0.02);
    }
  });

  // ---------------------------------------------------------------------------
  // PWA Service Worker & Android "Add to Home Screen" Install Prompt
  // ---------------------------------------------------------------------------
  let deferredInstallPrompt = null;

  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    deferredInstallPrompt = event;
    installBtn.classList.remove("hidden");
  });

  installBtn.addEventListener("click", async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    await deferredInstallPrompt.userChoice;
    deferredInstallPrompt = null;
    installBtn.classList.add("hidden");
  });

  window.addEventListener("appinstalled", () => {
    deferredInstallPrompt = null;
    installBtn.classList.add("hidden");
  });

  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch((err) => {
        console.warn("Service worker registration skipped:", err);
      });
    });
  }

  // Boot initial WebSocket connection
  connectWebSocket();
})();
