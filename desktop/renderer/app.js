(() => {
  "use strict";

  const API_BASE = (window.carbonAPI && window.carbonAPI.getBackendUrl()) || "http://127.0.0.1:18940";

  const state = {
    presets: [],
    config: {},
    defaultConfig: {},
    session: null,
    listenMode: "original", // "original" | "processed"
    viewMode: "dual",       // "dual" | "wave" | "spec"
    showGhostDiff: true,    // Draws translucent original noise/breath outline behind cleaned waveform!
    zoom: 1.0,
    viewStartSec: 0.0,
    selection: null,        // { start: number, end: number } | null
    isLooping: false,
    // WebAudio playback
    audioCtx: null,
    origBuffer: null,
    procBuffer: null,
    isPlaying: false,
    playStartCtxTime: 0,
    playOffsetSec: 0,
    currentSec: 0,
    origSource: null,
    procSource: null,
    origGain: null,
    procGain: null,
    analyserL: null,
    analyserR: null,
    // Spectrogram images
    origSpecImg: null,
    procSpecImg: null,
    // Batch
    batchFiles: [],
    batchOutputDir: "",
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, isError = false) {
    const box = $("toastContainer");
    const el = document.createElement("div");
    el.className = "toast" + (isError ? " error" : "");
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 250);
    }, 3800);
  }

  function formatTime(sec, showHundredths = true) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const mins = Math.floor(sec / 60);
    const rem = sec - mins * 60;
    const whole = Math.floor(rem);
    const hund = Math.floor((rem - whole) * 100);
    const mm = String(mins).padStart(2, "0");
    const ss = String(whole).padStart(2, "0");
    if (!showHundredths) return `${mm}:${ss}`;
    return `${mm}:${ss}.${String(hund).padStart(2, "0")}`;
  }

  function setBusy(busy, title = "Yapay Zeka Sesi Temizliyor...", sub = "", pct = null) {
    const ov = $("processingOverlay");
    if (busy) {
      $("processingTitle").textContent = title;
      $("processingSub").textContent = sub || "Ses işleniyor...";
      if (pct !== null) {
        $("progressBarWrap").style.display = "block";
        $("progressBarFill").style.width = `${Math.max(2, Math.min(100, pct))}%`;
        $("processingPctText").style.display = "inline";
        $("processingPctText").textContent = `${Math.round(pct)}%`;
      } else {
        $("progressBarWrap").style.display = "none";
        $("processingPctText").style.display = "none";
      }
      ov.style.display = "flex";
    } else {
      ov.style.display = "none";
    }
  }

  // ==================== WINDOW CONTROLS ====================
  if (window.carbonAPI) {
    $("btnMin").onclick = () => window.carbonAPI.minimizeWindow();
    $("btnMax").onclick = () => window.carbonAPI.maximizeWindow();
    $("btnClose").onclick = () => window.carbonAPI.closeWindow();
  } else {
    $("winControls").style.display = "none";
  }

  // ==================== WORKSPACE & FX TABS ====================
  document.querySelectorAll(".ws-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".ws-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      $("viewEditor").style.display = tab === "editor" ? "grid" : "none";
      $("editorToolbar").style.display = tab === "editor" ? "flex" : "none";
      $("viewBatch").style.display = tab === "batch" ? "block" : "none";
      if (tab === "editor") requestAnimationFrame(drawTimeline);
    });
  });

  document.querySelectorAll(".fx-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".fx-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.fxtab;
      $("fxPaneClean").classList.toggle("active", target === "clean");
      $("fxPaneEq").classList.toggle("active", target === "eq");
      $("fxPaneFx").classList.toggle("active", target === "fx");
    });
  });

  document.querySelectorAll(".vmode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".vmode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewMode = btn.dataset.vmode;
      drawTimeline();
    });
  });

  $("btnGhostDiff").addEventListener("click", () => {
    state.showGhostDiff = !state.showGhostDiff;
    $("btnGhostDiff").classList.toggle("active-pill", state.showGhostDiff);
    drawTimeline();
  });

  // ==================== SLIDER & CONFIG BINDINGS ====================
  const SLIDER_DEFS = [
    { key: "ai_isolation", fmt: (v) => `${Math.round(v)}%` },
    { key: "vad_gate_strength", fmt: (v) => `${Math.round(v)}%` },
    { key: "breath_reduction", fmt: (v) => `${Math.round(v)}%` },
    { key: "declick_strength", fmt: (v) => `${Math.round(v)}%` },
    { key: "dereverb_strength", fmt: (v) => `${Math.round(v)}%` },
    { key: "spectral_denoise", fmt: (v) => `${Math.round(v)}%` },
    { key: "deesser", fmt: (v) => `${Math.round(v)}%` },
    { key: "vocal_rider", fmt: (v) => `${Math.round(v)}%` },
    { key: "low_cut_hz", fmt: (v) => `${Math.round(v)} Hz` },
    { key: "eq_warmth_db", fmt: (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} dB` },
    { key: "eq_mud_cut_db", fmt: (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} dB` },
    { key: "eq_presence_db", fmt: (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} dB` },
    { key: "eq_air_db", fmt: (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} dB` },
    { key: "compressor_amount", fmt: (v) => `${Math.round(v)}%` },
    { key: "reverb_mix", fmt: (v) => `${Math.round(v)}%` },
    { key: "reverb_room", fmt: (v) => `${Math.round(v)}%` },
    { key: "reverb_damping", fmt: (v) => `${Math.round(v)}%` },
    { key: "echo_mix", fmt: (v) => `${Math.round(v)}%` },
    { key: "echo_ms", fmt: (v) => `${Math.round(v)} ms` },
    { key: "echo_feedback", fmt: (v) => `${Math.round(v)}%` },
    { key: "chorus_mix", fmt: (v) => `${Math.round(v)}%` },
    { key: "pitch_semitones", fmt: (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(1)} st` },
  ];

  function syncControlsFromConfig(cfg) {
    SLIDER_DEFS.forEach(({ key, fmt }) => {
      const el = $(`ctrl_${key}`);
      const valEl = $(`val_${key}`);
      if (el && cfg[key] !== undefined) {
        el.value = cfg[key];
        if (valEl) valEl.textContent = fmt(Number(cfg[key]));
      }
    });
    if ($("ctrl_ai_post_filter")) {
      $("ctrl_ai_post_filter").checked = Boolean(cfg.ai_post_filter);
    }
    if ($("ctrl_dehum_mode") && cfg.dehum_mode) {
      $("ctrl_dehum_mode").value = cfg.dehum_mode;
    }
    if ($("ctrl_target_lufs") && cfg.target_lufs !== undefined) {
      $("ctrl_target_lufs").value = String(Math.round(Number(cfg.target_lufs || 0)));
    }
  }

  function bindControlEvents() {
    SLIDER_DEFS.forEach(({ key, fmt }) => {
      const el = $(`ctrl_${key}`);
      const valEl = $(`val_${key}`);
      if (!el) return;
      el.addEventListener("input", () => {
        const num = Number(el.value);
        state.config[key] = num;
        if (valEl) valEl.textContent = fmt(num);
      });
    });
    $("ctrl_ai_post_filter").addEventListener("change", (e) => {
      state.config.ai_post_filter = e.target.checked;
    });
    $("ctrl_dehum_mode").addEventListener("change", (e) => {
      state.config.dehum_mode = e.target.value;
    });
    $("ctrl_target_lufs").addEventListener("change", (e) => {
      state.config.target_lufs = Number(e.target.value);
    });
  }

  function renderPresets() {
    const list = $("presetList");
    const batchSel = $("batchPresetSelect");
    list.innerHTML = "";
    batchSel.innerHTML = "";

    state.presets.forEach((p) => {
      const card = document.createElement("div");
      card.className = "preset-card" + (state.config.preset_id === p.id ? " active" : "");

      const topRow = document.createElement("div");
      topRow.className = "preset-top";

      const nameSpan = document.createElement("span");
      nameSpan.className = "preset-name";
      nameSpan.textContent = p.name;

      const rightWrap = document.createElement("div");
      rightWrap.style.display = "flex";
      rightWrap.style.alignItems = "center";

      const badgeSpan = document.createElement("span");
      badgeSpan.className = "preset-badge";
      badgeSpan.textContent = p.badge;
      rightWrap.appendChild(badgeSpan);

      if (p.is_custom) {
        const delBtn = document.createElement("button");
        delBtn.className = "preset-del-btn";
        delBtn.title = "Özel profili sil";
        delBtn.textContent = "✕";
        delBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          try {
            const res = await fetch(`${API_BASE}/api/presets/custom/${p.id}`, { method: "DELETE" });
            if (res.ok) {
              const d = await res.json();
              state.presets = d.presets;
              if (state.config.preset_id === p.id && state.presets.length > 0) {
                state.config = { ...state.presets[0].config };
                syncControlsFromConfig(state.config);
              }
              renderPresets();
              showToast(`"${p.name}" profili silindi.`);
            }
          } catch (err) {
            showToast(err.message, true);
          }
        });
        rightWrap.appendChild(delBtn);
      }

      topRow.appendChild(nameSpan);
      topRow.appendChild(rightWrap);

      const descDiv = document.createElement("div");
      descDiv.className = "preset-desc";
      descDiv.textContent = p.description;

      card.appendChild(topRow);
      card.appendChild(descDiv);

      card.addEventListener("click", () => {
        state.config = { ...p.config };
        syncControlsFromConfig(state.config);
        $("activePresetSubtext").textContent = `${p.name} profili ile`;
        renderPresets();
        if (state.session) {
          runCleanProcess(false);
        }
      });
      list.appendChild(card);

      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.badge})`;
      batchSel.appendChild(opt);
    });
  }

  // ==================== CUSTOM PRESET MODAL ====================
  $("btnOpenSavePreset").onclick = () => {
    $("customPresetNameInput").value = "";
    $("customPresetDescInput").value = "";
    $("savePresetModal").style.display = "flex";
    setTimeout(() => $("customPresetNameInput").focus(), 40);
  };
  $("btnCloseSavePreset").onclick = () => ($("savePresetModal").style.display = "none");
  $("btnCancelSavePreset").onclick = () => ($("savePresetModal").style.display = "none");

  $("btnConfirmSavePreset").onclick = async () => {
    const name = $("customPresetNameInput").value.trim();
    const desc = $("customPresetDescInput").value.trim();
    if (!name) {
      showToast("Lütfen profil için bir isim girin.", true);
      return;
    }
    try {
      const res = await fetch(`${API_BASE}/api/presets/custom`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          description: desc || "Kayıtlı özel stüdyo ses temizleme ve efekt profiliniz.",
          config: state.config,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Profil kaydedilemedi.");
      }
      const data = await res.json();
      state.presets = data.presets;
      state.config = { ...data.preset.config };
      $("activePresetSubtext").textContent = `${data.preset.name} profili ile`;
      renderPresets();
      $("savePresetModal").style.display = "none";
      showToast(`💾 "${data.preset.name}" özel profili kaydedildi!`);
    } catch (err) {
      showToast(err.message, true);
    }
  };

  // ==================== WEBAUDIO ZERO-LATENCY DUAL ENGINE ====================
  function ensureAudioContext() {
    if (!state.audioCtx) {
      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AudioContextCls({ sampleRate: 48000 });
    }
    if (state.audioCtx.state === "suspended") {
      state.audioCtx.resume();
    }
    return state.audioCtx;
  }

  async function fetchAndDecodeBuffer(urlPath) {
    const ctx = ensureAudioContext();
    const res = await fetch(`${API_BASE}${urlPath}`);
    const arr = await res.arrayBuffer();
    return await ctx.decodeAudioData(arr);
  }

  function loadImageAsync(urlPath) {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = `${API_BASE}${urlPath}`;
    });
  }

  function stopPlayback(resetOffset = false) {
    if (state.origSource) {
      try { state.origSource.stop(); } catch (_) {}
      state.origSource.disconnect();
      state.origSource = null;
    }
    if (state.procSource) {
      try { state.procSource.stop(); } catch (_) {}
      state.procSource.disconnect();
      state.procSource = null;
    }
    if (state.isPlaying && state.audioCtx) {
      const elapsed = state.audioCtx.currentTime - state.playStartCtxTime;
      state.currentSec = Math.min(getDuration(), state.playOffsetSec + elapsed);
    }
    state.isPlaying = false;
    if (resetOffset) {
      state.currentSec = state.selection ? state.selection.start : 0;
    }
    $("iconPlay").style.display = "block";
    $("iconPause").style.display = "none";
    $("vuFillL").style.width = "0%";
    $("vuFillR").style.width = "0%";
    updateTimecodeUI();
    drawTimeline();
  }

  function getDuration() {
    if (state.origBuffer) return state.origBuffer.duration;
    if (state.session) return state.session.original.metrics.duration_sec;
    return 0;
  }

  function startPlayback(fromSec = null) {
    if (!state.origBuffer) return;
    const ctx = ensureAudioContext();
    stopPlayback(false);

    const dur = getDuration();
    let offset = fromSec !== null ? fromSec : state.currentSec;
    if (state.selection && (offset < state.selection.start || offset >= state.selection.end - 0.02)) {
      offset = state.selection.start;
    }
    if (offset >= dur - 0.02) offset = 0;

    const masterSplitter = ctx.createChannelSplitter(2);
    state.analyserL = ctx.createAnalyser();
    state.analyserR = ctx.createAnalyser();
    state.analyserL.fftSize = 1024;
    state.analyserR.fftSize = 1024;

    const bus = ctx.createGain();
    bus.connect(ctx.destination);
    bus.connect(masterSplitter);
    masterSplitter.connect(state.analyserL, 0);
    masterSplitter.connect(state.analyserR, 1);

    state.origGain = ctx.createGain();
    state.procGain = ctx.createGain();
    const useProc = state.listenMode === "processed" && state.procBuffer;
    state.origGain.gain.value = useProc ? 0.0 : 1.0;
    state.procGain.gain.value = useProc ? 1.0 : 0.0;

    state.origGain.connect(bus);
    state.procGain.connect(bus);

    const origSrc = ctx.createBufferSource();
    origSrc.buffer = state.origBuffer;
    origSrc.connect(state.origGain);

    let procSrc = null;
    if (state.procBuffer) {
      procSrc = ctx.createBufferSource();
      procSrc.buffer = state.procBuffer;
      procSrc.connect(state.procGain);
    }

    if (state.isLooping && state.selection && state.selection.end - state.selection.start > 0.05) {
      origSrc.loop = true;
      origSrc.loopStart = state.selection.start;
      origSrc.loopEnd = state.selection.end;
      if (procSrc) {
        procSrc.loop = true;
        procSrc.loopStart = state.selection.start;
        procSrc.loopEnd = state.selection.end;
      }
    }

    const playDur =
      !state.isLooping && state.selection && state.selection.end > offset + 0.03
        ? state.selection.end - offset
        : undefined;

    state.playOffsetSec = offset;
    state.playStartCtxTime = ctx.currentTime;
    state.isPlaying = true;
    state.origSource = origSrc;
    state.procSource = procSrc;

    origSrc.start(0, offset, playDur);
    if (procSrc) procSrc.start(0, offset, playDur);

    origSrc.onended = () => {
      if (state.origSource === origSrc && state.isPlaying) {
        state.isPlaying = false;
        state.currentSec = state.selection ? state.selection.start : 0;
        $("iconPlay").style.display = "block";
        $("iconPause").style.display = "none";
        $("vuFillL").style.width = "0%";
        $("vuFillR").style.width = "0%";
        updateTimecodeUI();
        drawTimeline();
      }
    };

    $("iconPlay").style.display = "none";
    $("iconPause").style.display = "block";
    requestAnimationFrame(playbackLoop);
  }

  function setListenMode(mode) {
    if (mode === "processed" && (!state.session || !state.session.has_processed)) return;
    state.listenMode = mode;

    $("btnListenOriginal").classList.toggle("active", mode === "original");
    $("btnListenProcessed").classList.toggle("active", mode === "processed");

    const badge = $("activeLayerBadge");
    if (mode === "processed") {
      badge.textContent = "✨ AI TEMİZLENMİŞ STÜDYO SESİ";
      badge.className = "mode-indicator proc";
    } else {
      badge.textContent = "ORİJİNAL HAM SES";
      badge.className = "mode-indicator orig";
    }

    if (state.isPlaying && state.audioCtx && state.origGain && state.procGain) {
      const now = state.audioCtx.currentTime;
      const useProc = mode === "processed" && state.procBuffer;
      state.origGain.gain.setTargetAtTime(useProc ? 0.0 : 1.0, now, 0.014);
      state.procGain.gain.setTargetAtTime(useProc ? 1.0 : 0.0, now, 0.014);
    }

    updateMetricsBar();
    drawTimeline();
  }

  function computeAnalyserDbPercent(analyser) {
    if (!analyser) return 0;
    const buf = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(buf);
    let sum = 0;
    for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
    const rms = Math.sqrt(sum / buf.length);
    if (rms < 1e-5) return 0;
    const db = 20 * Math.log10(rms);
    return Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
  }

  function playbackLoop() {
    if (!state.isPlaying || !state.audioCtx) return;
    const dur = getDuration();
    const elapsed = state.audioCtx.currentTime - state.playStartCtxTime;

    if (state.isLooping && state.selection && state.selection.end > state.selection.start) {
      const loopLen = state.selection.end - state.selection.start;
      state.currentSec =
        state.selection.start +
        (((state.playOffsetSec - state.selection.start + elapsed) % loopLen) + loopLen) % loopLen;
    } else {
      state.currentSec = Math.min(dur, state.playOffsetSec + elapsed);
    }

    const visDur = dur / state.zoom;
    if (state.currentSec > state.viewStartSec + visDur * 0.96) {
      state.viewStartSec = Math.min(Math.max(0, dur - visDur), state.currentSec - visDur * 0.15);
    }

    const pL = computeAnalyserDbPercent(state.analyserL);
    const pR = computeAnalyserDbPercent(state.analyserR);
    $("vuFillL").style.width = `${pL.toFixed(1)}%`;
    $("vuFillR").style.width = `${(pR > 1 ? pR : pL).toFixed(1)}%`;

    updateTimecodeUI();
    drawTimeline();
    requestAnimationFrame(playbackLoop);
  }

  function updateTimecodeUI() {
    $("currentTimeText").textContent = formatTime(state.currentSec);
    $("totalTimeText").textContent = formatTime(getDuration());
  }

  // ==================== SESSION HYDRATION & LIVE-PROGRESS PROCESSING ====================
  async function hydrateSession(sessData, switchToProcessed = false) {
    stopPlayback(false);
    state.session = sessData;

    $("emptyOverlay").style.display = "none";
    $("trackHeader").style.display = "flex";
    $("trackFilename").textContent = sessData.filename;
    $("trackVideoBadge").style.display = sessData.has_video ? "inline-block" : "none";

    $("btnOneClickClean").disabled = false;
    $("btnApplyCustomFx").disabled = false;
    $("btnExport").disabled = false;
    $("btnAutoSilence").disabled = false;
    $("btnFadeIn").disabled = false;
    $("btnFadeOut").disabled = false;
    $("btnUndo").disabled = !sessData.can_undo;
    $("btnRedo").disabled = !sessData.can_redo;
    $("btnListenProcessed").disabled = !sessData.has_processed;

    const vidOpt = $("optExportVideo");
    vidOpt.disabled = !sessData.can_export_video;
    if (sessData.can_export_video && $("exportFormatSelect").value === "wav" && sessData.has_video) {
      $("exportFormatSelect").value = "mp4";
    } else if (!sessData.can_export_video && $("exportFormatSelect").value === "mp4") {
      $("exportFormatSelect").value = "wav";
    }

    const jobs = [
      fetchAndDecodeBuffer(sessData.original.audio_url).then((b) => (state.origBuffer = b)),
      loadImageAsync(sessData.original.spectrogram_url).then((img) => (state.origSpecImg = img)),
    ];
    if (sessData.has_processed && sessData.processed) {
      jobs.push(
        fetchAndDecodeBuffer(sessData.processed.audio_url).then((b) => (state.procBuffer = b)),
        loadImageAsync(sessData.processed.spectrogram_url).then((img) => (state.procSpecImg = img))
      );
    } else {
      state.procBuffer = null;
      state.procSpecImg = null;
    }

    await Promise.all(jobs);

    const dur = getDuration();
    if (state.currentSec > dur) state.currentSec = 0;
    if (state.selection && state.selection.end > dur) state.selection = null;
    updateSelectionUI();

    if (switchToProcessed && sessData.has_processed) {
      setListenMode("processed");
    } else if (!sessData.has_processed) {
      setListenMode("original");
    } else {
      setListenMode(state.listenMode);
    }

    if (sessData.elapsed_ms != null) {
      const sec = Math.max(0.05, sessData.elapsed_ms / 1000);
      const ratio = (dur / sec).toFixed(1);
      $("metricSpeed").textContent = sessData.cache_hit
        ? `⚡ ${sec.toFixed(2)} sn (Önbellek)`
        : `${sec.toFixed(2)} sn (${ratio}x hız)`;
    } else {
      $("metricSpeed").textContent = "Hazır (48 kHz)";
    }

    if (sessData.note) showToast(sessData.note);

    updateMetricsBar();
    updateTimecodeUI();
    drawTimeline();
  }

  function updateMetricsBar() {
    if (!state.session) return;
    const origM = state.session.original.metrics;
    const procM = state.session.processed ? state.session.processed.metrics : null;

    $("metricNoiseOrig").textContent = `${origM.noise_floor_dbfs} dB`;
    $("metricLufsOrig").textContent = `${origM.lufs} LUFS`;

    if (procM) {
      $("metricNoiseArrow").style.display = "inline";
      $("metricNoiseProc").style.display = "inline";
      $("metricNoiseProc").textContent = `${procM.noise_floor_dbfs} dB`;

      const delta = (origM.noise_floor_dbfs - procM.noise_floor_dbfs).toFixed(1);
      if (Number(delta) > 0.5) {
        $("metricNoiseDelta").style.display = "inline";
        $("metricNoiseDelta").textContent = `-${delta} dB Temiz`;
      } else {
        $("metricNoiseDelta").style.display = "none";
      }

      $("metricLufsArrow").style.display = "inline";
      $("metricLufsProc").style.display = "inline";
      $("metricLufsProc").textContent = `${procM.lufs} LUFS`;

      const activeM = state.listenMode === "processed" ? procM : origM;
      $("metricPeak").textContent = `${activeM.peak_dbfs} dBFS`;
    } else {
      $("metricNoiseArrow").style.display = "none";
      $("metricNoiseProc").style.display = "none";
      $("metricNoiseDelta").style.display = "none";
      $("metricLufsArrow").style.display = "none";
      $("metricLufsProc").style.display = "none";
      $("metricPeak").textContent = `${origM.peak_dbfs} dBFS`;
    }
  }

  async function runCleanProcess(onlySelection = false) {
    if (!state.session) return;
    const hasSel =
      state.selection && Math.abs(state.selection.end - state.selection.start) >= 0.08;
    if (onlySelection && !hasSel) {
      showToast("Lütfen önce dalga formu üzerinde bir aralık seçin.", true);
      return;
    }

    const wasPlaying = state.isPlaying;
    const resumeTime = state.currentSec;
    stopPlayback(false);

    const title = onlySelection
      ? "Seçili Bölgeye AI / Efekt Uygulanıyor..."
      : "Yapay Zeka Sesi Temizliyor & Dengeliyor...";
    setBusy(true, title, "İşlem başlatılıyor...", 3);

    try {
      const payload = {
        config: state.config,
        start_sec: onlySelection ? state.selection.start : null,
        end_sec: onlySelection ? state.selection.end : null,
      };
      const startRes = await fetch(`${API_BASE}/api/session/${state.session.session_id}/process-async`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!startRes.ok) {
        const err = await startRes.json().catch(() => ({}));
        throw new Error(err.detail || "İşlem başlatılamadı.");
      }
      const { job_id } = await startRes.json();

      // Poll live progress smoothly until completion
      let finalData = null;
      while (true) {
        await new Promise((r) => setTimeout(r, 170));
        const stRes = await fetch(`${API_BASE}/api/process-job/${job_id}`);
        if (!stRes.ok) throw new Error("İşlem durumu okunamadı.");
        const job = await stRes.json();

        setBusy(true, title, job.stage_text, job.progress_pct);

        if (job.status === "done") {
          finalData = job.result;
          break;
        }
        if (job.status === "error") {
          throw new Error(job.error || "İşlem sırasında hata oluştu.");
        }
      }

      await hydrateSession(finalData, true);
      if (!finalData.note) {
        showToast("✨ Ses stüdyo kalitesinde temizlendi ve dengelendi!");
      }
      if (wasPlaying) {
        startPlayback(resumeTime);
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  // ==================== FILE LOADING & EXPORT ====================
  async function loadMediaFromPath(filePath) {
    setBusy(true, "Medya Dosyası Yükleniyor...", filePath, null);
    try {
      const res = await fetch(`${API_BASE}/api/session/load-path`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_path: filePath }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Dosya açılamadı.");
      }
      const data = await res.json();
      state.zoom = 1.0;
      state.viewStartSec = 0;
      state.selection = null;
      state.currentSec = 0;
      await hydrateSession(data, false);
      if ($("chkAutoCleanOnLoad").checked) {
        await runCleanProcess(false);
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function uploadMediaBlob(fileOrBlob, filename) {
    setBusy(true, "Ses Stüdyoya Aktarılıyor...", filename, null);
    try {
      const fd = new FormData();
      fd.append("file", fileOrBlob, filename);
      const res = await fetch(`${API_BASE}/api/session/upload`, {
        method: "POST",
        body: fd,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Yükleme başarısız.");
      }
      const data = await res.json();
      state.zoom = 1.0;
      state.viewStartSec = 0;
      state.selection = null;
      state.currentSec = 0;
      await hydrateSession(data, false);
      if ($("chkAutoCleanOnLoad").checked) {
        await runCleanProcess(false);
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function triggerOpenFile() {
    if (window.carbonAPI) {
      const paths = await window.carbonAPI.openMediaDialog(false);
      if (paths && paths.length > 0) {
        await loadMediaFromPath(paths[0]);
      }
    } else {
      $("hiddenFileInput").click();
    }
  }

  $("hiddenFileInput").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const nativePath = window.carbonAPI ? window.carbonAPI.getPathForFile(f) : "";
    if (nativePath) {
      await loadMediaFromPath(nativePath);
    } else {
      await uploadMediaBlob(f, f.name);
    }
    e.target.value = "";
  });

  async function triggerExport() {
    if (!state.session) return;
    const fmt = $("exportFormatSelect").value;
    const useProc = state.session.has_processed && state.listenMode === "processed";
    const stem = state.session.filename.replace(/\.[^/.]+$/, "");
    const defaultName = `${stem}_Temiz.${fmt}`;

    if (window.carbonAPI) {
      const savePath = await window.carbonAPI.saveMediaDialog(defaultName, fmt);
      if (!savePath) return;
      setBusy(true, "Dışa Aktarılıyor...", savePath, null);
      try {
        const res = await fetch(`${API_BASE}/api/session/${state.session.session_id}/export-path`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dest_path: savePath,
            format: fmt,
            use_processed: state.session.has_processed ? true : useProc,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Dışa aktarma başarısız.");
        }
        showToast(`✅ Kaydedildi: ${savePath}`);
        window.carbonAPI.showItemInFolder(savePath);
      } catch (err) {
        showToast(err.message, true);
      } finally {
        setBusy(false);
      }
    } else {
      const url = `${API_BASE}/api/session/${state.session.session_id}/download?fmt=${fmt}&use_processed=true`;
      const a = document.createElement("a");
      a.href = url;
      a.download = defaultName;
      a.click();
    }
  }

  const dropZone = $("dropZone");
  window.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  window.addEventListener("dragleave", (e) => {
    if (e.target === dropZone || e.clientX <= 0 || e.clientY <= 0) {
      dropZone.classList.remove("drag-over");
    }
  });
  window.addEventListener("drop", async (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    const nativePath = window.carbonAPI ? window.carbonAPI.getPathForFile(file) : "";
    if (nativePath) {
      await loadMediaFromPath(nativePath);
    } else {
      await uploadMediaBlob(file, file.name);
    }
  });

  // ==================== EDITING OPERATIONS ====================
  async function sendEditAction(action, extra = {}) {
    if (!state.session) return;
    stopPlayback(false);
    setBusy(true, "Ses Düzenleniyor...", "", null);
    try {
      const body = {
        action,
        start_sec: state.selection ? state.selection.start : null,
        end_sec: state.selection ? state.selection.end : null,
        ...extra,
      };
      const res = await fetch(`${API_BASE}/api/session/${state.session.session_id}/edit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Düzenleme yapılamadı.");
      }
      const data = await res.json();
      if (action === "delete" || action === "trim" || action === "auto_silence") {
        if (state.selection) state.currentSec = state.selection.start;
        state.selection = null;
        state.zoom = 1.0;
        state.viewStartSec = 0;
      }
      await hydrateSession(data, state.listenMode === "processed");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      setBusy(false);
    }
  }

  function updateSelectionUI() {
    const hasSel =
      state.selection && Math.abs(state.selection.end - state.selection.start) >= 0.015;
    $("btnDeleteSel").disabled = !hasSel;
    $("btnTrimSel").disabled = !hasSel;
    $("btnSilenceSel").disabled = !hasSel;
    $("btnApplyRegionFx").disabled = !(hasSel && state.session);

    if (hasSel) {
      const len = state.selection.end - state.selection.start;
      $("selectionReadout").textContent = `Seçim: ${formatTime(state.selection.start)} – ${formatTime(
        state.selection.end
      )} (${len.toFixed(2)} sn)`;
    } else {
      $("selectionReadout").textContent = "Seçim yok (Sürükleyerek seçin, kenarlardan ince ayarlayın)";
    }
  }

  // ==================== INTERACTIVE ADOBE AUDITION CANVAS ====================
  const canvas = $("timelineCanvas");
  const ctx2d = canvas.getContext("2d");
  const RULER_H = 26;

  function getViewport() {
    const dur = Math.max(0.01, getDuration());
    const visDur = dur / state.zoom;
    const maxStart = Math.max(0, dur - visDur);
    state.viewStartSec = Math.max(0, Math.min(maxStart, state.viewStartSec));
    return { dur, visDur, startSec: state.viewStartSec, endSec: state.viewStartSec + visDur };
  }

  function updateScrollbarUI() {
    const track = $("timelineScrollTrack");
    const thumb = $("timelineScrollThumb");
    if (!state.session || state.zoom <= 1.01) {
      track.style.display = "none";
      return;
    }
    track.style.display = "block";
    const { dur, visDur, startSec } = getViewport();
    const pctWidth = Math.max(4, (visDur / dur) * 100);
    const pctLeft = (startSec / dur) * 100;
    thumb.style.width = `${pctWidth}%`;
    thumb.style.left = `${pctLeft}%`;
  }

  function drawTimeline() {
    const wrapper = $("timelineWrapper");
    const rect = wrapper.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx2d.fillStyle = "#07090e";
    ctx2d.fillRect(0, 0, w, h);

    if (!state.session) return;

    const { dur, visDur, startSec, endSec } = getViewport();
    updateScrollbarUI();
    $("zoomLevelText").textContent = `${state.zoom.toFixed(1)}x`;

    const isProc = state.listenMode === "processed" && state.session.has_processed && state.session.processed;
    const layer = isProc ? state.session.processed : state.session.original;
    const origPeaks = state.session.original.peaks;
    const specImg = isProc ? state.procSpecImg : state.origSpecImg;

    // 1. Time Ruler
    ctx2d.fillStyle = "#0f131d";
    ctx2d.fillRect(0, 0, w, RULER_H);
    ctx2d.strokeStyle = "#222a3c";
    ctx2d.beginPath();
    ctx2d.moveTo(0, RULER_H);
    ctx2d.lineTo(w, RULER_H);
    ctx2d.stroke();

    const approxStep = visDur / Math.max(4, Math.floor(w / 110));
    const niceSteps = [0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
    const step = niceSteps.find((s) => s >= approxStep) || 300;
    const firstTick = Math.floor(startSec / step) * step;

    ctx2d.fillStyle = "#7d8ba5";
    ctx2d.font = "10.5px Consolas, monospace";
    ctx2d.strokeStyle = "#293349";
    for (let t = firstTick; t <= endSec + step * 0.5; t += step) {
      if (t < startSec) continue;
      const x = ((t - startSec) / visDur) * w;
      ctx2d.beginPath();
      ctx2d.moveTo(x, RULER_H - 7);
      ctx2d.lineTo(x, RULER_H);
      ctx2d.stroke();
      ctx2d.fillText(formatTime(t, step < 1), x + 4, 15);
    }

    const bodyTop = RULER_H;
    const bodyH = h - RULER_H;
    let waveTop = bodyTop;
    let waveH = 0;
    let specTop = bodyTop;
    let specH = 0;

    if (state.viewMode === "dual") {
      waveH = Math.floor(bodyH * 0.52);
      specTop = bodyTop + waveH;
      specH = bodyH - waveH;
    } else if (state.viewMode === "wave") {
      waveH = bodyH;
    } else {
      specH = bodyH;
    }

    // 2. Waveform Pane (with Adobe Audition dB Ruler & Ghost Difference Overlay!)
    if (waveH > 10 && layer.peaks && layer.peaks.mins.length > 0) {
      const midY = waveTop + waveH * 0.5;
      const ampH = waveH * 0.46;

      // dB horizontal reference lines (-6 dB = 0.5, -12 dB = 0.25)
      ctx2d.strokeStyle = "rgba(56, 70, 99, 0.24)";
      ctx2d.setLineDash([3, 4]);
      [0.25, 0.5, 1.0].forEach((f) => {
        ctx2d.beginPath();
        ctx2d.moveTo(0, midY - ampH * f);
        ctx2d.lineTo(w, midY - ampH * f);
        ctx2d.moveTo(0, midY + ampH * f);
        ctx2d.lineTo(w, midY + ampH * f);
        ctx2d.stroke();
      });
      ctx2d.setLineDash([]);

      // Zero center line
      ctx2d.strokeStyle = "rgba(0, 229, 176, 0.18)";
      ctx2d.beginPath();
      ctx2d.moveTo(0, midY);
      ctx2d.lineTo(w, midY);
      ctx2d.stroke();

      // Ghost Original Difference Outline behind Processed Waveform
      if (isProc && state.showGhostDiff && origPeaks && origPeaks.mins.length > 0) {
        const oMins = origPeaks.mins;
        const oMaxs = origPeaks.maxs;
        const oTotal = oMins.length;
        ctx2d.fillStyle = "rgba(245, 158, 11, 0.20)";
        for (let px = 0; px < w - 54; px++) {
          const t0 = startSec + (px / w) * visDur;
          const t1 = startSec + ((px + 1) / w) * visDur;
          const b0 = Math.max(0, Math.floor((t0 / dur) * oTotal));
          const b1 = Math.min(oTotal - 1, Math.max(b0, Math.ceil((t1 / dur) * oTotal)));
          let mn = 1.0, mx = -1.0;
          for (let b = b0; b <= b1; b++) {
            if (oMins[b] < mn) mn = oMins[b];
            if (oMaxs[b] > mx) mx = oMaxs[b];
          }
          const yT = midY - mx * ampH;
          const yB = midY - mn * ampH;
          ctx2d.fillRect(px, yT, 1, Math.max(1, yB - yT));
        }
      }

      const mins = layer.peaks.mins;
      const maxs = layer.peaks.maxs;
      const rmsArr = layer.peaks.rms;
      const totalBuckets = mins.length;

      const peakColor = isProc ? "#00c89a" : "#d98a1b";
      const rmsColor = isProc ? "#3ef7cc" : "#fbbf24";

      for (let px = 0; px < w; px++) {
        const t0 = startSec + (px / w) * visDur;
        const t1 = startSec + ((px + 1) / w) * visDur;
        const b0 = Math.max(0, Math.floor((t0 / dur) * totalBuckets));
        const b1 = Math.min(totalBuckets - 1, Math.max(b0, Math.ceil((t1 / dur) * totalBuckets)));

        let mn = 1.0, mx = -1.0, rm = 0.0;
        for (let b = b0; b <= b1; b++) {
          if (mins[b] < mn) mn = mins[b];
          if (maxs[b] > mx) mx = maxs[b];
          if (rmsArr[b] > rm) rm = rmsArr[b];
        }

        const yTop = midY - mx * ampH;
        const yBot = midY - mn * ampH;
        ctx2d.globalAlpha = 0.76;
        ctx2d.fillStyle = peakColor;
        ctx2d.fillRect(px, yTop, 1, Math.max(1, yBot - yTop));

        const rTop = midY - rm * ampH;
        const rBot = midY + rm * ampH;
        ctx2d.globalAlpha = 0.96;
        ctx2d.fillStyle = rmsColor;
        ctx2d.fillRect(px, rTop, 1, Math.max(1, rBot - rTop));
      }
      ctx2d.globalAlpha = 1.0;

      // Adobe Audition dB Amplitude Scale on right edge
      ctx2d.fillStyle = "rgba(7, 9, 14, 0.68)";
      ctx2d.fillRect(w - 54, waveTop + 3, 50, waveH - 6);
      ctx2d.fillStyle = "#94a3b8";
      ctx2d.font = "9.5px Consolas, monospace";
      const dbMarks = [
        { label: " 0 dB", y: midY - ampH },
        { label: "-6 dB", y: midY - ampH * 0.5 },
        { label: "-∞", y: midY },
        { label: "-6 dB", y: midY + ampH * 0.5 },
        { label: " 0 dB", y: midY + ampH },
      ];
      dbMarks.forEach((dm) => {
        if (dm.y >= waveTop + 10 && dm.y <= waveTop + waveH - 4) {
          ctx2d.fillText(dm.label, w - 47, dm.y + 3);
        }
      });
    }

    if (state.viewMode === "dual") {
      ctx2d.strokeStyle = "#263147";
      ctx2d.beginPath();
      ctx2d.moveTo(0, specTop);
      ctx2d.lineTo(w, specTop);
      ctx2d.stroke();
    }

    // 3. Adobe Audition Magma/Inferno Spectrogram Pane
    if (specH > 10 && specImg) {
      const sx = (startSec / dur) * specImg.width;
      const sw = Math.max(1, (visDur / dur) * specImg.width);
      ctx2d.drawImage(specImg, sx, 0, sw, specImg.height, 0, specTop, w, specH);

      ctx2d.fillStyle = "rgba(7, 9, 14, 0.68)";
      ctx2d.fillRect(w - 54, specTop + 4, 50, specH - 8);
      ctx2d.fillStyle = "#cbd5e1";
      ctx2d.font = "9.5px Consolas, monospace";
      const freqMarks = [
        { label: "16 kHz", pos: 0.08 },
        { label: "8 kHz", pos: 0.28 },
        { label: "3 kHz", pos: 0.52 },
        { label: "800 Hz", pos: 0.76 },
        { label: "100 Hz", pos: 0.94 },
      ];
      freqMarks.forEach((fm) => {
        ctx2d.fillText(fm.label, w - 49, specTop + specH * fm.pos + 3);
      });
    }

    // 4. Selection Highlight + Draggable Edge Handles
    if (state.selection && Math.abs(state.selection.end - state.selection.start) > 0.005) {
      const x0 = ((state.selection.start - startSec) / visDur) * w;
      const x1 = ((state.selection.end - startSec) / visDur) * w;
      const left = Math.max(0, Math.min(x0, x1));
      const right = Math.min(w, Math.max(x0, x1));
      if (right > left) {
        ctx2d.fillStyle = "rgba(56, 189, 248, 0.14)";
        ctx2d.fillRect(left, RULER_H, right - left, bodyH);
        ctx2d.strokeStyle = "#38bdf8";
        ctx2d.lineWidth = 1.6;
        ctx2d.beginPath();
        ctx2d.moveTo(left, RULER_H);
        ctx2d.lineTo(left, h);
        ctx2d.moveTo(right, RULER_H);
        ctx2d.lineTo(right, h);
        ctx2d.stroke();
        ctx2d.lineWidth = 1;

        // Selection grip tabs at top
        ctx2d.fillStyle = "#38bdf8";
        ctx2d.fillRect(left - 3, RULER_H, 6, 14);
        ctx2d.fillRect(right - 3, RULER_H, 6, 14);
      }
    }

    // 5. Playhead Cursor
    if (state.currentSec >= startSec && state.currentSec <= endSec) {
      const px = ((state.currentSec - startSec) / visDur) * w;
      ctx2d.strokeStyle = "#ffffff";
      ctx2d.lineWidth = 1.6;
      ctx2d.beginPath();
      ctx2d.moveTo(px, 0);
      ctx2d.lineTo(px, h);
      ctx2d.stroke();
      ctx2d.lineWidth = 1;

      ctx2d.fillStyle = "#00e5b0";
      ctx2d.beginPath();
      ctx2d.moveTo(px - 6, 0);
      ctx2d.lineTo(px + 6, 0);
      ctx2d.lineTo(px, 9);
      ctx2d.closePath();
      ctx2d.fill();
    }
  }

  // Canvas Mouse Interactions (Seek, Drag-Select, Draggable Edge Handles, Hover Timecode, Wheel Zoom)
  let dragMode = null; // "new" | "resize-start" | "resize-end" | null
  let dragAnchorSec = null;
  let dragStartX = 0;

  function xToSec(clientX) {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const { startSec, visDur } = getViewport();
    return startSec + ratio * visDur;
  }

  function secToCanvasX(sec) {
    const rect = canvas.getBoundingClientRect();
    const { startSec, visDur } = getViewport();
    return ((sec - startSec) / visDur) * rect.width;
  }

  canvas.addEventListener("mousemove", (e) => {
    if (!state.session) return;
    const t = xToSec(e.clientX);
    $("hoverTimeReadout").textContent = `İmleç: ${formatTime(t)}`;

    if (dragMode === null && state.selection) {
      const rect = canvas.getBoundingClientRect();
      const localX = e.clientX - rect.left;
      const sx0 = secToCanvasX(state.selection.start);
      const sx1 = secToCanvasX(state.selection.end);
      if (Math.abs(localX - sx0) <= 7 || Math.abs(localX - sx1) <= 7) {
        canvas.style.cursor = "ew-resize";
      } else {
        canvas.style.cursor = "crosshair";
      }
    }
  });

  canvas.addEventListener("mouseleave", () => {
    $("hoverTimeReadout").textContent = "";
  });

  canvas.addEventListener("mousedown", (e) => {
    if (!state.session || e.button !== 0) return;
    const rect = canvas.getBoundingClientRect();
    const localX = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const t = xToSec(e.clientX);

    if (y <= RULER_H) {
      state.currentSec = t;
      updateTimecodeUI();
      if (state.isPlaying) startPlayback(t);
      else drawTimeline();
      return;
    }

    if (state.selection) {
      const sx0 = secToCanvasX(state.selection.start);
      const sx1 = secToCanvasX(state.selection.end);
      if (Math.abs(localX - sx0) <= 7) {
        dragMode = "resize-start";
        dragAnchorSec = state.selection.end;
        dragStartX = e.clientX;
        return;
      }
      if (Math.abs(localX - sx1) <= 7) {
        dragMode = "resize-end";
        dragAnchorSec = state.selection.start;
        dragStartX = e.clientX;
        return;
      }
    }

    dragMode = "new";
    dragAnchorSec = t;
    dragStartX = e.clientX;
  });

  window.addEventListener("mousemove", (e) => {
    if (dragMode === null || !state.session) return;
    if (dragMode === "resize-start" || dragMode === "resize-end" || Math.abs(e.clientX - dragStartX) > 4) {
      const t = xToSec(e.clientX);
      state.selection = {
        start: Math.min(dragAnchorSec, t),
        end: Math.max(dragAnchorSec, t),
      };
      updateSelectionUI();
      drawTimeline();
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (dragMode === null) return;
    if (dragMode === "new" && Math.abs(e.clientX - dragStartX) <= 4) {
      state.selection = null;
      state.currentSec = dragAnchorSec;
      updateSelectionUI();
      updateTimecodeUI();
      if (state.isPlaying) startPlayback(state.currentSec);
      else drawTimeline();
    } else if (state.selection) {
      state.currentSec = state.selection.start;
      updateTimecodeUI();
      drawTimeline();
    }
    dragMode = null;
    dragAnchorSec = null;
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.session) return;
      e.preventDefault();
      const dur = getDuration();
      if (e.shiftKey) {
        const visDur = dur / state.zoom;
        state.viewStartSec += (e.deltaY > 0 ? 0.12 : -0.12) * visDur;
        drawTimeline();
        return;
      }
      const cursorSec = xToSec(e.clientX);
      const rect = canvas.getBoundingClientRect();
      const cursorRatio = (e.clientX - rect.left) / Math.max(1, rect.width);

      const factor = e.deltaY < 0 ? 1.28 : 1 / 1.28;
      state.zoom = Math.max(1.0, Math.min(60.0, state.zoom * factor));
      const newVisDur = dur / state.zoom;
      state.viewStartSec = Math.max(0, Math.min(dur - newVisDur, cursorSec - cursorRatio * newVisDur));
      drawTimeline();
    },
    { passive: false }
  );

  let scrollDragging = false;
  $("timelineScrollTrack").addEventListener("mousedown", (e) => {
    scrollDragging = true;
    moveScrollFromMouse(e);
  });
  window.addEventListener("mousemove", (e) => {
    if (scrollDragging) moveScrollFromMouse(e);
  });
  window.addEventListener("mouseup", () => {
    scrollDragging = false;
  });
  function moveScrollFromMouse(e) {
    if (!state.session) return;
    const rect = $("timelineScrollTrack").getBoundingClientRect();
    const r = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const dur = getDuration();
    const visDur = dur / state.zoom;
    state.viewStartSec = Math.max(0, Math.min(dur - visDur, r * dur - visDur * 0.5));
    drawTimeline();
  }

  window.addEventListener("resize", () => requestAnimationFrame(drawTimeline));

  // ==================== LIVE 48kHz UNCOMPRESSED WAV RECORDER ====================
  const recState = {
    stream: null,
    ctx: null,
    processor: null,
    chunks: [],
    startTime: 0,
    active: false,
    rafId: null,
    sampleRate: 48000,
  };

  async function populateMicDevices() {
    try {
      const tempStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      tempStream.getTracks().forEach((t) => t.stop());
      const devices = await navigator.mediaDevices.enumerateDevices();
      const mics = devices.filter((d) => d.kind === "audioinput");
      const sel = $("micDeviceSelect");
      sel.innerHTML = "";
      mics.forEach((m, i) => {
        const opt = document.createElement("option");
        opt.value = m.deviceId;
        opt.textContent = m.label || `Mikrofon ${i + 1}`;
        sel.appendChild(opt);
      });
    } catch (err) {
      showToast("Mikrofon erişimi sağlanamadı: " + err.message, true);
    }
  }

  function encodeFloat32ChunksToWavBlob(chunks, sampleRate) {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const pcm = new Int16Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
      for (let i = 0; i < c.length; i++) {
        const s = Math.max(-1, Math.min(1, c[i]));
        pcm[offset++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
    }

    const buffer = new ArrayBuffer(44 + pcm.length * 2);
    const view = new DataView(buffer);
    const writeStr = (pos, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm.length * 2, true);

    new Int16Array(buffer, 44).set(pcm);
    return new Blob([buffer], { type: "audio/wav" });
  }

  async function openRecorderModal() {
    stopPlayback(false);
    $("recorderModal").style.display = "flex";
    $("recTimerText").textContent = "00:00.0";
    $("btnStartRec").style.display = "inline-block";
    $("btnStopRec").style.display = "none";
    await populateMicDevices();
  }

  async function startLiveRecording() {
    try {
      const deviceId = $("micDeviceSelect").value;
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          sampleRate: 48000,
        },
      });

      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioContextCls({ sampleRate: 48000 });
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      const proc = ctx.createScriptProcessor(4096, 1, 1);

      recState.stream = stream;
      recState.ctx = ctx;
      recState.processor = proc;
      recState.chunks = [];
      recState.sampleRate = ctx.sampleRate;
      recState.startTime = performance.now();
      recState.active = true;

      proc.onaudioprocess = (ev) => {
        if (!recState.active) return;
        const chData = ev.inputBuffer.getChannelData(0);
        recState.chunks.push(new Float32Array(chData));
      };

      src.connect(analyser);
      analyser.connect(proc);
      proc.connect(ctx.destination);

      $("btnStartRec").style.display = "none";
      $("btnStopRec").style.display = "inline-block";

      const rCanvas = $("recWaveCanvas");
      const rCtx = rCanvas.getContext("2d");
      const waveBuf = new Float32Array(analyser.fftSize);

      const drawRec = () => {
        if (!recState.active) return;
        const sec = (performance.now() - recState.startTime) / 1000;
        const mins = String(Math.floor(sec / 60)).padStart(2, "0");
        const rem = (sec % 60).toFixed(1).padStart(4, "0");
        $("recTimerText").textContent = `${mins}:${rem}`;

        analyser.getFloatTimeDomainData(waveBuf);
        let sum = 0;
        for (let i = 0; i < waveBuf.length; i++) sum += waveBuf[i] * waveBuf[i];
        const rms = Math.sqrt(sum / waveBuf.length);
        const dbPct = rms < 1e-5 ? 0 : Math.max(0, Math.min(100, ((20 * Math.log10(rms) + 60) / 60) * 100));
        $("recMeterFill").style.width = `${dbPct}%`;

        rCtx.fillStyle = "#07090e";
        rCtx.fillRect(0, 0, rCanvas.width, rCanvas.height);
        rCtx.strokeStyle = "#ef4444";
        rCtx.lineWidth = 2;
        rCtx.beginPath();
        for (let i = 0; i < waveBuf.length; i++) {
          const x = (i / waveBuf.length) * rCanvas.width;
          const y = rCanvas.height * 0.5 - waveBuf[i] * (rCanvas.height * 0.45);
          if (i === 0) rCtx.moveTo(x, y);
          else rCtx.lineTo(x, y);
        }
        rCtx.stroke();

        recState.rafId = requestAnimationFrame(drawRec);
      };
      drawRec();
    } catch (err) {
      showToast("Kayıt başlatılamadı: " + err.message, true);
    }
  }

  async function stopLiveRecording(saveToStudio = true) {
    recState.active = false;
    if (recState.rafId) cancelAnimationFrame(recState.rafId);
    if (recState.processor) recState.processor.disconnect();
    if (recState.stream) recState.stream.getTracks().forEach((t) => t.stop());
    if (recState.ctx) await recState.ctx.close().catch(() => {});

    $("recorderModal").style.display = "none";

    if (saveToStudio && recState.chunks.length > 0) {
      const wavBlob = encodeFloat32ChunksToWavBlob(recState.chunks, recState.sampleRate);
      const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "-");
      await uploadMediaBlob(wavBlob, `Mikrofon_Kaydi_${stamp}.wav`);
    }
    recState.chunks = [];
  }

  // ==================== BATCH PROCESSING ====================
  function renderBatchList(items = null) {
    const list =
      items ||
      state.batchFiles.map((fp) => ({
        file_path: fp,
        filename: fp.split(/[\\/]/).pop(),
        status: "pending",
        progress_pct: 0,
      }));

    if (list.length === 0) {
      $("batchEmptyState").style.display = "block";
      $("batchTable").style.display = "none";
      return;
    }
    $("batchEmptyState").style.display = "none";
    $("batchTable").style.display = "table";

    const tbody = $("batchTableBody");
    tbody.innerHTML = "";
    list.forEach((it) => {
      const statusMap = {
        pending: "⏳ Sırada",
        processing: `⚡ AI Temizliyor (%${it.progress_pct || 0})...`,
        done: "✅ Tamamlandı",
        error: "❌ Hata: " + (it.error || ""),
      };
      const noiseTxt =
        it.noise_before_db != null && it.noise_after_db != null
          ? `${it.noise_before_db} dB → ${it.noise_after_db} dB`
          : "—";
      const lufsTxt = it.lufs_after != null ? `${it.lufs_after} LUFS` : "—";
      const durTxt = it.elapsed_ms != null ? `${(it.elapsed_ms / 1000).toFixed(1)} sn` : "—";

      const tr = document.createElement("tr");
      for (const value of [it.filename, statusMap[it.status] || it.status, noiseTxt, lufsTxt, durTxt]) {
        const cell = document.createElement("td");
        cell.textContent = value ?? "—";
        tr.appendChild(cell);
      }
      tr.firstElementChild.style.fontWeight = "bold";
      tbody.appendChild(tr);
    });
  }

  $("btnBatchAddFiles").onclick = async () => {
    if (!window.carbonAPI) {
      showToast("Toplu dosya seçimi masaüstü penceresinde aktiftir.", true);
      return;
    }
    const paths = await window.carbonAPI.openMediaDialog(true);
    if (paths && paths.length > 0) {
      paths.forEach((p) => {
        if (!state.batchFiles.includes(p)) state.batchFiles.push(p);
      });
      if (!state.batchOutputDir) {
        const firstDir = paths[0].replace(/[\\/][^\\/]+$/, "");
        state.batchOutputDir = `${firstDir}\\Carbon_Temizlenmis`;
        $("batchOutputDir").value = state.batchOutputDir;
      }
      renderBatchList();
    }
  };

  $("btnBatchClear").onclick = () => {
    state.batchFiles = [];
    renderBatchList();
  };

  $("btnBatchPickDir").onclick = async () => {
    if (!window.carbonAPI) return;
    const dir = await window.carbonAPI.pickDirectoryDialog();
    if (dir) {
      state.batchOutputDir = dir;
      $("batchOutputDir").value = dir;
    }
  };

  $("btnBatchStart").onclick = async () => {
    if (state.batchFiles.length === 0) {
      showToast("Lütfen önce temizlenecek dosyaları ekleyin.", true);
      return;
    }
    if (!state.batchOutputDir) {
      showToast("Lütfen bir kayıt klasörü seçin.", true);
      return;
    }
    const presetId = $("batchPresetSelect").value;
    const preset = state.presets.find((p) => p.id === presetId);
    const cfg = preset ? preset.config : state.config;

    $("btnBatchStart").disabled = true;
    try {
      const res = await fetch(`${API_BASE}/api/batch/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          file_paths: state.batchFiles,
          output_dir: state.batchOutputDir,
          output_format: $("batchFormatSelect").value,
          config: cfg,
        }),
      });
      const job = await res.json();
      renderBatchList(job.items);

      const poll = setInterval(async () => {
        const r = await fetch(`${API_BASE}/api/batch/${job.job_id}`);
        const st = await r.json();
        renderBatchList(st.items);
        if (st.status === "finished") {
          clearInterval(poll);
          $("btnBatchStart").disabled = false;
          showToast(`🎉 Toplu temizleme tamamlandı (${st.completed}/${st.total} dosya)!`);
          if (window.carbonAPI && st.items[0]?.output_path) {
            window.carbonAPI.showItemInFolder(st.items[0].output_path);
          }
        }
      }, 450);
    } catch (err) {
      $("btnBatchStart").disabled = false;
      showToast(err.message, true);
    }
  };

  // ==================== BUTTON & KEYBOARD WIRING ====================
  $("btnOpenFile").onclick = triggerOpenFile;
  $("btnEmptyOpen").onclick = triggerOpenFile;
  $("btnOpenRecorder").onclick = openRecorderModal;
  $("btnEmptyRecord").onclick = openRecorderModal;
  $("btnCloseRecorder").onclick = () => stopLiveRecording(false);
  $("btnStartRec").onclick = startLiveRecording;
  $("btnStopRec").onclick = () => stopLiveRecording(true);

  $("btnLoadDemo").onclick = async () => {
    setBusy(true, "Dip Sesli & Cızırtılı Konuşma Testi Hazırlanıyor...", "", null);
    try {
      const res = await fetch(`${API_BASE}/api/session/demo`, { method: "POST" });
      const data = await res.json();
      await hydrateSession(data, false);
      if ($("chkAutoCleanOnLoad").checked) {
        await runCleanProcess(false);
      }
    } catch (err) {
      showToast("Test kaydı oluşturulamadı: " + err.message, true);
    } finally {
      setBusy(false);
    }
  };

  $("btnOneClickClean").onclick = () => runCleanProcess(false);
  $("btnApplyCustomFx").onclick = () => runCleanProcess(false);
  $("btnApplyRegionFx").onclick = () => runCleanProcess(true);

  $("btnResetFx").onclick = () => {
    const curPreset = state.presets.find((p) => p.id === state.config.preset_id) || state.presets[0];
    if (curPreset) {
      state.config = { ...curPreset.config };
      syncControlsFromConfig(state.config);
      showToast(`${curPreset.name} varsayılan ayarlarına sıfırlandı.`);
    }
  };

  $("btnPlayPause").onclick = () => {
    if (!state.origBuffer) return;
    if (state.isPlaying) stopPlayback(false);
    else startPlayback(null);
  };
  $("btnStop").onclick = () => stopPlayback(true);
  $("btnRewind").onclick = () => {
    const wasPlaying = state.isPlaying;
    stopPlayback(false);
    state.currentSec = 0;
    updateTimecodeUI();
    if (wasPlaying) startPlayback(0);
    else drawTimeline();
  };
  $("btnLoop").onclick = () => {
    state.isLooping = !state.isLooping;
    $("btnLoop").classList.toggle("active", state.isLooping);
  };

  $("btnListenOriginal").onclick = () => setListenMode("original");
  $("btnListenProcessed").onclick = () => setListenMode("processed");
  $("btnExport").onclick = triggerExport;

  $("btnUndo").onclick = () => sendEditAction("undo");
  $("btnRedo").onclick = () => sendEditAction("redo");
  $("btnDeleteSel").onclick = () => sendEditAction("delete");
  $("btnTrimSel").onclick = () => sendEditAction("trim");
  $("btnSilenceSel").onclick = () => sendEditAction("silence");
  $("btnFadeIn").onclick = () => sendEditAction("fade_in");
  $("btnFadeOut").onclick = () => sendEditAction("fade_out");
  $("btnAutoSilence").onclick = () => sendEditAction("auto_silence");

  $("btnZoomIn").onclick = () => {
    if (!state.session) return;
    state.zoom = Math.min(60, state.zoom * 1.45);
    drawTimeline();
  };
  $("btnZoomOut").onclick = () => {
    if (!state.session) return;
    state.zoom = Math.max(1, state.zoom / 1.45);
    drawTimeline();
  };
  $("btnZoomReset").onclick = () => {
    state.zoom = 1.0;
    state.viewStartSec = 0;
    drawTimeline();
  };

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") {
      if (e.code === "Enter" && $("savePresetModal").style.display === "flex") {
        $("btnConfirmSavePreset").click();
      }
      return;
    }

    if (e.code === "Space") {
      e.preventDefault();
      $("btnPlayPause").click();
    } else if (e.code === "KeyA" && !e.ctrlKey) {
      if (state.session?.has_processed) {
        setListenMode(state.listenMode === "processed" ? "original" : "processed");
      }
    } else if (e.code === "KeyA" && e.ctrlKey) {
      e.preventDefault();
      if (state.session) {
        state.selection = { start: 0, end: getDuration() };
        updateSelectionUI();
        drawTimeline();
      }
    } else if (e.code === "Escape") {
      if ($("savePresetModal").style.display === "flex") {
        $("savePresetModal").style.display = "none";
      } else if (state.selection) {
        state.selection = null;
        updateSelectionUI();
        drawTimeline();
      }
    } else if (e.code === "ArrowLeft" || e.code === "ArrowRight") {
      if (!state.session) return;
      e.preventDefault();
      const step = e.shiftKey ? 0.1 : 1.0;
      const dir = e.code === "ArrowRight" ? 1 : -1;
      state.currentSec = Math.max(0, Math.min(getDuration(), state.currentSec + dir * step));
      updateTimecodeUI();
      if (state.isPlaying) startPlayback(state.currentSec);
      else drawTimeline();
    } else if (e.code === "Home") {
      if (!state.session) return;
      $("btnRewind").click();
    } else if (e.code === "KeyS" && e.ctrlKey) {
      e.preventDefault();
      if (!$("btnExport").disabled) triggerExport();
    } else if (e.code === "KeyL" && !e.ctrlKey) {
      $("btnLoop").click();
    } else if (e.code === "KeyR" && !e.ctrlKey && $("recorderModal").style.display === "none") {
      openRecorderModal();
    } else if (e.code === "Delete" || e.code === "Backspace") {
      if (!$("btnDeleteSel").disabled) sendEditAction("delete");
    } else if (e.ctrlKey && e.code === "KeyZ") {
      e.preventDefault();
      if (!$("btnUndo").disabled) sendEditAction("undo");
    } else if (e.ctrlKey && e.code === "KeyY") {
      e.preventDefault();
      if (!$("btnRedo").disabled) sendEditAction("redo");
    }
  });

  // ==================== STARTUP ENGINE BOOT ====================
  async function bootStudio() {
    bindControlEvents();
    let connected = false;
    for (let attempt = 0; attempt < 75; attempt++) {
      try {
        const r = await fetch(`${API_BASE}/api/presets`);
        if (r.ok) {
          const data = await r.json();
          state.presets = data.presets;
          state.defaultConfig = data.default_config;
          state.config = { ...data.default_config };
          syncControlsFromConfig(state.config);
          renderPresets();
          connected = true;
          break;
        }
      } catch (_) {}
      await new Promise((res) => setTimeout(res, 400));
    }

    const pill = $("engineStatusPill");
    if (connected) {
      pill.classList.add("ready");
      $("engineStatusText").textContent = "Ses motoru hazır · 48 kHz";
    } else {
      $("engineStatusText").textContent = "Motor Bağlantı Hatası";
      showToast("Arka plan AI ses motoruna bağlanılamadı.", true);
    }
  }

  bootStudio();
})();
