(() => {
  "use strict";

  const DEFAULTS = {
    targetDelay: 20,
    targetLanguage: "ru",
    cloneVoice: false,
    offsetCalibration: 0.0,
    wsBase: "ws://127.0.0.1:8765/ws",
    selectedVoice: "",
    subtitleStyle: {}, subtitlePosition: null, enabled: true, multi: false, profiles: [], diarization: {},
  };

  const DUCK_LEVEL = 0.15;
  const DUCK_FADE_MS = 150;
  const UNDUCK_FADE_MS = 300;
  const SYNC_STATUS = "Синхронизация...";

  function parseChannel() {
    const path = location.pathname.replace(/^\//, "");
    const parts = path.split("/").filter(Boolean);
    if (!parts.length) return null;
    const blocked = new Set([
      "directory",
      "videos",
      "clips",
      "settings",
      "downloads",
      "inventory",
      "subscriptions",
      "wallet",
      "drops",
      "prime",
    ]);
    if (blocked.has(parts[0].toLowerCase())) return null;
    return parts[0];
  }

  function findPlayerContainer() {
    return (
      document.querySelector(".video-player") ||
      document.querySelector('[data-a-target="video-player"]') ||
      document.querySelector(".persistent-player")
    );
  }

  function findControlsGroup() {
    return (
      document.querySelector(".player-controls__right-control-group") ||
      document.querySelector('[data-a-target="player-controls-right"]')
    );
  }

  const volumeFades = new WeakMap();
  function fadeVideoVolume(video, from, to, ms) {
    if (!video) return Promise.resolve();
    const token = {};
    volumeFades.set(video, token);
    const steps = Math.max(1, Math.round(ms / 16));
    const delta = (to - from) / steps;
    let i = 0;
    return new Promise((resolve) => {
      const tick = () => {
        if (volumeFades.get(video) !== token) { resolve(); return; }
        i += 1;
        video.volume = Math.min(1, Math.max(0, from + delta * i));
        if (i >= steps) {
          video.volume = to;
          resolve();
        } else {
          requestAnimationFrame(tick);
        }
      };
      requestAnimationFrame(tick);
    });
  }

  /** False after extension reload/update while this old content script is still on the page. */
  function extensionAlive() {
    try {
      return Boolean(chrome.runtime && chrome.runtime.id);
    } catch (_) {
      return false;
    }
  }

  class TwitchLiveDub {
    constructor() {
      this.settings = { ...DEFAULTS };
      this.active = false;
      this.dead = false;
      this.ws = null;
      this.panel = null;
      this.subsEl = null;
      this.audioCtx = null;
      this.activeDubsCount = 0;
      this.dubPlaying = false;
      this.dubGeneration = 0;
      this.dubSource = null;
      this.duckedVideo = null;
      this.restoringVideo = null;
      this.baseVideoVolume = 1.0;
      this.playerObserver = null;
      this._wsGen = 0;
      this._pingTimer = null;
      this._mountTimer = null;
      this._channel = null;
      this._navTimer = null;
      this._ignoreToggleUntil = 0;
      this.syncQueue = [];
      this.nativeVideos = new Map();
    }

    markDead() {
      if (this.dead) return;
      this.dead = true;
      this.active = false;
      try {
        this.disconnectWs();
      } catch (_) {}
      this.removePlayer();
      if (this.playerObserver) {
        try {
          this.playerObserver.disconnect();
        } catch (_) {}
        this.playerObserver = null;
      }
      clearTimeout(this._mountTimer);
      clearTimeout(this._navTimer);
      if (this._channelWatch) {
        clearInterval(this._channelWatch);
        this._channelWatch = null;
      }
      this._stopPing();
    }

    guard() {
      if (this.dead) return false;
      if (!extensionAlive()) {
        this.markDead();
        return false;
      }
      return true;
    }

    async init() {
      if (!this.guard()) return;
      // Drop leftover UI from a previous invalidated content script.
      document.querySelectorAll("#tld-panel, #tld-subs").forEach((n) => n.remove());
      try {
        const stored = await chrome.storage.local.get(DEFAULTS);
        this.settings = { ...DEFAULTS, ...stored };
        this.settings.targetDelay = Math.min(60, Math.max(20, stored.targetDelay));
      } catch (e) {
        if (String(e).includes("Extension context invalidated")) {
          this.markDead();
          return;
        }
        throw e;
      }
      this.mountUI();
      this.ensureSubtitles();
      chrome.storage.onChanged.addListener((changes, area) => {
        if (area !== "local" || !this.guard()) return;
        for (const key of Object.keys(DEFAULTS)) {
          if (changes[key]) this.settings[key] = changes[key].newValue ?? DEFAULTS[key];
        }
        if (changes.targetLanguage && this.active) {
          this.clearDubQueue();
          this.syncQueue = [];
          this.languagePending = true;
          this.languageError = "";
        }
        if (changes.diarization) this.diarizationFailed = false;
        if (changes.profiles || changes.diarization) {
          this.syncQueue = (this.syncQueue || []).filter(msg=>!this.disabledDub(msg));
          if (this.currentDub && this.disabledDub(this.currentDub)) this.clearDubQueue();
        }
        this.applySubtitleStyle();
        this.refreshToggleUI();
        if (["targetLanguage","multi","profiles","diarization","cloneVoice","selectedVoice","targetDelay","offsetCalibration"].some(k=>changes[k])) this.sendUpdate();
      });
      document.addEventListener("fullscreenchange",()=>this.ensureSubtitles());
      window.addEventListener("resize",()=>this.positionSubs());
      chrome.runtime.onMessage.addListener((msg, sender, reply)=>{
        if (msg.type === "voiceStatus") {
          reply(this.active ? this.progress?.voices || {} : {});
          return;
        }
        if (msg.type !== "reclone") return;
        if (this.ws?.readyState !== WebSocket.OPEN || !this.active || this.pendingReset) {
          reply({ok:false});
          return;
        }
        const timer = setTimeout(()=>{this.pendingReset=null;reply({ok:false});},5000);
        this.pendingReset = result=>{
          clearTimeout(timer);
          this.pendingReset=null;
          reply(result);
        };
        this.ws.send(JSON.stringify(msg));
        return true;
      });
      this.observeDom();
      this.hookNavigation();
    }

    observeDom() {
      this.playerObserver = new MutationObserver(() => {
        if (!this.guard()) return;
        // Twitch re-renders controls often — debounce to avoid UI flicker races.
        clearTimeout(this._mountTimer);
        this._mountTimer = setTimeout(() => {
          if (!this.guard()) return;
          this.mountUI();
          this.ensureSubtitles();
          if (this.active) this.attachPlayer();
        }, 250);
      });
      this.playerObserver.observe(document.documentElement, {
        childList: true,
        subtree: true,
      });
    }

    mountUI() {
      const group = this.player || findControlsGroup();
      if (!group) return;
      if (this.panel && this.panel.isConnected) return;
      if (this.panel) this.panel.remove();

      const panel = document.createElement("div");
      panel.id = "tld-panel";
      panel.innerHTML = `
        <button type="button" id="tld-toggle" title="Озвучка"></button>
        <button type="button" id="tld-cc" title="Субтитры">CC</button>
        <span id="tld-mode"></span>
        <span id="tld-status"></span>
      `;
      group.appendChild(panel);
      this.panel = panel;

      const toggle = panel.querySelector("#tld-toggle");
      panel.querySelector("#tld-cc").onclick = ev => {
        ev.stopPropagation();
        chrome.storage.local.set({enabled:!this.settings.enabled});
      };
      this.refreshToggleUI();
      toggle.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        // Twitch re-renders the controls under the cursor, so one press often
        // delivers two clicks. The second one was turning dub straight back off.
        if (performance.now() < this._ignoreToggleUntil) return;
        this._ignoreToggleUntil = performance.now() + 800;

        const channel = parseChannel();
        if (this.active && channel && channel.toLowerCase() !== (this._channel || "").toLowerCase()) {
          this.followChannel(channel);
          return;
        }
        this.setActive(!this.active);
      });
    }

    ensureSubtitles() {
      const host = document.fullscreenElement || document.body;
      if (!host) return;
      if (!this.subsEl) {
        const el = this.subsEl = document.createElement("div");
        el.id = "tld-subs";
        el.innerHTML = '<span class="tld-orig"></span><span class="tld-ru"></span>';
        let drag;
        el.onpointerdown = e => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.stopPropagation();
          el.setPointerCapture(e.pointerId);
          const box = el.getBoundingClientRect();
          drag = {x:e.clientX-box.left-box.width/2, y:e.clientY-box.top-box.height/2};
        };
        el.onpointermove = e => {
          if (!drag) return;
          this.settings.subtitlePosition = {
            x:Math.min(1,Math.max(0,(e.clientX-drag.x)/innerWidth)),
            y:Math.min(1,Math.max(0,(e.clientY-drag.y)/innerHeight))
          };
          this.positionSubs();
        };
        el.onlostpointercapture = () => {
          drag = null;
          chrome.storage.local.set({subtitlePosition:this.settings.subtitlePosition});
          if (!this.subsActive) el.classList.remove("visible");
        };
        el.onclick = e=>e.stopPropagation();
        new ResizeObserver(()=>this.positionSubs()).observe(el);
      }
      if (this.subsEl.parentElement !== host) host.append(this.subsEl);
      this.applySubtitleStyle();
    }

    positionSubs() {
      const el = this.subsEl;
      if (!el) return;
      const pos = this.settings.subtitlePosition;
      const box = (this.video || findPlayerContainer())?.getBoundingClientRect();
      const x = pos ? innerWidth*pos.x : box ? box.left+box.width/2 : innerWidth/2;
      const y = pos ? innerHeight*pos.y : box ? box.top+box.height*.84 : innerHeight*.82;
      const clamp = (v,w,max)=>Math.max(w/2,Math.min(v,max-w/2))+"px";
      el.style.left = clamp(x,el.offsetWidth,innerWidth);
      el.style.top = clamp(y,el.offsetHeight,innerHeight);
    }

    applySubtitleStyle() {
      const el = this.subsEl;
      if (!el) return;
      const s = this.settings.subtitleStyle || {};
      el.hidden = !this.settings.enabled;
      el.style.fontFamily = s.font || "Arial";
      el.style.backgroundColor = (s.bgColor || "#000000")+Math.round((s.background||0)*2.55).toString(16).padStart(2,"0");
      for (const span of el.children) {
        const orig = span.classList.contains("tld-orig");
        span.style.fontSize = (s.size || 22)*(orig ? .72 : 1)+"px";
        span.style.color = s.color || "#ffffff";
        span.style.webkitTextStroke = (s.stroke ?? 1)+"px "+(s.strokeColor || "#000000");
        span.style.paintOrder = "stroke fill";
        span.style.display = orig && s.original===false ? "none" : "block";
      }
      this.positionSubs();
    }

    setStatus(text) {
      const el = this.panel && this.panel.querySelector("#tld-status");
      if (el && el.textContent !== text) el.textContent = text || "";
    }

    refreshToggleUI() {
      const btn = this.panel && this.panel.querySelector("#tld-toggle");
      if (!btn) return;
      const label = this.active ? "Озвучка включена" : "Включить озвучку";
      if (btn.textContent !== label) btn.textContent = label;
      btn.ariaPressed = String(this.active);
      this.panel.querySelector("#tld-cc").ariaPressed = String(this.settings.enabled);
      const mode = this.panel.querySelector("#tld-mode");
      const modeText = !this.settings.multi ? "Один спикер" : this.diarizationFailed ?
        "Диаризация недоступна" : this.speakerLabel || "Несколько спикеров";
      const code = this.settings.targetLanguage.toUpperCase();
      const labelText = this.languageError || (this.languagePending ? "Ждём "+code :
        modeText + " · " + (this.confirmedTarget === this.settings.targetLanguage ? code : code+"…"));
      if (mode.textContent !== labelText) mode.textContent = labelText;
      btn.classList.toggle("on", this.active);
    }

    async setActive(on) {
      if (on === this.active) return;
      if (on) {
        const channel = parseChannel();
        if (!channel) {
          this.setStatus("no channel");
          return;
        }
        this.ensureAudioCtx();
        this.active = true;
        this._channel = channel;
        this.createPlayer();
        this.refreshToggleUI();
        await this.connectWs(channel);
      } else {
        this.active = false;
        this._channel = null;
        this.refreshToggleUI();
        this.disconnectWs();
        this.removePlayer();
        this.mountUI();
        this.hideSubs();
        this.setStatus("");
      }
    }

    wsUrl(channel) {
      const u = new URL(this.settings.wsBase);
      u.searchParams.set("channel", channel);
      u.searchParams.set("target", this.settings.targetLanguage);
      u.searchParams.set("multi",String(this.settings.multi));
      u.searchParams.set("delay", String(this.settings.targetDelay));
      u.searchParams.set("clone", this.settings.cloneVoice ? "true" : "false");
      u.searchParams.set("offset", String(this.settings.offsetCalibration));
      u.searchParams.set("voice", this.settings.selectedVoice || "");
      return u.toString();
    }

    hookNavigation() {
      const schedule = () => {
        clearTimeout(this._navTimer);
        this._navTimer = setTimeout(() => this.onChannelMaybeChanged(), 300);
      };
      window.addEventListener("popstate", schedule);
      const wrap = (name) => {
        const orig = history[name];
        if (!orig || orig.__tld) return;
        const wrapped = function () {
          const ret = orig.apply(this, arguments);
          schedule();
          return ret;
        };
        wrapped.__tld = true;
        history[name] = wrapped;
      };
      wrap("pushState");
      wrap("replaceState");
      this._channelWatch = setInterval(() => this.onChannelMaybeChanged(), 1000);
    }

    onChannelMaybeChanged() {
      if (!this.guard() || !this.active) return;
      const channel = parseChannel();
      if (!channel) return this.setActive(false);
      if (channel.toLowerCase() === (this._channel || "").toLowerCase()) return;
      this.followChannel(channel);
    }

    followChannel(channel) {
      this.clearDubQueue();
      this._channel = channel;
      this.setStatus(channel);
      this.hideSubs();
      this.activeDubsCount = 0;
      this.syncQueue = [];
      this.connectWs(channel);
    }

    async connectWs(channel) {
      // Bump generation so stale close/reconnect handlers become no-ops.
      this._wsGen += 1;
      const gen = this._wsGen;
      this._channel = channel;
      this.confirmedTarget = null;
      this.languageError = "";
      this.languagePending = this.settings.targetLanguage !== "ru";
      this._closeWs(false);
      this.resetSync(null);

      const url = this.wsUrl(channel);
      this.setStatus("Подключение…");
      try {
        const ws = new WebSocket(url);
        this.ws = ws;
        ws.binaryType = "arraybuffer";
        ws.addEventListener("open", () => {
          if (gen !== this._wsGen) return;
          this.setStatus(SYNC_STATUS);
          this.sendUpdate();
          this._startPing(gen);
        });
        ws.addEventListener("close", () => {
          if (gen !== this._wsGen) return;
          this._stopPing();
          if (!this.active) return;
          this.setStatus("Переподключение…");
          setTimeout(() => {
            if (this.active && gen === this._wsGen) {
              this.connectWs(parseChannel() || channel);
            }
          }, 2000);
        });
        ws.addEventListener("error", () => {
          if (gen === this._wsGen) this.setStatus("ws error");
        });
        ws.addEventListener("message", (ev) => {
          if (gen === this._wsGen) this.onWsMessage(ev);
        });
      } catch (e) {
        this.setStatus("ws fail");
        console.error("[TLD] WS connect failed", e);
      }
    }

    _startPing(gen) {
      this._stopPing();
      this._pingTimer = setInterval(() => {
        if (!this.guard()) return;
        if (gen !== this._wsGen || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
        try {
          this.ws.send(JSON.stringify({ type: "ping" }));
        } catch (_) {}
      }, 10000);
    }

    _stopPing() {
      if (this._pingTimer) {
        clearInterval(this._pingTimer);
        this._pingTimer = null;
      }
    }

    _closeWs(sendStop) {
      this._stopPing();
      const ws = this.ws;
      this.ws = null;
      if (!ws) return;
      try {
        if (sendStop && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "stop" }));
        }
      } catch (_) {}
      try {
        ws.close();
      } catch (_) {}
    }

    disconnectWs() {
      this.clearDubQueue();
      this._wsGen += 1; // invalidate reconnect handlers
      this._closeWs(true);
      this.syncQueue = [];
    }

    createPlayer() {
      const root = this.player = document.createElement("div");
      root.id = "tld-player";
      root.innerHTML = `
        <video playsinline controls controlslist="nofullscreen noplaybackrate"></video>
        <div id="tld-prep">
          <strong>Подготовка трансляции</strong>
          <progress max="1" value="0"></progress>
          <span>Подключение…</span>
          <button type="button" hidden>Начать просмотр</button>
        </div>`;
      root.addEventListener("click", e => e.stopPropagation());
      root.addEventListener("dblclick", e => e.stopPropagation());
      const video = this.video = root.querySelector("video");
      this.prep = root.querySelector("#tld-prep");
      this.prep.querySelector("button").onclick = () => this.startPlayback();
      video.addEventListener("error", () => {
        if (this.media && video.error) this.failPlayer(video.error.message || "Ошибка видео");
      });
      video.addEventListener("playing", () => {
        if (!this.started) return;
        this.prep.hidden = true;
        this.audioCtx?.resume().catch(() => {});
      });
      video.addEventListener("waiting", () => {
        if (!this.started) return;
        this.audioCtx?.suspend().catch(() => {});
        console.warn("[TLD] waiting", video.currentTime, this.media?.ahead(), this.progress);
      });
      video.addEventListener("pause", () => {
        if (this.started) this.audioCtx?.suspend().catch(() => {});
      });
      if (this.panel) root.append(this.panel);
      const wide = document.createElement("button");
      wide.id = "tld-wide";
      wide.textContent = "⛶";
      wide.title = "Полный экран";
      wide.onclick = () => document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen();
      this.panel?.append(wide);
      this.attachPlayer();
      this.ensureSubtitles();
      this.syncTimer = setInterval(() => this.processSyncQueue(), 150);
    }

    attachPlayer() {
      const host = findPlayerContainer();
      if (!host || !this.player) return;
      if (this.player.parentElement !== host) host.append(this.player);
      for (const native of host.querySelectorAll("video")) {
        if (native === this.video) continue;
        if (!this.nativeVideos.has(native)) {
          this.nativeVideos.set(native, native.muted);
          this.video.volume = native.volume;
        }
        if (!native.muted) native.muted = true;
      }
    }

    removePlayer() {
      clearInterval(this.syncTimer);
      const old = this.media;
      this.media = null;
      old?.close();
      this.player?.remove();
      this.player = this.video = this.prep = null;
      for (const [v, muted] of this.nativeVideos) v.muted = muted;
      this.nativeVideos.clear();
    }

    resetSync(epoch) {
      this.diarizationFailed = false;
      this.rebufferAt = null;
      this.clearDubQueue();
      const old = this.media;
      this.media = null;
      old?.close();
      this.epoch = epoch;
      this.syncQueue = [];
      this.started = false;
      this.failure = "";
      this.progress = {ready: 0, captured: 0, stage: "live", pending: 0};
      this.prep.hidden = false;
      this.prep.querySelector("button").hidden = true;
      this.prep.querySelector("progress").value = 0;
      this.prep.querySelector("span").textContent = "Подключение…";
      this.lastProgress = performance.now();
      if (epoch == null) return;
      this.video.playbackRate = 1;
      this.media = new DubMedia(this.video, () => {
        if (this.ws?.readyState === WebSocket.OPEN) {
          this.ws.send(JSON.stringify({type: "media_ack", epoch}));
        }
      }, reason => this.failPlayer(reason));
    }

    failPlayer(reason) {
      this.failure = reason;
      this.setStatus(reason);
      if (this.prep) {
        this.prep.querySelector("span").textContent = reason;
        this.prep.querySelector("button").hidden = true;
      }
      this._wsGen++;
      this._closeWs(true);
      console.error("[TLD]", reason);
    }

    async startPlayback() {
      const media = this.media;
      if (this.started || !media || this.failure) return;
      this.started = true;
      // The first video frame may follow the AAC origin by a few milliseconds.
      const ranges = this.video.buffered;
      if (ranges.length && this.video.currentTime < ranges.start(0)) {
        this.video.currentTime = ranges.start(0);
      }
      this.ensureAudioCtx();
      try {
        await this.video.play();
        if (media === this.media) this.prep.hidden = true;
      } catch (err) {
        if (media !== this.media) return;
        this.started = false;
        this.prep.querySelector("button").hidden = false;
        this.prep.querySelector("span").textContent = "Нажмите для запуска видео";
      }
    }

    processSyncQueue() {
      if (!this.active || !this.guard() || this.failure) return;
      this.attachPlayer();
      const v = this.video;
      if (!this.media) {
        if (performance.now() - this.lastProgress > 15000) {
          const label = this.prep.querySelector("span");
          const message = "Нет видео. Проверьте доступность канала и Streamlink.";
          if (label.textContent !== message) label.textContent = message;
        }
        return;
      }
      this.media.bufferLimit = Math.max(40, this.settings.targetDelay + 5);
      this.media.pump();
      if (this.failure) return;
      const ahead = this.media.ahead();
      const {ready, stage, pending, error} = this.progress;
      const stale = performance.now() - this.lastProgress > 10000;
      if (!this.started) {
        const recovering = this.rebufferAt != null;
        const goal = recovering ? 5 : this.settings.targetDelay;
        const processed = ready - (this.rebufferAt || 0);
        const required = recovering ? 4 : 10;
        const label = {live:"Накопление видео", vad:"Речь", stt:"Распознавание", llm:"Перевод", tts:"Озвучка"}[stage];
        const button = this.prep.querySelector("button");
        if (!button.hidden) return;
        const detail = stale ? "Нет новых данных от источника" :
          `${label} · Видео ${ahead.toFixed(1)} / ${goal} с · Обработано ${Math.max(0,processed).toFixed(1)} / ${required} с`;
        const el = this.prep.querySelector("span");
        if (el.textContent !== detail) el.textContent = detail;
        this.prep.querySelector("progress").value = Math.min(1, ahead / goal, processed / required);
        if (ahead >= goal && processed >= required && !stale) {
          this.rebufferAt = null;
          this.startPlayback();
        }
        return;
      }
      if (v.paused || v.seeking || v.readyState < 2) {
        this.setStatus(v.paused ? "Пауза" : stale ? "Нет данных от источника" : "Ожидание видео");
        return;
      }
      // Avoid showing minutes of untranslated video if the server falls behind.
      if (this.settings.multi && !this.dubPlaying && !this.syncQueue.length &&
          !stale && pending > 0 && ready < v.currentTime - 2) {
        this.rebufferAt = v.currentTime;
        this.started = false;
        v.pause();
        this.prep.hidden = false;
        this.prep.querySelector("button").hidden = true;
        this.setStatus("Ожидание перевода");
        return;
      }
      while (this.syncQueue.length && this.disabledDub(this.syncQueue[0])) this.syncQueue.shift();
      const item = this.syncQueue[0];
      const due = item ? item.pts_start + this.settings.offsetCalibration - v.currentTime : Infinity;
      const reserve = Math.min(ready - v.currentTime,
        this.dubPlaying && due < -0.5 ? due : Infinity);
      const rate = dubVideoRate(reserve);
      if (v.playbackRate !== rate) v.playbackRate = rate;
      this.setStatus(error || (stale ? "Нет данных" :
        `Запас ${reserve.toFixed(1)} с`));
      if (!this.dubPlaying && due <= 0.08) this.playDub(this.syncQueue.shift());
    }

    sendUpdate() {
      if (!this.guard()) return;
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
      try {
        this.ws.send(
          JSON.stringify({
            type: "update", target:this.settings.targetLanguage, multi:this.settings.multi, profiles:this.settings.profiles, diarization:this.settings.diarization,
            delay: this.settings.targetDelay,
            offset: this.settings.offsetCalibration,
            clone: this.settings.cloneVoice,
            voice: this.settings.selectedVoice || "",
          })
        );
      } catch (_) {
        // WS already closing/closed
      }
    }

    onWsMessage(ev) {
      if (ev.data instanceof ArrayBuffer) {
        if (this.media && ev.data.byteLength > 4 && new DataView(ev.data).getUint32(0) === this.epoch) {
          this.media.pending.push(new Uint8Array(ev.data, 4));
          this.media.pump();
        }
        return;
      }
      const msg = JSON.parse(ev.data);
      if (msg.type === "status" && ["connected","updated"].includes(msg.message)) {
        this.confirmedTarget = msg.target || "ru";
        this.languageError = this.confirmedTarget === this.settings.targetLanguage
          ? "" : "Сервер не подтвердил язык · обновите бэкенд";
        this.refreshToggleUI();
        return;
      }
      if (msg.type === "reclone_result") {
        this.pendingReset?.(msg);
        return;
      }
      if (msg.type === "capture") this.resetSync(msg.epoch);
      if (msg.type === "error") {
        if (msg.stage === "llm") {
          this.languageError = msg.message;
          this.refreshToggleUI();
        }
        if (msg.message === "Diarization unavailable") {
          this.diarizationFailed = true;
          this.refreshToggleUI();
        }
        if (msg.recoverable) this.setStatus(msg.message);
        else this.failPlayer(msg.message);
        return;
      }
      if (msg.epoch !== this.epoch) return;
      if (msg.type === "progress") {
        this.lastProgress = performance.now();
        this.progress = msg;
      }
      if (msg.type === "dub" && Number.isFinite(msg.pts_start)) {
        if ((msg.target || "ru") !== this.settings.targetLanguage) return;
        this.syncQueue.push(msg);
        this.processSyncQueue();
      }
    }

    ensureAudioCtx() {
      if (!this.audioCtx) {
        this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
      if (this.audioCtx.state === "suspended") {
        this.audioCtx.resume();
      }
      return this.audioCtx;
    }

    disabledDub(msg) {
      if (!this.settings.multi) return false;
      const cfg = this.settings.diarization;
      const limit = Math.min(8, cfg.count || 8);
      const off = i=>i>=limit || this.settings.profiles[i]?.enabled===false;
      return (this.settings.profiles.length>=limit && this.settings.profiles.slice(0,limit).every(p=>p?.enabled===false))
        || msg.speaker_turns?.some(t=>t.speakers.some(off));
    }

    clearDubQueue() {
      this.currentDub = null;
      this.dubGeneration++;
      this.dubPlaying = false;
      if (this.dubSource) {
        this.dubSource.onended = null;
        try { this.dubSource.stop(); } catch (_) {}
        this.dubSource = null;
      }
      if (this.duckedVideo) {
        const video = this.duckedVideo;
        this.restoringVideo = video;
        fadeVideoVolume(video, video.volume, this.baseVideoVolume, UNDUCK_FADE_MS).then(() => {
          if (this.restoringVideo === video && this.duckedVideo !== video) this.restoringVideo = null;
        });
        this.duckedVideo = null;
        this.activeDubsCount = 0;
      }
      this.hideSubs();
    }

    async playDub(msg) {
      if (this.dubPlaying || !this.active) return;
      this.dubPlaying = true;
      this.currentDub = msg;
      this.languagePending = false;
      this.languageError = "";
      const generation = this.dubGeneration;
      const video = this.video;
      const ctx = this.ensureAudioCtx();
      let buffer;
      try {
        const bin = atob(msg.audio_base64 || "");
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        buffer = await ctx.decodeAudioData(bytes.buffer.slice(0));
      } catch (e) {
        console.error("[TLD] decode audio failed", e);
        if (generation === this.dubGeneration) {
          this.dubPlaying = false;
          this.processSyncQueue();
        }
        return;
      }

      if (generation !== this.dubGeneration || !this.active) return;

      this.activeDubsCount += 1;
      if (video && !this.duckedVideo) {
        if (this.restoringVideo !== video) this.baseVideoVolume = video.volume;
        this.restoringVideo = null;
        this.duckedVideo = video;
        fadeVideoVolume(video, video.volume, DUCK_LEVEL, DUCK_FADE_MS);
      }

      const ids = msg.speaker_turns?.[0]?.speakers || [];
      this.speakerLabel = ids.length ? "Спикер "+ids.map(id=>id+1).join(" + ") : "";
      this.refreshToggleUI?.();
      this.showSubs(msg.original_text || "", msg.translated_text || "", msg.target);

      const source = ctx.createBufferSource();
      this.dubSource = source;
      source.buffer = buffer;
      source.playbackRate.value = 1;
      const gain = ctx.createGain();
      gain.gain.value = 1.0;
      source.connect(gain);
      gain.connect(ctx.destination);
      source.onended = () => {
        if (generation !== this.dubGeneration) return;
        this.dubSource = null;
        this.currentDub = null;
        this.activeDubsCount = Math.max(0, this.activeDubsCount - 1);
        if (this.activeDubsCount === 0) {
          const v = this.duckedVideo;
          this.duckedVideo = null;
          if (v) {
            this.restoringVideo = v;
            fadeVideoVolume(v, v.volume, this.baseVideoVolume, UNDUCK_FADE_MS).then(() => {
              if (this.restoringVideo === v && this.duckedVideo !== v) this.restoringVideo = null;
            });
          }
          this.hideSubs();
        }
        this.dubPlaying = false;
        this.processSyncQueue();
      };
      source.start(0);
    }

    showSubs(orig, translation, target) {
      this.ensureSubtitles();
      if (!this.subsEl) return;
      this.subsEl.querySelector(".tld-orig").textContent = orig;
      const translated = this.subsEl.querySelector(".tld-ru");
      translated.lang = target || this.settings.targetLanguage;
      translated.dir = "auto";
      translated.textContent = translation;
      this.subsActive = true;
      this.positionSubs();
      this.subsEl.classList.add("visible");
    }

    hideSubs() {
      this.speakerLabel = "";
      this.refreshToggleUI();
      this.subsActive = false;
      if (this.subsEl && !this.subsEl.matches(":active")) this.subsEl.classList.remove("visible");
    }

  }

  const app = new TwitchLiveDub();
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => app.init());
  } else {
    app.init();
  }
})();
