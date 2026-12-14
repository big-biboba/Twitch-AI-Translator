"use strict";

// Binary WebSocket messages contain a big-endian capture epoch and one fMP4 box group.
class DubMedia {
  constructor(video, ack, fail) {
    this.video = video;
    this.ack = ack;
    this.fail = fail;
    this.pending = [];
    this.media = new MediaSource();
    this.url = URL.createObjectURL(this.media);
    this.media.addEventListener("sourceopen", () => this.pump());
    video.src = this.url;
  }

  static mime(init) {
    // AVCDecoderConfigurationRecord has the exact profile/compatibility/level.
    for (let i = 4; i + 7 < init.length; i++) {
      if (init[i] === 97 && init[i+1] === 118 && init[i+2] === 99 && init[i+3] === 67) {
        const profile = Array.from(init.slice(i+5, i+8), b => b.toString(16).padStart(2, "0")).join("");
        return 'video/mp4; codecs="avc1.' + profile + ', mp4a.40.2"';
      }
    }
    throw new Error("Для лучшего потока нужен формат H.264/AAC");
  }

  ahead() {
    const {buffered, currentTime} = this.video;
    for (let i = 0; i < buffered.length; i++) {
      if (buffered.start(i) <= currentTime + 0.25 && buffered.end(i) > currentTime) {
        return buffered.end(i) - currentTime;
      }
    }
    return 0;
  }

  pump() {
    if (this.closed || this.failed || this.media.readyState !== "open" || this.source?.updating) return;
    try {
      if (!this.pending.length) return;
      if (!this.source) {
        const mime = DubMedia.mime(this.pending[0]);
        if (!MediaSource.isTypeSupported(mime)) throw new Error("Нет поддержки " + mime);
        const source = this.source = this.media.addSourceBuffer(mime);
        source.addEventListener("updateend", () => {
          if (this.closed) return;
          if (this.appending) this.ack();
          this.appending = false;
          this.pump();
        });
        source.addEventListener("error", () => this.stopWithError("Ошибка декодирования MP4"));
      }
      const v = this.video;
      if (v.buffered.length && v.currentTime - v.buffered.start(0) > 20) {
        this.source.remove(0, v.currentTime - 8);
        return;
      }
      if (this.ahead() >= (this.bufferLimit || 40)) return;
      this.source.appendBuffer(this.pending[0]);
      this.appending = true;
      this.pending.shift();
    } catch (err) {
      if (err.name === "QuotaExceededError" && this.ahead() > 5) return;
      this.stopWithError(err.message);
    }
  }

  stopWithError(reason) {
    if (this.closed || this.failed) return;
    this.failed = true;
    this.fail(reason);
  }

  close() {
    this.closed = true;
    this.pending = [];
    this.video.removeAttribute("src");
    this.video.load();
    URL.revokeObjectURL(this.url);
  }
}

function dubVideoRate(reserve) {
  return reserve >= 10 ? 1 : reserve >= 5 ? 0.98 : reserve >= 2 ? 0.95 : 0.90;
}
