const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");
const script = fs.readFileSync("extension/player.js", "utf8") + "\n" +
  fs.readFileSync("extension/content.js", "utf8")
    .replace("const app = new TwitchLiveDub();", "globalThis.app = new TwitchLiveDub(); return;");

function setup() {
  const clock = {ms: 0};
  const env = {
    performance: {now: () => clock.ms}, chrome: {runtime: {id: "test"}},
    console, ArrayBuffer, DataView, Uint8Array
  };
  vm.runInNewContext(script, env);
  const app = env.app;
  const video = {currentTime: 0, readyState: 4, playbackRate: 1, paused: true,
    buffered: {length: 1, start: () => 0}, pause() {assert.fail("automatic pause");},
    async play() {this.paused = false;}};
  const elements = {button: {hidden: true}, progress: {}, span: {}};
  Object.assign(app, {
    active: true, video, epoch: 1, started: false, lastProgress: 0,
    prep: {hidden: true, querySelector: key => elements[key]},
    media: {pending: [], seconds: 21, ahead() {return this.seconds;}, pump() {}},
    attachPlayer() {}, ensureAudioCtx() {},
    progress: {ready: 10, captured: 24, stage: "live", pending: 0}
  });
  const played = [];
  app.playDub = msg => {played.push(msg.pts_start); app.dubPlaying = true;};
  const tick = () => app.processSyncQueue();
  const dub = (pts_start, epoch = 1) => app.onWsMessage({
    data: JSON.stringify({type: "dub", pts_start, epoch})
  });
  return {app, video, clock, played, tick, dub};
}

test("wait past 30s for contiguous speech readiness and enough video", () => {
  const {app, video, clock, tick, dub, played} = setup();
  clock.ms = app.lastProgress = 45000;
  app.progress.ready = 0;
  dub(0);
  assert.equal(video.paused, true);
  app.progress.ready = 12;
  app.media.seconds = 19;
  tick();
  assert.equal(video.paused, true);
  app.media.seconds = 20;
  tick();
  assert.equal(video.paused, false);
  tick();
  assert.deepEqual(played, [0]);
});

test("silence starts playback; reserve controls video without pausing", () => {
  const {app, video, tick} = setup();
  tick();
  for (const [ready, expected] of [[14,1],[8,0.98],[3,0.95],[0,0.9],[15,1]]) {
    app.progress.ready = ready;
    tick();
    assert.equal(video.playbackRate, expected);
    assert.equal(video.paused, false);
  }
});

test("old epochs ignored, offset respected, overlapping dubs play FIFO at 1x", () => {
  const {app, video, tick, dub, played} = setup();
  app.progress.ready = 40;
  app.settings.offsetCalibration = 1;
  tick();
  dub(0, 0);
  dub(2);
  dub(4);
  assert.deepEqual(played, []);
  video.currentTime = 3;
  tick();
  tick();
  assert.deepEqual(played, [2]);
  assert.equal(video.playbackRate, 1);
  video.currentTime = 8;
  tick();
  assert.equal(video.playbackRate, 0.9);
  video.paused = true;
  app.dubPlaying = false;
  tick();
  assert.equal(video.paused, true);
  video.paused = false;
  tick();
  assert.deepEqual(played, [2,4]);
});

test("video frames are isolated by capture epoch", () => {
  const {app} = setup();
  for (const epoch of [0,1,2]) {
    app.onWsMessage({data: Uint8Array.from([0,0,0,epoch,42]).buffer});
  }
  assert.equal(app.media.pending.length, 1);
  assert.equal(app.media.pending[0][0], 42);
});

test("Japanese playback rejects late Russian and unlabelled dubs", () => {
  const {app} = setup();
  app.settings.targetLanguage = "ja";
  const receive = msg => app.onWsMessage({data: JSON.stringify(msg)});
  receive({type:"status", message:"updated", target:"ja"});
  assert.equal(app.confirmedTarget, "ja");
  for (const target of ["ru", undefined, "ja"]) {
    receive({type:"dub", epoch:1, pts_start:10, target});
  }
  assert.equal(app.syncQueue.length,1);
  assert.equal(app.syncQueue[0].target,"ja");
});

test("minute buffer can fill before playback", () => {
  const {app, tick, video} = setup();
  app.settings.targetDelay = 60;
  app.media.seconds = 41;
  tick();
  assert.ok(app.media.bufferLimit > 60);
  assert.equal(video.paused, true);
  app.media.seconds = 60;
  tick();
  assert.equal(video.paused, false);
});

test("dragging captions saves relative coordinates and keeps text inside viewport", () => {
  const saved = [];
  const host = {append(el){ el.parentElement = this; }};
  const box = {
    children: [], style: {}, offsetWidth: 200, offsetHeight: 50,
    classList: {remove(){}}, setPointerCapture(){},
    getBoundingClientRect: () => ({left:400, top:375, width:200, height:50})
  };
  const env = {
    innerWidth:1000, innerHeight:800, ResizeObserver:class {observe(){}},
    document:{body:host,createElement:()=>box,querySelector:()=>null},
    chrome:{storage:{local:{set:data=>saved.push(data)}}}
  };
  vm.runInNewContext(script,env);
  env.app.ensureSubtitles();
  box.onpointerdown({button:0,clientX:500,clientY:400,preventDefault(){},stopPropagation(){}});
  box.onpointermove({clientX:990,clientY:80});
  box.onlostpointercapture();
  assert.equal(saved[0].subtitlePosition.x,.99);
  assert.equal(saved[0].subtitlePosition.y,.1);
  assert.equal(box.style.left,"900px");
  assert.equal(box.style.top,"80px");
  env.app.settings.enabled=false;
  env.app.applySubtitleStyle();
  assert.equal(box.hidden,true);
});

test("multi-speaker playback waits for late translation and resumes", () => {
  const {app,video,tick} = setup();
  app.settings.multi = true;
  tick();
  video.pause = () => {video.paused = true;};
  video.currentTime = 20;
  app.progress = {ready:17,pending:2,stage:"llm"};
  tick();
  assert.equal(video.paused,true);
  tick();
  assert.equal(video.paused,true);
  app.progress.ready = 25;
  tick();
  assert.equal(video.paused,false);
});

test("disabled slots cannot play buffered dubs after a profile change", () => {
  const {app,tick,played} = setup();
  app.settings.multi = true;
  app.settings.profiles = Array.from({length:8},(_,i)=>({enabled:i<3}));
  app.syncQueue = [4,2].map((id,i)=>({pts_start:i*.01,speaker_turns:[{speakers:[id]}]}));
  tick();
  tick();
  assert.deepEqual(played,[.01]);
});
