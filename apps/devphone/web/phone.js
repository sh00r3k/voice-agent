// Browser phone: places a call through the dev telephony and streams audio to the voice worker.
const button = document.querySelector("#call");
const status = document.querySelector("#status");
const timer = document.querySelector("#timer");
const meter = document.querySelector("#meter span");
const log = document.querySelector("#log");
const demo = document.querySelector("#demo");

let call = null;

function say(text, kind = "") {
  status.textContent = text;
  status.dataset.kind = kind;
}

function note(text) {
  const item = document.createElement("li");
  item.textContent = `${new Date().toLocaleTimeString()} · ${text}`;
  log.prepend(item);
}

function toBase64(buffer) {
  let binary = "";
  const bytes = new Uint8Array(buffer);
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

function fromBase64(text) {
  const binary = atob(text);
  const pcm = new Int16Array(binary.length / 2);
  for (let i = 0; i < pcm.length; i++) {
    pcm[i] = binary.charCodeAt(2 * i) | (binary.charCodeAt(2 * i + 1) << 8);
  }
  return pcm;
}

class Player {
  constructor(context) {
    this.context = context;
    this.next = 0;
    this.sources = new Set();
  }

  play(pcm) {
    const buffer = this.context.createBuffer(1, pcm.length, 8000);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const at = Math.max(this.context.currentTime + 0.02, this.next);
    source.start(at);
    this.next = at + buffer.duration;
    this.sources.add(source);
    source.onended = () => this.sources.delete(source);
  }

  // Barge-in: the worker asks to drop what has not been played yet.
  clear() {
    for (const source of this.sources) source.stop();
    this.sources.clear();
    this.next = 0;
  }
}

async function start() {
  button.disabled = true;
  say("Набираем…");
  let answer;
  try {
    const response = await fetch("/api/call", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ demo: demo.value }),
    });
    answer = await response.json();
    if (!response.ok) throw new Error(answer.detail || response.status);
  } catch (error) {
    say(`Не дозвонились: ${error.message}`, "error");
    button.disabled = false;
    return;
  }
  if (answer.action !== "connect") {
    const reason = answer.reason || answer.action;
    say(answer.action === "transfer" ? "Линия занята — звонок ушёл бы человеку" : `Сброс: ${reason}`, "error");
    note(`ответ API: ${JSON.stringify(answer)}`);
    button.disabled = false;
    return;
  }

  const context = new AudioContext();
  await context.audioWorklet.addModule("/static/capture.js");
  const microphone = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const source = context.createMediaStreamSource(microphone);
  const capture = new AudioWorkletNode(context, "capture-8k");
  const analyser = context.createAnalyser();
  source.connect(capture);
  source.connect(analyser);

  const url = new URL(answer.url, location.href);
  if (url.protocol === "http:") url.protocol = "ws:";
  if (url.protocol === "https:") url.protocol = "wss:";
  url.searchParams.set("token", answer.token);
  const socket = new WebSocket(url);
  const player = new Player(context);
  call = {
    context, microphone, socket, player, id: answer.provider_call_id, demo: demo.value,
    startedAt: Date.now(),
  };

  capture.port.onmessage = ({ data }) => {
    if (socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ event: "media", audio: toBase64(data) }));
    }
  };
  socket.onopen = () => {
    say("Разговор идёт", "live");
    note(`соединение с воркером, звонок ${answer.call_id}`);
    button.textContent = "Положить трубку";
    button.dataset.live = "true";
    button.disabled = false;
  };
  socket.onmessage = ({ data }) => {
    const event = JSON.parse(data);
    if (event.event === "media") player.play(fromBase64(event.audio));
    else if (event.event === "clear") player.clear();
  };
  socket.onclose = (event) => {
    note(`воркер закрыл соединение (${event.code})`);
    finish("Звонок завершён");
  };

  const levels = new Uint8Array(analyser.fftSize);
  const tick = () => {
    if (!call) return;
    analyser.getByteTimeDomainData(levels);
    let peak = 0;
    for (const v of levels) peak = Math.max(peak, Math.abs(v - 128));
    meter.style.width = `${Math.min(100, peak * 1.6)}%`;
    const seconds = Math.floor((Date.now() - call.startedAt) / 1000);
    timer.textContent = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
    requestAnimationFrame(tick);
  };
  tick();
}

async function finish(text) {
  if (!call) return;
  const current = call;
  call = null;
  if (current.socket.readyState === WebSocket.OPEN) {
    current.socket.send(JSON.stringify({ event: "stop" }));
    current.socket.close();
  }
  current.microphone.getTracks().forEach((track) => track.stop());
  await current.context.close();
  fetch("/api/hangup", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ call_id: current.id, demo: current.demo }),
  }).catch(() => {});
  meter.style.width = "0";
  button.textContent = "Позвонить";
  delete button.dataset.live;
  button.disabled = false;
  say(text);
}

button.addEventListener("click", () => (call ? finish("Вы положили трубку") : start()));
