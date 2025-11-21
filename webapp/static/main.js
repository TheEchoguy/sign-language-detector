// webapp/static/main.js
const socket = io();

// DOM elements
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");

const startBtn = document.getElementById("startCam");
const stopBtn = document.getElementById("stopCam");
const autoStreamToggle = document.getElementById("autoStreamToggle");
const streamIntervalInput = document.getElementById("streamInterval");
const fpsDisplay = document.getElementById("fps");
const predictionText = document.getElementById("prediction");
const confBar = document.getElementById("confBar");

const labelSelect = document.getElementById("labelSelect");
const collectBtn = document.getElementById("collectBtn");
const autoCollectToggle = document.getElementById("autoCollectToggle");
const autoCollectTarget = document.getElementById("autoCollectTarget");

const refreshStatsBtn = document.getElementById("refreshStats");
const datasetStatsDiv = document.getElementById("datasetStats");

const retrainBtn = document.getElementById("retrainBtn");
const cancelRetrainBtn = document.getElementById("cancelRetrainBtn");
const retrainLog = document.getElementById("retrainLog");
const retrainEpochs = document.getElementById("retrainEpochs");

let stream = null;
let streamTimer = null;
let lastFrameTime = 0;
let fps = 0;
let autoCollectInterval = null;

// start camera
async function startCamera() {
    if (stream) return;
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960, height:720 }, audio: false });
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
}

// stop camera
function stopCamera() {
    if (!stream) return;
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    video.pause();
    video.srcObject = null;
    clearInterval(streamTimer);
    streamTimer = null;
    autoStreamToggle.innerText = "Auto Stream: OFF";
}

// capture frame and return base64 jpeg (resized)
function captureFrame(w = 320, h = 240, quality = 0.6) {
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const c = canvas.getContext("2d");
    c.drawImage(video, 0, 0, w, h);
    return canvas.toDataURL("image/jpeg", quality);
}

// draw overlay text
function drawOverlay(text, prob) {
    ctx.clearRect(0,0,overlay.width, overlay.height);
    ctx.font = "bold 36px Arial";
    ctx.fillStyle = "rgba(16,185,129,0.9)";
    ctx.fillText(text, 20, 50);
    // confidence bar width
    const pct = Math.max(0, Math.min(1, prob || 0));
    confBar.style.width = `${Math.round(pct * 100)}%`;
}

// handle prediction from server
socket.on("prediction", (data) => {
    if (data.error) {
        predictionText.innerText = "ERR";
        drawOverlay("—", 0);
        return;
    }
    const label = data.label || "—";
    const prob = data.prob || 0;
    predictionText.innerText = `${label} (${prob.toFixed(2)})`;
    drawOverlay(label, prob);
});

// collect_result
socket.on("collect_result", (d) => {
    alert(d.msg || JSON.stringify(d));
});

// retrain logs
socket.on("retrain_log", (obj) => {
    retrainLog.innerText += obj.line + "\n";
    retrainLog.scrollTop = retrainLog.scrollHeight;
});
socket.on("retrain_done", (obj) => {
    retrainLog.innerText += "Retrain finished. OK: " + JSON.stringify(obj) + "\n";
    retrainLog.scrollTop = retrainLog.scrollHeight;
    // optionally refresh dataset stats
    refreshStats();
});

// fps calc helper
function updateFPS() {
    const now = performance.now();
    if (lastFrameTime) {
        const dt = now - lastFrameTime;
        fps = Math.round(1000 / dt);
        fpsDisplay.innerText = fps;
    }
    lastFrameTime = now;
}

// send a frame for prediction (one-off)
function sendFrame() {
    if (!stream) return;
    const b64 = captureFrame(320,240,0.6);
    socket.emit("frame", { image: b64 });
    updateFPS();
}

// auto stream
function startAutoStream() {
    if (!stream) return alert("Start camera first");
    if (streamTimer) return;
    autoStreamToggle.innerText = "Auto Stream: ON";
    const interval = parseInt(streamIntervalInput.value || "200");
    streamTimer = setInterval(() => {
        const b64 = captureFrame(320,240,0.5);
        socket.emit("frame", { image: b64 });
        updateFPS();
    }, interval);
}

function stopAutoStream() {
    if (streamTimer) {
        clearInterval(streamTimer);
        streamTimer = null;
    }
    autoStreamToggle.innerText = "Auto Stream: OFF";
}

// dataset stats
async function refreshStats() {
    try {
        const res = await fetch("/api/stats");
        const json = await res.json();
        let html = "<ul class='text-sm'>";
        for (const k of Object.keys(json)) {
            html += `<li>${k}: ${json[k]}</li>`;
        }
        html += "</ul>";
        datasetStatsDiv.innerHTML = html;
    } catch (e) {
        datasetStatsDiv.innerText = "Failed to fetch stats";
    }
}

// auto-collect until target
function startAutoCollect() {
    if (!stream) return alert("Start camera first");
    const target = parseInt(autoCollectTarget.value || "300");
    const label = labelSelect.value;
    autoCollectInterval = setInterval(async () => {
        // ask server for current count to know when to stop
        const res = await fetch("/api/stats");
        const stats = await res.json();
        const current = stats[label] || 0;
        if (current >= target) {
            clearInterval(autoCollectInterval);
            autoCollectInterval = null;
            alert(`Auto-collection finished for ${label}`);
            refreshStats();
            return;
        }
        const b64 = captureFrame(640,480,0.9);
        socket.emit("collect", { label: label, image: b64 });
    }, 300); // collect every 300ms
}

// stop auto-collect
function stopAutoCollect() {
    if (autoCollectInterval) {
        clearInterval(autoCollectInterval);
        autoCollectInterval = null;
    }
}

// retrain request
function startRetrain() {
    const epochs = parseInt(retrainEpochs.value || "80");
    retrainLog.innerText = "";
    socket.emit("retrain", { epochs: epochs });
}

// cancel retrain
function cancelRetrain() {
    socket.emit("cancel_retrain", {});
}

// UI wiring
startBtn.onclick = () => startCamera();
stopBtn.onclick = () => stopCamera();

autoStreamToggle.onclick = () => {
    if (!stream) return alert("Start camera first");
    if (streamTimer) stopAutoStream(); else startAutoStream();
};

document.getElementById("sendFrame").onclick = () => sendFrame();

collectBtn.onclick = () => {
    if (!stream) return alert("Start camera first");
    const label = labelSelect.value;
    const b64 = captureFrame(640,480,0.9);
    socket.emit("collect", { label: label, image: b64 });
};

refreshStatsBtn.onclick = () => refreshStats();

autoCollectToggle.onchange = (e) => {
    if (e.target.checked) startAutoCollect(); else stopAutoCollect();
};

retrainBtn.onclick = () => startRetrain();
cancelRetrainBtn.onclick = () => cancelRetrain();

// initialize stats on load
refreshStats();
