"use strict";

const $ = (selector) => document.querySelector(selector);

// All data is inserted as text nodes, never as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function api(path, options) {
  const response = await fetch(`/api/video/${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  }
  return response.json();
}

const clock = (seconds) => `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(1).padStart(4, "0")}`;

// ---------- choosing a file and the batter ----------

const preview = $("#preview");
let point = null; // {x, y, t} with x and y as fractions of the frame
let limits = null;
let uploadsEnabled = false;
let sending = false;

const ASK = "Step 2: pause on a frame where the batter stands clear of others, then click on their body.";

// Analysis can only be started once there is a file and a selected batter.
function updateSend() {
  const file = $("#file").files[0];
  $("#send").disabled = sending || !uploadsEnabled || !file || !point;
  $("#why").textContent = !file ? "Choose a video to begin."
    : !point ? "Analyse is off until you select the batter in the preview."
    : "";
}

function setPoint(value) {
  point = value;
  const marker = $("#marker");
  marker.hidden = !value;
  $("#clearPoint").hidden = !value;
  if (value) {
    marker.style.left = `${value.x * 100}%`;
    marker.style.top = `${value.y * 100}%`;
    $("#hint").textContent = `Batter selected at ${clock(value.t)}. Click again to change.`;
  } else if ($("#file").files[0]) {
    $("#hint").textContent = ASK;
  }
  updateSend();
}

$("#file").addEventListener("change", () => {
  const file = $("#file").files[0];
  $("#uploadMessage").textContent = "";
  if (preview.src) URL.revokeObjectURL(preview.src);
  $("#previewBox").hidden = $("#scrubLabel").hidden = !file;
  if (file) preview.src = URL.createObjectURL(file);
  setPoint(null);
  if (!file) $("#hint").textContent = "Step 1: choose a video.";
});

preview.addEventListener("loadedmetadata", () => {
  const scrub = $("#scrub");
  scrub.max = Number.isFinite(preview.duration) ? preview.duration : 0;
  scrub.value = 0;
});
preview.addEventListener("error", () => {
  $("#previewBox").hidden = $("#scrubLabel").hidden = true;
  setPoint(null);
  $("#hint").textContent = "This browser cannot show this file, so the batter cannot be selected. Convert it to MP4 (H.264) or WebM.";
});
$("#scrub").addEventListener("input", () => {
  preview.currentTime = Number($("#scrub").value);
  setPoint(null);
});
preview.addEventListener("click", (event) => {
  const box = preview.getBoundingClientRect();
  setPoint({
    x: Math.min(1, Math.max(0, (event.clientX - box.left) / box.width)),
    y: Math.min(1, Math.max(0, (event.clientY - box.top) / box.height)),
    t: preview.currentTime,
  });
});
$("#clearPoint").addEventListener("click", () => setPoint(null));

$("#upload").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = $("#file").files[0];
  const message = $("#uploadMessage");
  const fail = (text) => {
    message.textContent = text;
    message.className = "error";
    sending = false;
    updateSend();
  };
  if (!file) return fail("Choose a video first.");
  if (!point) return fail("Select the batter in the preview first.");
  if (limits && file.size > limits.max_upload_mb * 1024 * 1024) {
    return fail(`The file is larger than ${limits.max_upload_mb} MB.`);
  }
  const query = new URLSearchParams({ filename: file.name });
  for (const key of ["x", "y", "t"]) query.set(key, point[key].toFixed(4));

  sending = true;
  updateSend();
  message.className = "";
  const request = new XMLHttpRequest(); // fetch() cannot report upload progress
  request.open("POST", `/api/video/jobs?${query}`);
  request.setRequestHeader("Content-Type", "application/octet-stream");
  request.upload.onprogress = (e) => {
    if (e.lengthComputable) message.textContent = `Uploading ${Math.round((100 * e.loaded) / e.total)}%`;
  };
  request.onerror = () => fail("Upload failed: network error.");
  request.onload = () => {
    let body = {};
    try { body = JSON.parse(request.responseText); } catch { /* not JSON */ }
    if (request.status !== 202) {
      return fail(typeof body.detail === "string" ? body.detail : `Upload failed (${request.status})`);
    }
    message.textContent = "Uploaded. It is now in the queue.";
    sending = false;
    updateSend();
    watched = body.job_id;
    refresh();
  };
  request.send(file);
});

// ---------- jobs ----------

let watched = null; // open this job's result when it finishes
let shown = null;
let timer = null;

function jobRow(job) {
  const state = {
    queued: "Waiting",
    running: `${job.stage} ${Math.round(job.progress * 100)}%`,
    succeeded: "Done",
    failed: `Failed: ${job.error}`,
  }[job.status];
  const cells = [el("strong", {}, job.filename), " ",
    el("span", { className: job.status === "failed" ? "error" : "" }, state), " "];
  if (job.status === "running") cells.push(el("progress", { max: 1, value: job.progress }));
  if (job.status === "succeeded") {
    cells.push(el("button", { type: "button", onclick: () => open(job) }, "View"));
  }
  if (job.status === "failed") {
    cells.push(el("button", {
      type: "button",
      onclick: async () => {
        try {
          await api(`jobs/${job.job_id}/retry`, { method: "POST" });
          watched = job.job_id;
        } catch (error) {
          $("#service").textContent = error.message;
        }
        refresh();
      },
    }, "Retry"));
  }
  return el("p", {}, ...cells);
}

async function refresh() {
  clearTimeout(timer);
  let busy = false;
  try {
    const [status, listed] = await Promise.all([api("status"), api("jobs")]);
    limits = status.limits;
    const problems = [];
    if (!status.uploads_enabled) problems.push("Uploads are disabled on this deployment.");
    else if (!status.worker_running) {
      problems.push("The video worker is not running, so videos will wait. Start: python scripts/video_worker.py");
    }
    if (status.uploads_enabled && !status.models_present) {
      problems.push("Model weights are missing. Run: python scripts/video_setup.py");
    }
    $("#service").textContent = problems.join(" ") ||
      `Ready. Up to ${limits.max_upload_mb} MB and ${limits.max_seconds} seconds per video.`;
    uploadsEnabled = status.uploads_enabled;
    updateSend();

    // Ask for each running job so that one left behind by a dead worker is recovered.
    const jobs = await Promise.all(listed.jobs.map(
      (job) => (job.status === "running" ? api(`jobs/${job.job_id}`) : job)));
    $("#jobs").replaceChildren(...(jobs.length ? jobs.map(jobRow) : [el("p", {}, "No videos yet.")]));
    const done = jobs.find((job) => job.job_id === watched && job.status === "succeeded");
    if (done) {
      watched = null;
      open(done);
    }
    busy = jobs.some((job) => job.status === "queued" || job.status === "running");
  } catch (error) {
    $("#service").textContent = error.message;
  }
  timer = setTimeout(refresh, busy ? 1000 : 5000);
}

// ---------- result ----------

const player = $("#player");
let events = [];
let currentEvent = -1;

async function open(job) {
  shown = job.job_id;
  try {
    const [summary, timeline] = await Promise.all(
      ["summary.json", "timeline.json"].map((name) => fetch(job.artifacts[name]).then((r) => {
        if (!r.ok) throw new Error("The result files are no longer available.");
        return r.json();
      })));
    if (shown !== job.job_id) return;
    events = timeline;
    currentEvent = -1;
    player.src = job.artifacts["annotated.webm"];
    $("#result").hidden = false;
    $("#result-h").textContent = `Result: ${job.filename}`;
    const followed = summary.tracking;
    const losses = [];
    if (followed.lost_before) {
      losses.push(`Before ${clock(followed.followed_from)} it was not followed: ${followed.lost_before.reason}.`);
    }
    if (followed.lost_after) {
      losses.push(`Tracking was lost at ${clock(followed.lost_after.time)}: ${followed.lost_after.reason}. Nothing after that is followed.`);
    }
    $("#batterNote").textContent = (losses.join(" ") ||
      "The selected player was followed through the whole video.") +
      " Identity is not verified: watch the video to check it stays on your batter.";
    $("#batterNote").className = losses.length ? "error" : "";

    const { tracking, pose, video, seconds } = summary;
    $("#measures").replaceChildren(el("p", {},
      `Followed in ${Math.round(tracking.followed_fraction * 100)}% of ${video.frames} frames, ` +
      `from ${clock(tracking.followed_from)} to ${clock(tracking.followed_until)} ` +
      `(${tracking.gaps} short gaps, longest ${tracking.longest_gap_seconds}s). ` +
      `The pose model was confident in ${Math.round(pose.usable_fraction_of_followed * 100)}% of followed frames. ` +
      `Processed in ${seconds.total}s. These are not accuracy measures.`));

    const total = video.frames / video.fps;
    const seek = (time) => { player.currentTime = time; };
    $("#bar").replaceChildren(...events.map((e) => {
      const part = el("span", { className: e.type, title: `${e.label} ${clock(e.start)}`,
        onclick: () => seek(e.start) });
      part.style.width = `${(100 * (e.end - e.start)) / total}%`;
      return part;
    }));
    $("#events").replaceChildren(...events.map((e) =>
      el("li", {}, el("button", { type: "button", onclick: () => seek(e.start) },
        el("span", { className: `swatch ${e.type}` }),
        el("span", {}, `${clock(e.start)} – ${clock(e.end)}`),
        el("span", {}, e.label)))));
    $("#result").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    $("#service").textContent = error.message;
  }
}

player.addEventListener("timeupdate", () => {
  const index = events.findIndex((e) => player.currentTime >= e.start && player.currentTime < e.end);
  if (index === currentEvent) return;
  const buttons = $("#events").querySelectorAll("button");
  buttons[currentEvent]?.removeAttribute("aria-current");
  buttons[index]?.setAttribute("aria-current", "true");
  currentEvent = index;
});

refresh();
