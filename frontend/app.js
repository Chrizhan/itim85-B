(() => {
  "use strict";

  const API = (window.API_BASE || "").replace(/\/$/, "");

  // Order of the three result cards.
  const MODELS = [
    {
      id: "stgan",
      name: "STGAN",
      file: "STGAN_result.png",
      limitation:
        "Learns where to place the pen; the shadow is added by post-processing. " +
        "Needs one white sheet on a darker surface and was tested on one pen.",
    },
    {
      id: "cunet",
      name: "ConditionalUNet",
      file: "ConditionalUNet_result.png",
      limitation:
        "Diffusion model that predicts the pen's placement only; the pen's look and " +
        "shadow are drawn by rules. Slow on CPU (several minutes) and outputs 512 × 512.",
    },
    {
      id: "uformer",
      name: "Uformer-B",
      file: "Uformer-B_result.png",
      limitation:
        "Corrects the pen's colour and lighting, but placement is rule-based and the " +
        "shadow is faint. Results depend on a clean pen cut-out.",
    },
  ];

  const $ = (sel) => document.querySelector(sel);

  const state = {
    files: { pen: null, paper: null },
    urls: { pen: null, paper: null },
    results: {},      // model id -> Blob
    runId: 0,         // ignore results from an earlier run after "New images"
  };

  // ---------------------------------------------------------------- upload ---

  const inputs = { pen: $("#pen-input"), paper: $("#paper-input") };
  const previews = { pen: $("#pen-preview"), paper: $("#paper-preview") };

  document.querySelectorAll("[data-pick]").forEach((el) => {
    const open = () => inputs[el.dataset.pick].click();
    el.addEventListener("click", open);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
    });
  });

  Object.entries(inputs).forEach(([kind, input]) => {
    input.addEventListener("change", () => {
      const file = input.files && input.files[0];
      if (!file) return;
      if (!file.type.startsWith("image/")) {
        alert("Please choose an image file (PNG or JPEG).");
        input.value = "";
        return;
      }
      if (state.urls[kind]) URL.revokeObjectURL(state.urls[kind]);
      state.files[kind] = file;
      state.urls[kind] = URL.createObjectURL(file);

      const box = previews[kind];
      box.innerHTML = "";
      const img = document.createElement("img");
      img.src = state.urls[kind];
      img.alt = `${kind} image preview`;
      box.appendChild(img);
      box.classList.add("has-image");
      box.title = "Click to choose a different image";
      updateGenerateButton();
    });
  });

  function updateGenerateButton() {
    const ready = state.files.pen && state.files.paper;
    $("#generate-btn").disabled = !ready;
    $("#generate-note").textContent = ready
      ? "Ready. The three models run at the same time."
      : !state.files.pen && !state.files.paper
        ? "Upload both images to start."
        : `Now upload the ${state.files.pen ? "paper" : "pen"} image.`;
  }

  // -------------------------------------------------------------- generate ---

  $("#generate-btn").addEventListener("click", () => {
    if (!state.files.pen || !state.files.paper) return;
    showResults();
  });

  function showResults() {
    const runId = ++state.runId;
    state.results = {};
    $("#download-btn").disabled = true;
    $("#upload-screen").hidden = true;
    $("#result-screen").hidden = false;
    window.scrollTo({ top: 0 });

    const grid = $("#results");
    grid.innerHTML = "";
    const tpl = $("#card-template");

    MODELS.forEach((m) => {
      const card = tpl.content.firstElementChild.cloneNode(true);
      card.dataset.model = m.id;
      card.querySelector(".model-name").textContent = m.name;
      card.querySelector(".limitation span").textContent = m.limitation;
      card.querySelector("img").alt = `${m.name} result`;
      grid.appendChild(card);
      runModel(m, card, runId);
    });
  }

  function setStatus(card, text, cls) {
    card.querySelector(".status-text").textContent = text;
    if (cls) card.classList.add(cls);
  }

  async function runModel(model, card, runId) {
    const form = new FormData();
    form.append("pen", state.files.pen);
    form.append("paper", state.files.paper);

    try {
      setStatus(card, "Generating…");
      const blob = model.id === "cunet"
        ? await runDiffusionJob(form, card, runId)
        : await postForImage(`/${model.id}`, form);
      if (runId !== state.runId) return;
      showImage(model, card, blob);
    } catch (err) {
      if (runId !== state.runId) return;
      setStatus(card, `Could not generate: ${err.message}`, "error");
    }
  }

  async function postForImage(path, form) {
    const r = await fetch(API + path, { method: "POST", body: form });
    if (!r.ok) throw new Error(await errorText(r));
    return r.blob();
  }

  async function runDiffusionJob(form, card, runId) {
    const r = await fetch(`${API}/cunet`, { method: "POST", body: form });
    if (!r.ok) throw new Error(await errorText(r));
    const { job_id } = await r.json();
    const started = Date.now();

    while (true) {
      await sleep(4000);
      if (runId !== state.runId) throw new Error("cancelled");
      const s = await fetch(`${API}/jobs/${job_id}`);
      if (!s.ok) throw new Error(await errorText(s));
      const job = await s.json();
      if (job.status === "error") throw new Error(job.error || "model error");
      if (job.status === "done") {
        const img = await fetch(API + job.image_url);
        if (!img.ok) throw new Error(await errorText(img));
        return img.blob();
      }
      const secs = Math.round((Date.now() - started) / 1000);
      const elapsed = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
      setStatus(card,
        `${job.status === "queued" ? "Waiting in queue" : "Running 500 diffusion steps"} · ` +
        `${elapsed} elapsed\nThis model usually takes several minutes on the server.`);
    }
  }

  async function errorText(r) {
    try {
      const data = await r.json();
      return typeof data.detail === "string" ? data.detail : `server error ${r.status}`;
    } catch {
      return `server error ${r.status}`;
    }
  }

  function showImage(model, card, blob) {
    state.results[model.id] = blob;
    const img = card.querySelector("img");
    img.src = URL.createObjectURL(blob);
    img.hidden = false;
    img.title = "Click to enlarge";
    img.onclick = () => openViewer(`${model.name} result`, img.src);
    card.classList.add("done");
    $("#download-btn").disabled = false;
  }

  // ---------------------------------------------------- previews and viewer ---

  const viewer = $("#viewer");

  function openViewer(title, src) {
    $("#viewer-title").textContent = title;
    $("#viewer-img").src = src;
    viewer.showModal();
  }

  viewer.addEventListener("click", (e) => { if (e.target === viewer) viewer.close(); });

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const kind = btn.dataset.view;
      openViewer(kind === "pen" ? "Pen image" : "Paper image", state.urls[kind]);
    });
  });

  // -------------------------------------------------------------- download ---

  $("#download-btn").addEventListener("click", async () => {
    const ready = MODELS.filter((m) => state.results[m.id]);
    if (ready.length < MODELS.length &&
        !confirm(`${MODELS.length - ready.length} result(s) are not finished yet. Download the ${ready.length} that are ready?`)) {
      return;
    }
    for (const m of ready) {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(state.results[m.id]);
      a.download = m.file;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      await sleep(400); // browsers may block several downloads fired at the same instant
    }
  });

  // ------------------------------------------------------------ new images ---

  $("#new-btn").addEventListener("click", () => {
    state.runId++; // stop waiting for any running job
    $("#result-screen").hidden = true;
    $("#upload-screen").hidden = false;
    updateGenerateButton();
  });

  const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
})();
