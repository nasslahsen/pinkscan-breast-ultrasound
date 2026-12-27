// Behaviour of the static website: theme, menu, charts, the threshold explorer and the model.
// The markup and the texts come from scripts/build_site.py. Uploaded images stay in this page.

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const DATA = JSON.parse($("#data").textContent);
const marker = $(".ps-theme-marker");
const isDark = () => marker.classList.contains("ps-theme-dark");

/* Theme and menu */

const themeButton = $("#theme");
const labelTheme = () => {
  $("p", themeButton).textContent = themeButton.dataset[isDark() ? "light" : "dark"];
};
themeButton.addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  marker.className = `ps-theme-marker ps-theme-${next}`;
  try {
    localStorage.theme = next;
  } catch {
    // Private browsing: the choice lasts until the page closes.
  }
  labelTheme();
  drawCharts();
});
labelTheme();

const menu = $(".web-menu");
menu.addEventListener("click", () => {
  const open = menu.getAttribute("aria-expanded") !== "true";
  menu.setAttribute("aria-expanded", open);
});

/* Charts */

async function drawCharts() {
  const charts = $$(".stPlotlyChart");
  if (!charts.length) return;
  if (!window.Plotly) await loadScript("/assets/vendor/plotly-cartesian.min.js");
  charts.forEach((chart, index) => {
    chart.light ??= JSON.parse($("script", chart).textContent);
    const figure = structuredClone(isDark() ? DATA.darkCharts[index] : chart.light);
    window.Plotly.react(chart, figure.data, figure.layout, {
      displayModeBar: false,
      responsive: true,
    });
  });
}

const scripts = {};
function loadScript(src) {
  scripts[src] ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.onload = resolve;
    script.onerror = () => reject(new Error(`could not load ${src}`));
    document.head.append(script);
  });
  return scripts[src];
}

/* Sliders: the value follows the handle */

function bindSlider(input, format, onInput) {
  const output = input.parentElement.querySelector("output");
  const update = () => {
    const share = (input.value - input.min) / (input.max - input.min);
    input.parentElement.style.setProperty("--share", share);
    output.textContent = format(Number(input.value));
    onInput?.(Number(input.value));
  };
  input.addEventListener("input", update);
  update();
}

const percent = (value) => `${(100 * value).toFixed(1)}%`;

/* Performance page: recount the test set at the chosen threshold */

function explorer() {
  const card = $(".st-key-ps-card-explore");
  const lanes = $$(".ps-strip-lane", card);
  const line = $(".ps-strip-threshold", card);
  const facts = $$(".ps-facts strong", card);
  const scores = { malignant: [], benign: [] };
  for (const [label, score] of DATA.scores) scores[label].push(score);
  scores.malignant.sort((a, b) => a - b);
  scores.benign.sort((a, b) => a - b);
  const above = (label, threshold) => scores[label].filter((s) => s >= threshold).length;

  bindSlider(
    $("input[type=range]", card),
    (value) => value.toFixed(3),
    (threshold) => {
      ["malignant", "benign"].forEach((label, lane) => {
        $$("i", lanes[lane]).forEach((dot, index) => {
          dot.classList.toggle("on", scores[label][index] >= threshold);
        });
      });
      line.style.left = `${threshold * 100}%`;
      $("span", line).textContent = threshold.toFixed(3);
      const found = above("malignant", threshold);
      const flagged = above("benign", threshold);
      facts[0].textContent = percent(found / scores.malignant.length);
      facts[1].textContent = percent(1 - flagged / scores.benign.length);
      facts[2].textContent = scores.malignant.length - found;
      facts[3].textContent = flagged;
    },
  );
}

/* The model */

let model;
function loadModel() {
  model ??= (async () => {
    const [ort, head] = await Promise.all([
      import("/assets/vendor/ort.wasm.min.mjs"),
      fetch("/assets/model.json").then((response) => response.json()),
    ]);
    ort.env.wasm.wasmPaths = "/assets/vendor/";
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create("/assets/backbone.onnx");
    return { ort, session, head };
  })();
  model.catch(() => {
    model = undefined; // let the visitor try again
  });
  return model;
}

// Weights of a bilinear resize that averages when shrinking, as Pillow does it.
function resizeWeights(from, to) {
  const scale = from / to;
  const support = Math.max(scale, 1);
  return Array.from({ length: to }, (_, i) => {
    const centre = (i + 0.5) * scale;
    const start = Math.max(Math.trunc(centre - support + 0.5), 0);
    const end = Math.min(Math.trunc(centre + support + 0.5), from);
    const weights = [];
    for (let x = start; x < end; x++) {
      weights.push(Math.max(0, 1 - Math.abs((x + 0.5 - centre) / support)));
    }
    const total = weights.reduce((a, b) => a + b, 0);
    return { start, weights: weights.map((w) => w / total) };
  });
}

// Pillow resizes 8-bit images with 22-bit integer weights. Doing the same gives the model
// the pixels it was trained and tested on.
const UNIT = 2 ** 22;
const toByte = (sum) => Math.min(255, Math.max(0, Math.floor((sum + UNIT / 2) / UNIT)));

function resize(source, width, height, channels, stride, toWidth, toHeight, bytes) {
  const middle = new Float32Array(toWidth * height * channels);
  const out = new Float32Array(toWidth * toHeight * channels);
  const round = bytes ? toByte : (value) => value;
  const plan = (from, to) =>
    resizeWeights(from, to).map(({ start, weights }) => ({
      start,
      weights: bytes ? weights.map((w) => Math.floor(w * UNIT + 0.5)) : weights,
    }));
  const columns = plan(width, toWidth);
  const lines = plan(height, toHeight);
  for (let y = 0; y < height; y++) {
    columns.forEach(({ start, weights }, x) => {
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (let k = 0; k < weights.length; k++) {
          sum += weights[k] * source[(y * width + start + k) * stride + c];
        }
        middle[(y * toWidth + x) * channels + c] = round(sum);
      }
    });
  }
  lines.forEach(({ start, weights }, y) => {
    for (let x = 0; x < toWidth * channels; x++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) {
        sum += weights[k] * middle[(start + k) * toWidth * channels + x];
      }
      out[y * toWidth * channels + x] = round(sum);
    }
  });
  return out;
}

function drawn(image, width = image.width, height = image.height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.drawImage(image, 0, 0, width, height);
  return context;
}

async function analyse(image) {
  const { ort, session, head } = await loadModel();
  const { width, height } = image;
  const pixels = drawn(image).getImageData(0, 0, width, height).data;
  const input = resize(pixels, width, height, 3, 4, head.size, head.size, true);
  const tensor = new ort.Tensor("float32", input, [1, head.size, head.size, 3]);
  const { features } = await session.run({ [session.inputNames[0]]: tensor });
  const [, rows, columns, channels] = features.dims;

  // Evidence for "malignant" in each cell; its mean plus the bias is the logit.
  const evidence = new Float32Array(rows * columns);
  for (let cell = 0; cell < evidence.length; cell++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += features.data[cell * channels + c] * head.weights[c];
    evidence[cell] = sum;
  }
  const logit = evidence.reduce((a, b) => a + b, 0) / evidence.length + head.bias;
  const score = 1 / (1 + Math.exp(-logit));
  const cam = (sign) => {
    const map = evidence.map((value) => Math.max(0, sign * value));
    const peak = Math.max(...map);
    return peak > 0 ? { map: map.map((value) => value / peak), rows, columns } : null;
  };
  return {
    score,
    label: score >= DATA.threshold ? "malignant" : "benign",
    cams: { malignant: cam(1), benign: cam(-1) },
    turbo: head.turbo,
    maxSide: head.maxOverlaySide,
  };
}

function overlay(image, result, target, strength) {
  const shrink = Math.min(1, result.maxSide / Math.max(image.width, image.height));
  const width = Math.round(image.width * shrink);
  const height = Math.round(image.height * shrink);
  const context = drawn(image, width, height);
  const cam = result.cams[target];
  if (!cam) return context.canvas;
  const heat = resize(cam.map, cam.columns, cam.rows, 1, 1, width, height, false);
  const picture = context.getImageData(0, 0, width, height);
  for (let i = 0; i < heat.length; i++) {
    const colour = 3 * Math.min(255, Math.trunc(Math.min(1, Math.max(0, heat[i])) * 256));
    for (let c = 0; c < 3; c++) {
      const base = picture.data[4 * i + c];
      picture.data[4 * i + c] = base + strength * (result.turbo[colour + c] - base);
    }
  }
  context.putImageData(picture, 0, 0);
  return context.canvas;
}

/* Try the model */

function tryPage() {
  const view = $("#view");
  const text = DATA.text;
  const history = [];
  let choice = "malignant_02.png";
  let current = null; // { image, name, known }
  const className = (label) => text[`class_${label}`];
  const capital = (word) => word[0].toUpperCase() + word.slice(1);
  const fill = (key, values) =>
    Object.entries(values).reduce((s, [name, v]) => s.replace(`{${name}}`, v), text[key]);

  function show(name) {
    view.replaceChildren($(`#view-${name}`).content.cloneNode(true));
  }

  function showHistory() {
    // The result view ends with the session table and its buttons.
    const table = $(".ps-table-wrap", view);
    const actions = table && $('[data-kind="csv"]', view);
    if (!table) return;
    $("tbody", table).replaceChildren(
      ...[...history].reverse().map((entry) => {
        const row = document.createElement("tr");
        const cells = [entry.time, entry.name, entry.score.toFixed(3), ""];
        cells.forEach((cell, index) => {
          const td = document.createElement("td");
          td.textContent = cell;
          if (index === 2) td.className = "ps-num";
          row.append(td);
        });
        const pill = document.createElement("span");
        pill.className = `ps-pill ${entry.label}`;
        pill.textContent = className(entry.label);
        row.lastChild.append(pill);
        return row;
      }),
    );
    actions.addEventListener("click", saveCsv);
    $(".stButton button", actions.closest('[data-testid="stHorizontalBlock"]')).addEventListener(
      "click",
      () => {
        history.length = 0;
        for (const part of sessionParts()) part.remove();
      },
    );
  }

  // Title, table and buttons of the session log: the last three blocks of the view.
  const sessionParts = () => {
    const parts = [...view.children];
    const start = parts.findIndex((part) => $(".ps-table-wrap", part));
    return start < 0 ? [] : parts.slice(start - 1);
  };

  /** Copy the session log from the result view under an input view. */
  function appendHistory() {
    if (!history.length) return;
    const parts = [...$("#view-result").content.children];
    const start = parts.findIndex((part) => part.querySelector(".ps-table-wrap"));
    view.append(...parts.slice(start - 1).map((part) => part.cloneNode(true)));
    showHistory();
  }

  function showInput(source) {
    show(source);
    const run = $(".st-key-ps-run button", view);
    const frame = $(".st-key-ps-frame-preview", view);
    $$('.st-key-image_source button', view).forEach((button, index) => {
      const target = index === 0 ? "sample" : "upload";
      button.addEventListener("click", () => {
        if (target !== source) showInput(target);
      });
    });
    current = null;
    run.disabled = true;

    function preview(image, name, known) {
      current = { image, name, known };
      run.disabled = false;
      const picture = drawn(image).canvas;
      const holder = document.createElement("div");
      holder.dataset.testid = "stImage";
      holder.append(picture);
      frame.replaceChildren(holder);
    }

    if (source === "sample") sampleGallery(preview);
    else uploader(preview, run, frame);
    run.addEventListener("click", () => start(run));
    appendHistory();
  }

  function sampleGallery(preview) {
    const cells = $$('[class*="st-key-ps-sample-"]', view);
    const pick = async (index) => {
      const sample = DATA.samples[index];
      choice = sample.file;
      cells.forEach((cell, i) => {
        cell.className = `st-key-ps-sample-${i === index ? "on" : "off"}-${i}`;
      });
      const response = await fetch(`/assets/samples/${sample.file}`);
      const image = await createImageBitmap(await response.blob());
      if (choice === sample.file) preview(image, sample.file, sample.label);
    };
    cells.forEach((cell, index) => {
      const { file, label } = DATA.samples[index];
      const picture = $("img", cell);
      picture.src = `/assets/samples/${file}`;
      picture.alt = className(label);
      $("button", cell).addEventListener("click", () => pick(index));
    });
    pick(DATA.samples.findIndex((sample) => sample.file === choice));
  }

  function uploader(preview, run, frame) {
    const zone = $('[data-testid="stFileUploaderDropzone"]', view);
    const alert = $('[data-testid="stAlert"]', view);
    const empty = frame.innerHTML;
    const accept = async (file) => {
      if (!file) return;
      const result = await readImage(file);
      alert.hidden = !result.error;
      if (result.error) {
        alert.firstElementChild.textContent = text[result.error];
        current = null;
        run.disabled = true;
        frame.innerHTML = empty;
      } else {
        preview(result.image, file.name, null);
      }
    };
    $("input", zone).addEventListener("change", (event) => accept(event.target.files[0]));
    zone.addEventListener("dragover", (event) => {
      event.preventDefault();
      zone.classList.add("over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("over"));
    zone.addEventListener("drop", (event) => {
      event.preventDefault();
      zone.classList.remove("over");
      accept(event.dataTransfer.files[0]);
    });
  }

  async function readImage(file) {
    if (file.size > DATA.maxBytes) return { error: "error_too_large" };
    if (!["image/png", "image/jpeg"].includes(file.type)) return { error: "error_not_an_image" };
    try {
      const image = await createImageBitmap(file);
      if (Math.min(image.width, image.height) < DATA.minSide) return { error: "error_too_small" };
      return { image };
    } catch {
      return { error: "error_not_an_image" };
    }
  }

  async function start(run) {
    const { image, name, known } = current;
    const label = $("p", run);
    run.disabled = true;
    run.classList.add("busy");
    label.textContent = text.web_running;
    try {
      await new Promise((resolve) => setTimeout(resolve, 30)); // paint the label first
      const result = await analyse(image);
      const time = new Date().toLocaleTimeString("fr-FR");
      history.push({ time, name, score: result.score, label: result.label });
      showResult(image, name, known, result);
    } catch (error) {
      console.error(error);
      run.disabled = false;
      run.classList.remove("busy");
      label.textContent = text.run_model;
      let note = $(".web-error", view);
      if (!note) {
        note = document.createElement("div");
        note.className = "web-error";
        note.setAttribute("role", "alert");
        run.after(note);
      }
      note.textContent = text.web_failed;
    }
  }

  function showResult(image, name, known, result) {
    show("result");
    const { label, score } = result;
    $(".st-key-ps-frame-image img", view).replaceWith(drawn(image).canvas);
    const holder = $(".st-key-ps-frame-gradcam [data-testid=stImage]", view);
    let target = label;
    let strength = 0.45;
    const redraw = () => {
      holder.replaceChildren(overlay(image, result, target, strength));
      if (!result.cams[target]) {
        const note = document.createElement("p");
        note.textContent = text.gradcam_empty;
        holder.append(note);
      }
    };

    const options = $$(".st-key-evidence button", view);
    const select = () =>
      options.forEach((button, index) => {
        button.setAttribute("aria-checked", ["benign", "malignant"][index] === target);
      });
    options.forEach((button, index) => {
      button.addEventListener("click", () => {
        target = ["benign", "malignant"][index];
        select();
        redraw();
      });
    });
    select();
    bindSlider(
      $(".st-key-strength input", view),
      (value) => `${value}%`,
      (value) => {
        strength = value / 100;
        redraw();
      },
    );

    const panel = $(".ps-result", view);
    panel.className = `ps-result ${label}`;
    $(".ps-result-class", panel).textContent = capital(className(label));
    const rows = $$(".ps-row", panel);
    $("strong", rows[0]).textContent = score.toFixed(3);
    if (known) {
      const key = known === label ? "result_label_match" : "result_label_mismatch";
      $("strong", rows[2]).textContent = fill(key, { label: className(known) });
    } else {
      rows[2].remove();
    }
    const mark = $(".ps-strip-mark", view);
    mark.className = `ps-strip-mark ${score > 0.5 ? "left" : "right"}`;
    mark.style.left = `${score * 100}%`;
    $("span", mark).textContent = fill("strip_marker", { score: score.toFixed(3) });

    $('[data-kind="pdf"] button', view).addEventListener("click", () =>
      savePdf(image, name, result),
    );
    const buttons = $$('[data-testid="stColumn"] .stButton button', view);
    buttons.at(-1).addEventListener("click", () => {
      showInput(known ? "sample" : "upload");
      scrollTo({ top: 0 });
    });
    showHistory();
    scrollTo({ top: 0 });
  }

  function saveCsv() {
    const quote = (cell) => (/[",\n]/.test(cell) ? `"${cell.replaceAll('"', '""')}"` : cell);
    const lines = [
      [text.col_time, text.col_image, text.col_score, text.col_output],
      ...history.map((e) => [e.time, e.name, e.score.toFixed(3), className(e.label)]),
    ];
    const csv = `\ufeff${lines.map((line) => line.map(quote).join(",")).join("\n")}\n`;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    link.download = "pinkscan_session.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  // The same one-page report as pinkscan/app/report.py.
  async function savePdf(image, name, result) {
    await loadScript("/assets/vendor/jspdf.umd.min.js");
    const pdf = new window.jspdf.jsPDF({ format: "a4" });
    const margin = 15;
    const width = 180;
    let y = 20;
    const write = (content, size, style = "normal", line = 5.5) => {
      pdf.setFont("helvetica", style).setFontSize(size);
      const lines = pdf.splitTextToSize(content, width);
      pdf.text(lines, margin, y);
      y += lines.length * line;
    };
    write(text.pdf_title, 15, "bold", 8);
    pdf.setFont("helvetica", "bold").setFontSize(10);
    const notice = pdf.splitTextToSize(text.pdf_disclaimer, width - 6);
    const noticeHeight = notice.length * 5.5 + 4;
    pdf.setFillColor(255, 235, 238).rect(margin, y - 2, width, noticeHeight, "FD");
    pdf.text(notice, margin + 3, y + 4);
    y += noticeHeight + 6;
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const date = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
    write(`${text.pdf_generated}: ${date} ${pad(now.getHours())}:${pad(now.getMinutes())}`, 10);
    write(`${text.pdf_image}: ${name}`, 10);
    write(`${text.pdf_model}: MobileNetV2, ONNX Runtime Web`, 10);
    y += 1;
    const pictureWidth = Math.min(85, (100 * image.width) / image.height);
    const pictureHeight = (pictureWidth * image.height) / image.width;
    const place = (canvas, x) =>
      pdf.addImage(canvas.toDataURL("image/jpeg", 0.92), "JPEG", x, y, pictureWidth, pictureHeight);
    place(drawn(image).canvas, margin);
    if (result.cams[result.label]) place(overlay(image, result, result.label, 0.45), margin + 95);
    y += pictureHeight + 10;
    write(`${text.result_class}: ${className(result.label)}`, 11, "bold", 7);
    const score = `${text.result_score}: ${result.score.toFixed(3)}`;
    write(`${score}    ${text.result_threshold}: ${DATA.threshold.toFixed(3)}`, 10);
    write(text.pdf_performance, 10);
    y += 2;
    write(text.pdf_gradcam_note, 10);
    pdf.save("pinkscan_research_output.pdf");
  }

  showInput("sample");
  loadModel().catch(() => {}); // start early; an error is shown when the model is run
}

drawCharts();
if (document.body.dataset.page === "performance") explorer();
if (document.body.dataset.page === "analyze") tryPage();
document.documentElement.dataset.ready = "true";
