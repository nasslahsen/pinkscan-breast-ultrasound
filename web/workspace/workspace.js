// The workspace: choose a scan, read its score and look at the squares that counted.
// The model runs here, in the visitor's browser, so an opened image is never sent anywhere.

import { analyse, drawn, loadModel, overlay } from "/assets/model.js";

const $ = (id) => document.getElementById(id);
const DATA = JSON.parse($("data").textContent);
const french = document.documentElement.lang === "fr";
const TEXT = {
  en: {
    heading: "PinkScan workspace",
    results: "Results",
    about: "About",
    open: "Open an image",
    savePicture: "Save picture",
    saveReport: "PDF report",
    library: "Scans",
    dropHint: "You can also drop a PNG or JPEG on the window.",
    dropHere: "Drop the image here",
    viewScan: "Scan",
    viewCompare: "Compare",
    viewHeatmap: "Heatmap",
    wipe: "Move between the scan and the heatmap",
    privacy: "Everything runs in your browser. Your images stay on your device.",
    result: "Result",
    correct: "Correct: this lesion is {label}.",
    wrong: "Wrong: this lesion is {label}.",
    unknown: "Your image, so there is no known answer.",
    threshold: "Threshold",
    scoreNote: "From the threshold up, the model answers malignant. The score is not a probability of cancer.",
    target: "Show what counted for",
    strength: "Strength",
    colours: "Colors",
    pink: "Pink",
    rainbow: "Rainbow",
    heatNote: "The model sees 7 by 7 squares, so the edges of the color are not the edges of the lesion.",
    session: "This session",
    warning: "Research project, not a medical device. It missed 8 of the 24 malignant lesions in its final test.",
    loading: "Loading the model",
  },
  fr: {
    heading: "Atelier PinkScan",
    results: "Résultats",
    about: "À propos",
    open: "Ouvrir une image",
    savePicture: "Enregistrer",
    saveReport: "Rapport PDF",
    library: "Échographies",
    dropHint: "Vous pouvez aussi déposer un PNG ou un JPEG sur la fenêtre.",
    dropHere: "Déposez l’image ici",
    viewScan: "Image",
    viewCompare: "Comparer",
    viewHeatmap: "Carte",
    wipe: "Passer de l’échographie à la carte de chaleur",
    privacy: "Tout se passe dans votre navigateur. Vos images restent sur votre appareil.",
    result: "Résultat",
    correct: "Correct : cette lésion est {label}.",
    wrong: "Erreur : cette lésion est {label}.",
    unknown: "C’est votre image, la réponse n’est donc pas connue.",
    threshold: "Seuil",
    scoreNote: "À partir du seuil, le modèle répond maligne. Le score n’est pas une probabilité de cancer.",
    target: "Montrer ce qui a compté pour",
    strength: "Intensité",
    colours: "Couleurs",
    pink: "Rose",
    rainbow: "Arc-en-ciel",
    heatNote: "Le modèle voit 7 carrés sur 7 : les bords de la couleur ne sont pas ceux de la lésion.",
    session: "Cette session",
    warning: "Projet de recherche, pas un dispositif médical. Il a manqué 8 des 24 lésions malignes de son test final.",
    loading: "Chargement du modèle",
  },
}[french ? "fr" : "en"];
const LABEL = french
  ? { benign: "bénigne", malignant: "maligne" } // agrees with « lésion »
  : { benign: "benign", malignant: "malignant" };
const capital = (word) => word[0].toUpperCase() + word.slice(1);

for (const node of document.querySelectorAll("[data-t]")) node.textContent = TEXT[node.dataset.t];
for (const node of document.querySelectorAll("[data-label]"))
  node.setAttribute("aria-label", TEXT[node.dataset.label]);
for (const button of $("targets").children) button.textContent = capital(LABEL[button.dataset.target]);
$("threshold").textContent = `${TEXT.threshold} ${DATA.threshold.toFixed(3)}`;
document.querySelector(".scale").style.setProperty("--at", `${100 * DATA.threshold}%`);

/* What is open: { image, name, file, known, result, time } */

const history = [];
let current = null;
let target = "malignant";
let colours = "pink";

const press = (group, key, value) => {
  for (const button of group.children) button.setAttribute("aria-pressed", button.dataset[key] === value);
};

function setView(view) {
  $("canvas").dataset.view = view;
  press($("views"), "view", view);
}

function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => ($("toast").hidden = true), 6000);
}

function copyTo(canvas, source) {
  canvas.width = source.width;
  canvas.height = source.height;
  canvas.getContext("2d").drawImage(source, 0, 0);
}

function drawHeat() {
  if (!current?.result) return;
  const strength = $("strength").value / 100;
  copyTo($("heat"), overlay(current.image, current.result, target, strength, colours));
  $("heat-note").textContent = current.result.cams[target] ? TEXT.heatNote : DATA.text.gradcam_empty;
}

function showResult() {
  const { result, known } = current;
  const panel = document.querySelector(".result");
  const wrong = result && known && known !== result.label;
  panel.className = `result ${result?.label ?? ""} ${wrong ? "wrong" : ""}`;
  $("canvas").classList.toggle("waiting", !result);
  $("score").textContent = result ? result.score.toFixed(3) : "–";
  $("says").textContent = result ? capital(LABEL[result.label]) : "";
  const truth = known ? TEXT[wrong ? "wrong" : "correct"].replace("{label}", LABEL[known]) : TEXT.unknown;
  $("truth").textContent = result ? truth : "";
  $("mark").hidden = !result;
  if (result) $("mark").style.left = `${100 * result.score}%`;
  for (const id of ["save-png", "save-pdf"]) $(id).disabled = !result;
  if (result) {
    target = result.label;
    press($("targets"), "target", target);
    drawHeat();
  }
  showHistory();
}

function showHistory() {
  $("save-csv").disabled = !history.length;
  $("history").replaceChildren(
    ...history.toReversed().map((entry) => {
      const row = document.createElement("li");
      const button = document.createElement("button");
      const name = document.createElement("span");
      const answer = document.createElement("small");
      const score = document.createElement("b");
      const thumb = document.createElement("canvas");
      thumb.width = thumb.height = 76;
      const side = Math.min(entry.image.width, entry.image.height);
      const { width, height } = entry.image;
      thumb.getContext("2d").drawImage(entry.image, (width - side) / 2, (height - side) / 2, side, side, 0, 0, 76, 76);
      name.textContent = entry.name;
      answer.textContent = capital(LABEL[entry.result.label]);
      name.append(answer);
      score.textContent = entry.result.score.toFixed(3);
      button.type = "button";
      button.className = entry.result.label;
      if (entry === current) button.setAttribute("aria-current", "true");
      button.append(thumb, name, score);
      button.addEventListener("click", () => show(entry));
      row.append(button);
      return row;
    }),
  );
}

/** Put a scan on the stage, and run the model if it has no result yet. */
async function show(entry) {
  current = entry;
  const { image, name, file } = entry;
  $("name").textContent = name;
  $("size").textContent = `${image.width} × ${image.height} px`;
  $("picture").style.setProperty("--shape", image.width / image.height);
  copyTo($("scan"), drawn(image).canvas);
  $("scan").setAttribute("aria-label", name);
  $("heat").setAttribute("aria-label", `${TEXT.viewHeatmap}, ${name}`);
  for (const button of $("samples").querySelectorAll("button"))
    button.setAttribute("aria-pressed", button.dataset.file === file);
  showResult();
  $("busy").hidden = Boolean(entry.result);
  if (entry.result) return;

  $("busy").textContent = ready ? DATA.text.web_running : TEXT.loading;
  try {
    await loadModel();
    ready = true;
    if (current === entry) $("busy").textContent = DATA.text.web_running;
    await new Promise((resolve) => setTimeout(resolve, 30)); // paint the scan first
    if (current !== entry) return;
    entry.result = await analyse(image, DATA.threshold);
    entry.time = new Date().toLocaleTimeString(french ? "fr-FR" : "en-GB");
    history.push(entry);
    if (current === entry) showResult();
    else showHistory();
  } catch (error) {
    console.error(error);
    if (current === entry) toast(DATA.text.web_failed);
  } finally {
    if (current === entry) $("busy").hidden = true;
  }
}
let ready = false;

/* Choosing a scan */

let asked = 0; // only the last choice is shown, however slowly the earlier ones load

async function openSample({ file, label }, name) {
  const mine = ++asked;
  const before = history.find((entry) => entry.file === file);
  if (before) return show(before);
  try {
    const response = await fetch(`/assets/samples/${file}`);
    const image = await createImageBitmap(await response.blob());
    if (mine === asked) await show({ image, name, file, known: label });
  } catch (error) {
    console.error(error);
    if (mine === asked) toast(DATA.text.web_failed);
  }
}

const samples = DATA.samples.map((sample) => {
  const number = Number(sample.file.match(/\d+/)[0]);
  return { ...sample, name: `${capital(LABEL[sample.label])} ${number}` };
});
for (const sample of samples) {
  const row = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.file = sample.file;
  button.innerHTML = `<span><img src="/assets/samples/${sample.file}" alt=""></span>`;
  button.append(sample.name);
  button.addEventListener("click", () => {
    openSample(sample, sample.name);
    scrollTo({ top: 0, behavior: "smooth" }); // on a phone the scan is above the list
  });
  row.append(button);
  $("samples").append(row);
}

async function readImage(file) {
  if (file.size > DATA.maxBytes) throw new Error("error_too_large");
  if (!["image/png", "image/jpeg"].includes(file.type)) throw new Error("error_not_an_image");
  const image = await createImageBitmap(file).catch(() => {
    throw new Error("error_not_an_image");
  });
  if (Math.min(image.width, image.height) < DATA.minSide) throw new Error("error_too_small");
  return image;
}

async function openFile(file) {
  if (!file) return;
  const mine = ++asked;
  try {
    const image = await readImage(file);
    if (mine === asked) await show({ image, name: file.name, file: null, known: null });
  } catch (error) {
    toast(DATA.text[error.message] ?? DATA.text.web_failed);
  }
}
$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => {
  openFile($("file").files[0]);
  $("file").value = "";
});
let inside = 0;
const isFile = (event) => event.dataTransfer?.types.includes("Files");
addEventListener("dragenter", (event) => {
  if (isFile(event) && ++inside) document.body.classList.add("dragging");
});
addEventListener("dragleave", (event) => {
  if (isFile(event) && --inside <= 0) document.body.classList.remove("dragging");
});
addEventListener("dragover", (event) => isFile(event) && event.preventDefault());
addEventListener("drop", (event) => {
  if (!isFile(event)) return;
  event.preventDefault();
  inside = 0;
  document.body.classList.remove("dragging");
  openFile(event.dataTransfer.files[0]);
});

/* Controls */

for (const button of $("views").children)
  button.addEventListener("click", () => setView(button.dataset.view));
for (const button of $("targets").children)
  button.addEventListener("click", () => {
    target = button.dataset.target;
    press($("targets"), "target", target);
    drawHeat();
  });
for (const button of $("colours").children)
  button.addEventListener("click", () => {
    colours = button.dataset.colours;
    press($("colours"), "colours", colours);
    drawHeat();
  });
const wipe = () => $("picture").style.setProperty("--x", `${$("wipe").value}%`);
$("wipe").addEventListener("input", wipe);
const strength = () => ($("strength-value").textContent = `${$("strength").value}%`);
$("strength").addEventListener("input", () => {
  strength();
  drawHeat();
});

/* Files to keep */

function download(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
const baseName = () => current.name.replace(/\.\w+$/, "").toLowerCase().replaceAll(" ", "-");

$("save-png").addEventListener("click", () => {
  const name = `pinkscan-${baseName()}.png`;
  $("heat").toBlob((blob) => download(blob, name));
});

$("save-csv").addEventListener("click", () => {
  const { col_time, col_image, col_score, col_output } = DATA.text;
  const quote = (cell) => (/[",\n]/.test(cell) ? `"${cell.replaceAll('"', '""')}"` : cell);
  const lines = [
    [col_time, col_image, col_score, col_output],
    ...history.map(({ time, name, result }) => [time, name, result.score.toFixed(3), LABEL[result.label]]),
  ];
  const csv = `\ufeff${lines.map((line) => line.map(quote).join(",")).join("\n")}\n`;
  download(new Blob([csv], { type: "text/csv" }), "pinkscan_session.csv");
});

let pdfLibrary;
function loadPdfLibrary() {
  pdfLibrary ??= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "/assets/vendor/jspdf.umd.min.js";
    script.onload = resolve;
    script.onerror = () => reject(new Error("could not load the PDF library"));
    document.head.append(script);
  });
  pdfLibrary.catch(() => (pdfLibrary = undefined));
  return pdfLibrary;
}

// The same one-page report as pinkscan/app/report.py.
async function savePdf({ image, name, result }) {
  await loadPdfLibrary();
  const { text } = DATA;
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
  write(`${text.result_class}: ${LABEL[result.label]}`, 11, "bold", 7);
  const score = `${text.result_score}: ${result.score.toFixed(3)}`;
  write(`${score}    ${text.result_threshold}: ${DATA.threshold.toFixed(3)}`, 10);
  write(text.pdf_performance, 10);
  y += 2;
  write(text.pdf_gradcam_note, 10);
  pdf.save("pinkscan_research_output.pdf");
}

$("save-pdf").addEventListener("click", () =>
  savePdf(current).catch((error) => {
    console.error(error);
    toast(DATA.text.web_failed);
  }),
);

setView("compare");
press($("colours"), "colours", colours);
press($("targets"), "target", target);
strength();
openSample(...((first) => [first, first.name])(samples.find(({ file }) => file === "malignant_02.png")));
