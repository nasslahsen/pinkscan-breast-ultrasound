// The first page of the website: the scan window, the network, the threshold wall.
// Pictures and scores come from scripts/site_pictures.py.

const $ = (id) => document.getElementById(id);
const HOME = "/assets/home/";
const picture = (name) => `${HOME}img/${name}.webp`;
const capital = (word) => word[0].toUpperCase() + word.slice(1);
const DATA = await (await fetch(`${HOME}data.json`)).json();
const predicted = (sample) => (sample.score >= DATA.threshold ? "malignant" : "benign");

let sample = DATA.samples.find(({ name }) => name === "malignant_02");
let step = 0;

/* What the network sees */

const STEPS = [
  ["", "The scan", () => "224 by 224 pixels, grayscale."],
  ["-first", "First layer", () => "Edges and contrast, on a grid of 112 by 112."],
  ["-middle", "Halfway", () => "Textures, on a grid of 28 by 28."],
  ["-last", "Last layer", () => "A grid of 7 by 7. Bright squares are strong responses."],
  ["-heat", "What counted", () => "The squares used for the score, drawn over the scan."],
  [
    "-heat",
    () => capital(predicted(sample)),
    () => `The score is ${sample.score.toFixed(3)}, from 0 to 1. From ${DATA.threshold} up, the class is malignant.`,
  ],
];

function showStep() {
  const [suffix, title, text] = STEPS[step];
  const name = typeof title === "function" ? title() : title;
  $("stage").src = picture(sample.name + suffix);
  $("stage").alt = `${name}, for ${sample.name.replace("_0", " ")}`;
  $("stage-count").textContent = `${step + 1} of ${STEPS.length}`;
  $("stage-title").textContent = name;
  $("stage-text").textContent = text();
  [...$("steps").children].forEach((button, index) => {
    const [end, label] = STEPS[index];
    button.setAttribute("aria-pressed", index === step);
    button.querySelector("img").src = picture(sample.name + end);
    button.querySelector("span").textContent = typeof label === "function" ? "The answer" : label;
    const score = button.querySelector("b");
    if (score) score.textContent = sample.score.toFixed(2);
  });
}

STEPS.forEach((_, index) => {
  const button = document.createElement("button");
  button.type = "button";
  const last = index === STEPS.length - 1;
  button.innerHTML = `<div><img width="360" height="360" loading="lazy" alt="">${last ? "<b></b>" : ""}</div><span></span>`;
  button.addEventListener("click", () => {
    stop();
    step = index;
    showStep();
  });
  $("steps").append(button);
});

// Walk through the steps while the section is on screen, until the visitor takes over.
let timer;
let taken = matchMedia("(prefers-reduced-motion: reduce)").matches;
function stop() {
  taken = true;
  clearInterval(timer);
}
new IntersectionObserver(
  ([entry]) => {
    clearInterval(timer);
    if (!entry.isIntersecting || taken) return;
    timer = setInterval(() => {
      step = (step + 1) % STEPS.length;
      showStep();
    }, 2800);
  },
  { threshold: 0.6 },
).observe($("stage"));

/* Choosing a scan: the window and the network show the same one */

function showSample() {
  const said = predicted(sample);
  $("scan").src = picture(sample.name);
  $("heat").src = picture(`${sample.name}-heat`);
  $("score").textContent = sample.score.toFixed(3);
  $("says").textContent = capital(said);
  $("truth").textContent =
    said === sample.label
      ? `Correct: this lesion is ${sample.label}.`
      : `Wrong: this lesion is ${sample.label}.`;
  $("window").classList.toggle("wrong", said !== sample.label);
  $("mark").style.left = `${sample.score * 100}%`;
  for (const group of [$("picks"), $("picks-2")]) {
    [...group.children].forEach((button, index) => {
      button.setAttribute("aria-pressed", DATA.samples[index] === sample);
    });
  }
  showStep();
}

for (const group of [$("picks"), $("picks-2")]) {
  for (const item of DATA.samples) {
    const button = document.createElement("button");
    const label = capital(item.name.replace("_0", " "));
    button.type = "button";
    button.innerHTML = `<img src="${picture(item.name)}" width="256" height="256" alt=""><span>${label}</span>`;
    button.addEventListener("click", () => {
      sample = item;
      showSample();
    });
    group.append(button);
  }
}
showSample();

const wipe = () => $("viewer").style.setProperty("--x", `${$("wipe").value}%`);
$("wipe").addEventListener("input", wipe);
wipe();

/* The threshold wall */

const ACROSS = 12;
const total = DATA.wall.malignant.length + DATA.wall.benign.length;
const down = Math.ceil(total / ACROSS);
let place = 0;
for (const label of ["malignant", "benign"]) {
  for (const _ of DATA.wall[label]) {
    const tile = document.createElement("i");
    const x = ((place % ACROSS) / (ACROSS - 1)) * 100;
    const y = (Math.floor(place / ACROSS) / (down - 1)) * 100;
    tile.style.backgroundPosition = `${x}% ${y}%`;
    tile.style.backgroundSize = `${ACROSS * 100}% ${down * 100}%`;
    $(label).append(tile);
    place += 1;
  }
}

function drawLine() {
  // At its resting place the slider stands for the exact threshold.
  const limit = Number($("limit").value);
  $("limit-value").textContent = limit.toFixed(3);
  const count = (label) => {
    let hits = 0;
    [...$(label).children].forEach((tile, index) => {
      const on = DATA.wall[label][index] >= limit;
      tile.classList.toggle("on", on);
      hits += on;
    });
    return hits;
  };
  $("caught").textContent = count("malignant");
  $("alarms").textContent = count("benign");
}
$("limit").addEventListener("input", drawLine);
drawLine();
