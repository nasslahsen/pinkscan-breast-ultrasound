// Behaviour of the results and about pages: theme, menu, charts and the threshold explorer.
// The markup and the texts come from scripts/build_site.py.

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

drawCharts();
if (document.body.dataset.page === "performance") explorer();
document.documentElement.dataset.ready = "true";
