"use strict";

// Published Figure 1. Region statistics cover the complete component on E/02637.
const regions = {
  whole: {
    alt: "Signed pressure error over the original CFD surface of estateback E/02637, with strong variation near the wheels, mirrors and front intake.",
    note: "Adapted Transolver · whole-surface relative pressure error 0.1741."
  },
  wheels: {
    alt: "Close-up of the front wheel on E/02637, showing adjacent cells with overpredicted and underpredicted pressure.",
    note: "Wheels · 10.79% of surface area · 26.22% of squared pressure error · 1.56× whole-surface RMSE."
  },
  mirrors: {
    alt: "Side-mirror close-up on E/02637, showing positive and negative signed pressure errors on the original mesh cells.",
    note: "Mirrors · 0.53% of surface area · 6.29% of squared pressure error · 3.45× whole-surface RMSE."
  },
  intake: {
    alt: "Rotated close-up of the front intake on E/02637, showing alternating signed pressure errors along the grille.",
    note: "Front intake · 0.73% of surface area · 6.58% of squared pressure error · 3.01× whole-surface RMSE."
  }
};

const viewer = document.querySelector(".viewer");
const regionButtons = [...viewer.querySelectorAll(".region-choices button")];
const surfaceImage = document.getElementById("surface-image");
const fieldWindow = document.getElementById("field-window");
const markers = document.getElementById("markers");
const regionNote = document.getElementById("region-note");

viewer.addEventListener("click", event => {
  const button = event.target.closest("button[data-region]");
  if (!button) return;
  const key = button.dataset.region;
  const detail = regions[key];
  if (!detail) return;

  for (const choice of regionButtons) {
    const selected = choice.dataset.region === key;
    choice.setAttribute("aria-pressed", String(selected));
    if (selected && markers.contains(button)) choice.focus({ preventScroll: true });
  }
  markers.hidden = key !== "whole";
  fieldWindow.classList.toggle("is-detail", key !== "whole");
  surfaceImage.alt = detail.alt;
  surfaceImage.src = "assets/" + key + ".webp";
  regionNote.textContent = detail.note;
});

// Published Table 1. Each array holds the mean G, B and W in drag counts.
const dragScores = {
  ml: {
    tr: [3.07, 5.71, 48.46], geo: [2.35, 4.43, 38.95],
    xmgn: [29.15, 55.75, 240.20], fig: [5.44, 13.64, 127.02],
    domino: [4.35, 11.46, 97.60], ab: [2.72, 6.29, 56.11],
    tra: [10.51, 25.14, 198.51], pn: [23.68, 33.92, 230.17],
    gnot: [51.01, 69.91, 295.25]
  },
  star: {
    tr: [6.92, 15.27, 139.94], geo: [10.94, 17.39, 143.33],
    xmgn: [35.48, 45.58, 301.12], fig: [12.51, 29.83, 202.79],
    domino: [14.49, 25.67, 192.63], ab: [7.58, 15.90, 138.25],
    tra: [8.33, 18.01, 186.32], pn: [10.62, 23.35, 212.64],
    gnot: [47.04, 61.36, 275.71]
  }
};

const dataset = document.getElementById("dataset");
const predictor = document.getElementById("predictor");
const dragSummary = document.getElementById("drag-summary");

function updateDragChart() {
  const [g, b, w] = dragScores[dataset.value][predictor.value];
  for (const [level, value] of Object.entries({ g, b, w })) {
    document.getElementById("value-" + level).textContent = value.toFixed(2);
    document.getElementById("bar-" + level).style.width = (100 * value / w) + "%";
  }
  const share = document.createElement("strong");
  share.textContent = (100 * g / w).toFixed(1) + "%";
  const cohort = dataset.value === "ml" ? "48 evaluation vehicles" : "1,400 test vehicles";
  dragSummary.replaceChildren(share, " of the cellwise error remains in net drag. Means over " + cohort + ".");
}

dataset.addEventListener("change", updateDragChart);
predictor.addEventListener("change", updateDragChart);
updateDragChart();

const copyButton = document.getElementById("copy-citation");
const copyStatus = document.getElementById("copy-status");
const bibtex = document.getElementById("bibtex");
let resetCopyLabel;

copyButton.addEventListener("click", async () => {
  window.clearTimeout(resetCopyLabel);
  try {
    await navigator.clipboard.writeText(bibtex.textContent.trim() + "\n");
    copyButton.textContent = "Copied";
    copyStatus.textContent = "Citation copied to clipboard.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bibtex);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyButton.textContent = "Selected";
    copyStatus.textContent = "Citation selected. Use your device's copy command.";
  }
  resetCopyLabel = window.setTimeout(() => {
    copyButton.textContent = "Copy";
    copyStatus.textContent = "";
  }, 2600);
});
