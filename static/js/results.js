/* Quantitative results transcribed from the paper's three main comparison tables. */
(function () {
  "use strict";

  const metrics = {
    psnr: { label: "PSNR", direction: "higher", decimals: 2, unit: "dB" },
    ssim: { label: "SSIM", direction: "higher", decimals: 3, unit: "" },
    lpips: { label: "LPIPS", direction: "lower", decimals: 3, unit: "" },
  };

  const method = (name, psnr, ssim, lpips, note = "") => ({ name, psnr, ssim, lpips, note });

  const observations = [
    {
      id: "monocular",
      label: "Monocular",
      description: "Monocular-video observations",
      note: "Metrics are equally averaged over observed (seen) and unobserved (unseen) target times. C4G* is evaluated without VDM; NeoVerse† without refinement.",
      datasets: [
        {
          id: "neural3d",
          label: "Neural 3D Video",
          rows: [
            method("4DGT", 12.30, 0.415, 0.549),
            method("C4G", 14.55, 0.465, 0.554, "without VDM"),
            method("MoVieS", 18.12, 0.652, 0.211),
            method("NeoVerse", 12.40, 0.360, 0.522, "without refinement"),
            method("NoPo4D", 13.20, 0.508, 0.339),
            method("AnySpaceTime", 22.04, 0.707, 0.155),
          ],
        },
        {
          id: "immersive",
          label: "Immersive",
          rows: [
            method("4DGT", 11.21, 0.348, 0.623),
            method("C4G", 14.09, 0.505, 0.772, "without VDM"),
            method("MoVieS", 13.46, 0.435, 0.439),
            method("NeoVerse", 10.49, 0.233, 0.771, "without refinement"),
            method("NoPo4D", 7.51, 0.400, 0.658),
            method("AnySpaceTime", 20.43, 0.622, 0.311),
          ],
        },
        {
          id: "pku",
          label: "PKU-DyMVHumans",
          rows: [
            method("4DGT", 17.32, 0.715, 0.373),
            method("C4G", 16.72, 0.531, 0.406, "without VDM"),
            method("MoVieS", 20.55, 0.571, 0.210),
            method("NeoVerse", 16.17, 0.616, 0.461, "without refinement"),
            method("NoPo4D", 10.41, 0.448, 0.528),
            method("AnySpaceTime", 22.93, 0.842, 0.139),
          ],
        },
      ],
    },
    {
      id: "multiview",
      label: "Multi-view",
      description: "Dynamic multi-view observations on Neural 3D Video",
      note: "Both settings are evaluated on Neural 3D Video with the same checkpoint and common target queries. MoVieS achieves the highest SSIM in both settings.",
      datasets: [
        {
          id: "synchronous",
          label: "Synchronous",
          rows: [
            method("4DGT", 18.15, 0.579, 0.393),
            method("MoVieS", 21.81, 0.740, 0.151),
            method("NoPo4D", 17.39, 0.540, 0.240),
            method("AnySpaceTime", 22.87, 0.713, 0.117),
          ],
        },
        {
          id: "asynchronous",
          label: "Asynchronous",
          rows: [
            method("4DGT", 18.11, 0.586, 0.383),
            method("MoVieS", 21.74, 0.742, 0.153),
            method("NoPo4D", 17.10, 0.541, 0.241),
            method("AnySpaceTime", 22.94, 0.714, 0.116),
          ],
        },
      ],
    },
    {
      id: "static",
      label: "Static",
      description: "Static multi-view observations",
      note: "LVSM and LagerNVS are trained specifically for static-scene novel view synthesis and do not model temporal scene dynamics. Best values are highlighted separately for each metric.",
      datasets: [
        {
          id: "realestate",
          label: "RealEstate10K",
          rows: [
            method("LVSM", 30.81, 0.910, 0.062),
            method("LagerNVS", 29.85, 0.899, 0.075),
            method("4DGT", 14.09, 0.590, 0.371),
            method("MoVieS", 24.19, 0.833, 0.126),
            method("NoPo4D", 12.10, 0.541, 0.466),
            method("AnySpaceTime", 29.51, 0.894, 0.068),
          ],
        },
        {
          id: "dl3dv",
          label: "DL3DV",
          rows: [
            method("LVSM", 15.86, 0.496, 0.473),
            method("LagerNVS", 19.65, 0.601, 0.321),
            method("4DGT", 15.47, 0.568, 0.388),
            method("MoVieS", 14.41, 0.427, 0.431),
            method("NoPo4D", 9.85, 0.517, 0.598),
            method("AnySpaceTime", 19.18, 0.581, 0.313),
          ],
        },
        {
          id: "acid",
          label: "ACID",
          rows: [
            method("LVSM", 31.69, 0.878, 0.089),
            method("LagerNVS", 30.89, 0.860, 0.122),
            method("4DGT", 8.68, 0.218, 0.688),
            method("MoVieS", 24.27, 0.774, 0.180),
            method("NoPo4D", 12.29, 0.400, 0.470),
            method("AnySpaceTime", 30.59, 0.856, 0.102),
          ],
        },
      ],
    },
  ];

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function format(value, key, includeUnit = false) {
    const metric = metrics[key];
    return value.toFixed(metric.decimals) + (includeUnit && metric.unit ? " " + metric.unit : "");
  }

  function displayName(row) {
    return row.name + (row.name === "C4G" && row.note ? "*" : row.name === "NeoVerse" && row.note ? "†" : "");
  }

  function spokenName(row) {
    return row.name + (row.note ? " (" + row.note + ")" : "");
  }

  function bestValue(rows, key) {
    const values = rows.map((row) => row[key]);
    return metrics[key].direction === "higher" ? Math.max(...values) : Math.min(...values);
  }

  // Each tablist uses automatic activation and a single keyboard tab stop.
  function bindTablist(container, buttons, select) {
    container.setAttribute("role", "tablist");
    buttons.forEach((button, index) => {
      button.type = "button";
      button.setAttribute("role", "tab");
      button.addEventListener("click", () => select(index));
      button.addEventListener("keydown", (event) => {
        let next;
        if (event.key === "ArrowRight") next = (index + 1) % buttons.length;
        else if (event.key === "ArrowLeft") next = (index + buttons.length - 1) % buttons.length;
        else if (event.key === "Home") next = 0;
        else if (event.key === "End") next = buttons.length - 1;
        else return;
        event.preventDefault();
        select(next);
        buttons[next].focus();
      });
    });
  }

  function setSelection(buttons, selectedIndex) {
    buttons.forEach((button, index) => {
      const selected = index === selectedIndex;
      button.setAttribute("aria-selected", String(selected));
      button.tabIndex = selected ? 0 : -1;
      button.classList.toggle("is-active", selected);
    });
  }

  function initialize(panel, panelIndex) {
    const observationTabs = panel.querySelector("[data-results-tabs]");
    const datasetTabs = panel.querySelector("[data-dataset-tabs]");
    const chart = panel.querySelector("[data-results-chart]");
    const tableHost = panel.querySelector("[data-results-table]");
    const caption = panel.querySelector("[data-results-caption]");
    const metricButtons = Array.from(panel.querySelectorAll("[data-results-metric]"));
    if (!observationTabs || !datasetTabs || !chart || !tableHost || !caption || !metricButtons.length) return;

    const prefix = "comparison-" + (panelIndex + 1);
    const state = { observation: 0, dataset: 0, metric: "psnr" };
    const table = tableHost.tagName === "TABLE" ? tableHost : element("table", "results-table");
    table.classList.add("results-table");
    if (table !== tableHost) tableHost.replaceChildren(table);

    const content = panel.querySelector("[data-results-content]") || chart.parentElement;
    const contentId = content.id || prefix + "-content";
    content.id = contentId;
    content.setAttribute("role", "tabpanel");
    chart.setAttribute("role", "list");
    caption.id = caption.id || prefix + "-caption";
    chart.setAttribute("aria-describedby", caption.id);
    table.setAttribute("aria-describedby", caption.id);
    observationTabs.setAttribute("aria-label", "Observation pattern");
    datasetTabs.setAttribute("aria-label", "Benchmark or capture setting");

    const observationButtons = observations.map((observation) => {
      const button = element("button", "results-tab", observation.label);
      button.id = prefix + "-observation-" + observation.id;
      button.dataset.observation = observation.id;
      button.setAttribute("aria-controls", contentId);
      return button;
    });
    observationTabs.replaceChildren(...observationButtons);

    let datasetButtons = [];

    function renderTable(dataset, observation) {
      const title = element("caption", "sr-only", observation.description + ": " + dataset.label + ".");
      const head = element("thead");
      const headingRow = element("tr");
      ["Method", "PSNR ↑", "SSIM ↑", "LPIPS ↓"].forEach((label, index) => {
        const cell = element("th", "", label);
        cell.scope = "col";
        if (index > 0) {
          const key = ["psnr", "ssim", "lpips"][index - 1];
          cell.setAttribute("aria-label", metrics[key].label + (metrics[key].unit ? " in " + metrics[key].unit : "") + ", " + metrics[key].direction + " is better");
        }
        headingRow.append(cell);
      });
      head.append(headingRow);
      const body = element("tbody");
      dataset.rows.forEach((row) => {
        const tr = element("tr", row.name === "AnySpaceTime" ? "is-ours" : "");
        const name = element("th", "", displayName(row));
        name.scope = "row";
        name.setAttribute("aria-label", spokenName(row));
        if (row.note) name.title = spokenName(row);
        tr.append(name);
        Object.keys(metrics).forEach((key) => {
          const best = row[key] === bestValue(dataset.rows, key);
          const td = element("td", best ? "is-best" : "", format(row[key], key));
          td.setAttribute("aria-label", format(row[key], key, true) + (best ? ", best value" : ""));
          tr.append(td);
        });
        body.append(tr);
      });
      table.replaceChildren(title, head, body);
    }

    function render() {
      const observation = observations[state.observation];
      const dataset = observation.datasets[state.dataset];
      const metric = metrics[state.metric];
      const largest = Math.max(...dataset.rows.map((row) => row[state.metric]));
      const best = bestValue(dataset.rows, state.metric);
      const rows = dataset.rows.map((row) => {
        const isOurs = row.name === "AnySpaceTime";
        const isBest = row[state.metric] === best;
        const item = element("div", "compare-row" + (isOurs ? " is-ours" : "") + (isBest ? " is-best" : ""));
        item.setAttribute("role", "listitem");
        item.setAttribute("aria-label", spokenName(row) + ": " + metric.label + " " + format(row[state.metric], state.metric, true) + (isBest ? ", best value" : ""));
        item.style.setProperty("--bar-width", (largest > 0 ? row[state.metric] / largest * 100 : 0).toFixed(3) + "%");
        item.style.setProperty("--bar-color", isOurs ? "var(--accent, #d68a25)" : "#aab8c5");
        const name = element("span", "compare-label", displayName(row));
        if (row.note) name.title = spokenName(row);
        const track = element("span", "compare-track");
        track.append(element("span", "compare-fill"));
        const value = element("span", "compare-value", format(row[state.metric], state.metric, true));
        [name, track, value].forEach((node) => node.setAttribute("aria-hidden", "true"));
        item.append(name, track, value);
        return item;
      });
      chart.replaceChildren(...rows);
      chart.dataset.metric = state.metric;
      chart.setAttribute("aria-label", dataset.label + ": " + metric.label + " comparison, " + metric.direction + " is better");
      caption.textContent = observation.description + " · " + dataset.label + ". " + metric.label + (metric.unit ? " (" + metric.unit + ")" : "") + ": " + metric.direction.charAt(0).toUpperCase() + metric.direction.slice(1) + " is better. Bars show raw values relative to the largest value in this selection. " + observation.note;
      content.setAttribute("aria-labelledby", observationButtons[state.observation].id + " " + datasetButtons[state.dataset].id + " " + metricButtons.find((button) => button.dataset.resultsMetric === state.metric).id);
      setSelection(observationButtons, state.observation);
      setSelection(datasetButtons, state.dataset);
      setSelection(metricButtons, metricButtons.findIndex((button) => button.dataset.resultsMetric === state.metric));
      renderTable(dataset, observation);
    }

    function buildDatasetTabs() {
      datasetButtons = observations[state.observation].datasets.map((dataset) => {
        const button = element("button", "results-tab", dataset.label);
        button.id = prefix + "-dataset-" + observations[state.observation].id + "-" + dataset.id;
        button.dataset.dataset = dataset.id;
        button.setAttribute("aria-controls", contentId);
        return button;
      });
      datasetTabs.replaceChildren(...datasetButtons);
      bindTablist(datasetTabs, datasetButtons, (index) => {
        state.dataset = index;
        render();
      });
    }

    bindTablist(observationTabs, observationButtons, (index) => {
      if (state.observation !== index) {
        state.observation = index;
        state.dataset = 0;
        buildDatasetTabs();
      }
      render();
    });

    const metricTablist = metricButtons[0].parentElement;
    metricTablist.setAttribute("aria-label", "Comparison metric");
    metricButtons.forEach((button) => {
      button.id = prefix + "-metric-" + button.dataset.resultsMetric;
      button.setAttribute("aria-controls", contentId);
    });
    bindTablist(metricTablist, metricButtons, (index) => {
      const metric = metricButtons[index].dataset.resultsMetric;
      if (!metrics[metric]) return;
      state.metric = metric;
      render();
    });

    buildDatasetTabs();
    render();
  }

  function start() {
    document.querySelectorAll("[data-results-panel]").forEach(initialize);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
