const gallery = document.querySelector('#gallery');
const grid = document.querySelector('#grid');
const pad = document.querySelector('#pad');
const play = document.querySelector('#play');
const dataset = document.querySelector('#dataset');
const protocol = document.querySelector('#protocol');
const panels = [...document.querySelectorAll('[data-model]')];
const protocolLabels = {
  diagonal: 'Diagonal monocular · one view per time',
  monocular: 'Monocular capture · interpolated frames',
  multiview: 'Synchronous multi-view · four views at two times',
  interpolation: 'Temporal interpolation · diagonal inputs, unseen times'
};
const cached = new Map();
let scene, position, revision = 0;
let hovering = false, visible = false;
let paused = matchMedia('(prefers-reduced-motion: reduce)').matches;
function frame(sceneId, row, col, kind) {
  const key = `frames/${sceneId}/${row}-${col}-${kind}.webp`;
  return window.embeddedFrames?.[key] ?? key;
}
function load(url) {
  if (!cached.has(url)) {
    const image = new Image();
    image.src = url;
    cached.set(url, image.decode().catch(error => { cached.delete(url); throw error; }));
  }
  return cached.get(url);
}
async function select(index) {
  const request = ++revision;
  position = index;
  const row = Math.floor(index / scene.times.length), col = index % scene.times.length;
  const observed = scene.context.includes(index);
  const urls = panels.map(panel => frame(scene.id, row, col, observed ? 'gt' : panel.dataset.model));
  try {
    await Promise.all(urls.map(load));
    if (request !== revision) return;
    panels.forEach((panel,i) => { panel.src = urls[i]; });
    document.querySelector('#frame-error').textContent = '';
    for (const [cellIndex, cell] of [...grid.children].entries())
      cell.setAttribute('aria-pressed', String(cellIndex === index));
  } catch {
    if (request === revision) document.querySelector('#frame-error').textContent = 'Unable to load this frame.';
  }
}
function setPaused(value) {
  paused = value;
  play.textContent = paused ? 'Resume autoplay' : 'Pause autoplay';
}
function pick(item) {
  scene = item;
  hovering = false;
  cached.clear();
  for (const button of gallery.children) button.setAttribute('aria-pressed', String(button.dataset.id === scene.id));
  grid.replaceChildren();
  const width = item.times.length;
  pad.classList.toggle('short-window', item.protocol === 'multiview' && width === 4);
  pad.classList.toggle('trajectory', item.cameras.length === 1);
  grid.style.gridTemplateColumns = `repeat(${width}, minmax(0, 1fr))`;
  for (let index = 0; index < width * item.cameras.length; index++) {
    const row = Math.floor(index / width), col = index % width;
    const observed = item.context.includes(index);
    const cell = document.createElement('button');
    cell.className = observed ? 'cell context' : 'cell';
    cell.title = `${observed ? 'Reference frame' : 'Render'} · ${item.cameras[row]} · Frame ${item.times[col]}`;
    cell.setAttribute('aria-label', cell.title);
    cell.onclick = () => select(index);
    cell.onfocus = () => select(index);
    grid.append(cell);
  }
  const inputs = document.querySelector('#inputs');
  document.querySelector('#input-count').textContent = item.inputLabels.length;
  inputs.replaceChildren(...item.inputLabels.map((label,i) => {
    const tile = document.createElement('figure');
    const image = new Image();
    const path = `frames/${item.id}/input-${i}.webp`;
    image.src = window.embeddedFrames?.[path] ?? path;
    image.alt = label;
    const caption = document.createElement('figcaption');
    caption.textContent = label;
    tile.append(image, caption);
    return tile;
  }));
  select(item.playRow === undefined ? [...grid.children].findIndex(cell => !cell.classList.contains('context')) : item.playRow * width + item.playCol);
  (async () => {
    for (let row = 0; row < item.cameras.length && scene === item; row++) {
      const urls = Array.from({length:width}, (_, col) => ['gt', ...(item.context.includes(row * width + col) ? [] : ['ours'])].map(kind => frame(item.id,row,col,kind))).flat();
      await Promise.allSettled(urls.map(load));
    }
  })();
}
for (const item of scenes) {
  if (![...dataset.options].some(option => option.value === item.dataset))
    dataset.add(new Option(item.dataset, item.dataset));
  const button = document.createElement('button');
  button.className = 'thumb';
  button.title = item.name;
  button.dataset.suite = item.dataset;
  button.dataset.protocol = item.protocol;
  button.dataset.id = item.id;
  const image = new Image();
  image.src = frame(item.id, 0, 0, 'gt');
  image.alt = item.name;
  button.append(image);
  button.onclick = () => pick(item);
  gallery.append(button);
}
function chooseProtocol() {
  for (const button of gallery.children)
    button.hidden = button.dataset.suite !== dataset.value || button.dataset.protocol !== protocol.value;
  pick(scenes.find(item => item.dataset === dataset.value && item.protocol === protocol.value));
}
function chooseDataset() {
  const available = new Set(scenes.filter(item => item.dataset === dataset.value).map(item => item.protocol));
  const previous = protocol.value;
  protocol.replaceChildren(...[...available].map(key => new Option(protocolLabels[key], key)));
  if (dataset.value === "DeepView") protocol.value = "multiview";
  else if (available.has(previous)) protocol.value = previous;
  chooseProtocol();
}
dataset.onchange = chooseDataset;
protocol.onchange = chooseProtocol;
function point(event) {
  const bounds = grid.getBoundingClientRect();
  const axis = (fraction, size) => Math.max(0, Math.min(size - 1, Math.floor(fraction * size)));
  const index = axis((event.clientY - bounds.top) / bounds.height, scene.cameras.length) * scene.times.length + axis((event.clientX - bounds.left) / bounds.width, scene.times.length);
  if (index !== position) select(index);
}
pad.onpointermove = point;
pad.onpointerenter = event => { hovering = event.pointerType !== 'touch'; };
pad.onpointerleave = () => { hovering = false; };
pad.onpointerdown = event => { if (event.pointerType === 'touch') setPaused(true); point(event); };
grid.onkeydown = event => {
  const delta = {ArrowLeft:-1, ArrowRight:1, ArrowUp:-scene.times.length, ArrowDown:scene.times.length}[event.key];
  if (delta) { event.preventDefault(); setPaused(true); grid.children[Math.max(0, Math.min(grid.childElementCount - 1, position + delta))].focus(); }
};
play.onclick = () => setPaused(!paused);
new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; }, {threshold:.05}).observe(grid);
setInterval(() => { if (!visible || document.hidden || paused || (hovering && pad.matches(':hover'))) return;
  if (scene.playRow === undefined) return select((position + 1) % grid.childElementCount);
  const width = scene.times.length;
  const start = Math.floor(position / width) * width;
  let next = position;
  do { next = start + (next - start + 1) % width; } while (scene.context.includes(next));
  select(next); }, 420);
setPaused(paused);
chooseDataset();
