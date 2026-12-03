const cover = document.querySelector('.cover-poster');
const videos = Array.from(cover.querySelectorAll('.cover-cell video'));
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const connection = navigator.connection;
const preview = new Image();
let previewReady = false;
let coverVisible = false;
let nextVideo = 0;
let starting = 0;

function shouldPlay() {
  return previewReady && coverVisible && !document.hidden && !reducedMotion.matches && !connection?.saveData;
}

function startNextVideos() {
  while (shouldPlay() && starting < 2 && nextVideo < videos.length) {
    const video = videos[nextVideo++];
    video.src = video.dataset.src;
    starting++;
    video.play().catch(() => {}).finally(() => {
      starting--;
      startNextVideos();
    });
  }
}

function updatePlayback() {
  for (const video of videos.slice(0, nextVideo)) {
    if (shouldPlay()) video.play().catch(() => {});
    else video.pause();
  }
  startNextVideos();
}

for (const video of videos) {
  video.addEventListener('playing', () => video.classList.add('is-playing'));
  video.addEventListener('error', () => video.classList.remove('is-playing'));
}
new IntersectionObserver(([entry]) => {
  coverVisible = entry.isIntersecting;
  updatePlayback();
}).observe(cover);
document.addEventListener('visibilitychange', updatePlayback);
reducedMotion.addEventListener('change', updatePlayback);
connection?.addEventListener('change', updatePlayback);

preview.src = 'static/images/cover-preview.webp';
preview.decode().catch(() => {}).then(() => {
  requestAnimationFrame(() => requestAnimationFrame(() => {
    previewReady = true;
    updatePlayback();
  }));
});
