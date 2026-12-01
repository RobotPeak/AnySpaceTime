const cover = document.querySelector('.cover-poster');
const videos = cover.querySelectorAll('.cover-cell video');
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
let coverVisible = false;

function updatePlayback() {
  const play = coverVisible && !document.hidden && !reducedMotion.matches;
  for (const video of videos) {
    if (play) video.play().catch(() => {});
    else video.pause();
  }
}

new IntersectionObserver(([entry]) => {
  coverVisible = entry.isIntersecting;
  updatePlayback();
}).observe(cover);
document.addEventListener('visibilitychange', updatePlayback);
reducedMotion.addEventListener('change', updatePlayback);
