/* Small project-specific improvements to the Colalab template. */
(() => {
  const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
  const videos = document.querySelectorAll('video[data-autoplay], [data-carousel-slide] video');
  const visible = new Set();

  function updateVideo(video) {
    if (visible.has(video) && !document.hidden && !motionPreference.matches) {
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  }

  const observer = new IntersectionObserver(entries => {
    for (const { target, intersectionRatio } of entries) {
      if (intersectionRatio >= 0.25) visible.add(target);
      else visible.delete(target);
      updateVideo(target);
    }
  }, { threshold: 0.25 });

  videos.forEach(video => observer.observe(video));
  const updatePlayback = () => videos.forEach(updateVideo);
  document.addEventListener('visibilitychange', updatePlayback);
  motionPreference.addEventListener('change', updatePlayback);

  const explorer = document.getElementById('view-time-explorer');
  let explorerSize;
  function fitExplorer() {
    explorerSize?.disconnect();
    const main = explorer.contentDocument?.querySelector('main');
    if (!main) return;
    const resize = () => { explorer.style.height = Math.ceil(main.getBoundingClientRect().height) + 'px'; };
    explorerSize = new ResizeObserver(resize);
    explorerSize.observe(main);
    resize();
  }
  explorer.addEventListener('load', fitExplorer);
  fitExplorer();

  if (location.hash && location.hash !== '#top') {
    const target = document.getElementById(location.hash.slice(1));
    if (target) requestAnimationFrame(() => target.scrollIntoView());
  }
})();
