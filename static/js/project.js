/* Small project-specific improvements to the Colalab template. */
(() => {
  const motionPreference = window.matchMedia('(prefers-reduced-motion: reduce)');
  const galleryVideos = Array.from(document.querySelectorAll('[data-carousel-slide] video'));

  function updateMotionPreference() {
    galleryVideos.forEach(video => {
      if (motionPreference.matches) video.pause();
    });
  }
  updateMotionPreference();
  motionPreference.addEventListener('change', updateMotionPreference);

  // Pause videos outside the viewport and while the page is in the background.
  const visibility = new Map();
  const observer = new IntersectionObserver(entries => {
    entries.forEach(({ target, isIntersecting }) => {
      visibility.set(target, isIntersecting);
      if (!isIntersecting || document.hidden || motionPreference.matches) {
        target.pause();
      } else {
        target.play().catch(() => {});
      }
    });
  }, { threshold: 0.25 });
  galleryVideos.forEach(video => observer.observe(video));
  document.addEventListener('visibilitychange', () => {
    galleryVideos.forEach(video => {
      if (document.hidden) video.pause();
      else if (visibility.get(video) && !motionPreference.matches) video.play().catch(() => {});
    });
  });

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
