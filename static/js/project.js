/* Small project-specific improvements to the Colalab template. */
(() => {
  const hero = document.querySelector('[data-hero]');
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

  document.querySelector('[data-back-to-hero]')?.addEventListener('click', event => {
    event.preventDefault();
    window.ProjectHero?.reset();
  });

  // Open section links directly without forcing an introductory animation.
  if (location.hash && location.hash !== '#top' && hero) {
    hero.classList.add('is-collapsed');
    document.body.classList.add('hero-collapsed');
    requestAnimationFrame(() => document.querySelector(location.hash)?.scrollIntoView());
  }
})();
