(() => {
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // 1. Scroll reveal
  const selectors = [
    '.section > h2',
    '.section > .prose',
    '.section > figure',
    '.stages > article',
    '.method-steps > article',
    '.resources > a',
    '.citation-card'
  ];
  const elements = [...document.querySelectorAll(selectors.join(','))];
  elements.forEach((el) => el.setAttribute('data-reveal', ''));
  document.documentElement.classList.add('reveal-ready');

  document.querySelectorAll('.stages, .method-steps, .resources').forEach((group) => {
    [...group.children].forEach((el, idx) => {
      el.style.setProperty('--reveal-delay', `${idx * 85}ms`);
    });
  });

  if (reduceMotion || !('IntersectionObserver' in window)) {
    elements.forEach((el) => el.classList.add('is-visible'));
  } else {
    const topbar = document.querySelector('.topbar');
    const topOffset = topbar && getComputedStyle(topbar).position === 'sticky'
      ? Math.ceil(topbar.getBoundingClientRect().height + 18)
      : 12;

    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.remove('is-resetting');
          entry.target.classList.add('is-visible');
          return;
        }

        entry.target.classList.add('is-resetting');
        entry.target.classList.remove('is-visible');
        requestAnimationFrame(() => entry.target.classList.remove('is-resetting'));
      });
    }, {
      threshold: 0.01,
      rootMargin: `-${topOffset}px 0px 0px 0px`
    });

    elements.forEach((el) => observer.observe(el));
  }

  // 2. Scroll progress bar & active navigation link
  const progressBar = document.querySelector('.scroll-progress-bar');
  const navLinks = [...document.querySelectorAll('header nav a[href^="#"]')];
  const sections = navLinks
    .map((link) => document.querySelector(link.getAttribute('href')))
    .filter(Boolean);

  const updateScrollUI = () => {
    const scrollTop = window.scrollY || document.documentElement.scrollTop;
    const maxScroll = document.documentElement.scrollHeight - window.innerHeight;
    if (progressBar) {
      const ratio = maxScroll > 0 ? Math.min(1, Math.max(0, scrollTop / maxScroll)) : 0;
      progressBar.style.transform = `scaleX(${ratio})`;
    }

    if (sections.length) {
      const marker = scrollTop + 140;
      let activeId = '';
      for (const sec of sections) {
        if (sec.offsetTop <= marker) activeId = sec.id;
      }
      navLinks.forEach((link) => {
        link.classList.toggle('is-active', link.getAttribute('href') === `#${activeId}`);
      });
    }
  };

  let ticking = false;
  const onScroll = () => {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(() => {
        updateScrollUI();
        ticking = false;
      });
    }
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll, { passive: true });
  updateScrollUI();

  // 3. Copy BibTeX button
  document.querySelectorAll('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const targetId = btn.getAttribute('data-copy-target');
      const target = targetId ? document.getElementById(targetId) : null;
      if (!target) return;
      const text = target.textContent || '';
      const label = btn.querySelector('.copy-label');

      const markCopied = () => {
        btn.classList.add('is-copied');
        if (label) label.textContent = 'Copied';
        clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(() => {
          btn.classList.remove('is-copied');
          if (label) label.textContent = 'Copy';
        }, 1800);
      };

      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          markCopied();
          return;
        }
      } catch (_) {}

      const area = document.createElement('textarea');
      area.value = text;
      area.setAttribute('readonly', '');
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.appendChild(area);
      area.select();
      try {
        document.execCommand('copy');
        markCopied();
      } finally {
        document.body.removeChild(area);
      }
    });
  });

  // 4. Figure / Table Lightbox
  const lightbox = document.getElementById('lightbox');
  if (lightbox) {
    const lbImg = lightbox.querySelector('.lightbox-body img');
    const lbCaption = lightbox.querySelector('.lightbox-caption');
    const lbOpen = lightbox.querySelector('.lightbox-open');
    let lastFocused = null;

    const closeLightbox = () => {
      lightbox.hidden = true;
      document.body.style.overflow = '';
      if (lbImg) lbImg.src = '';
      if (lastFocused && typeof lastFocused.focus === 'function') lastFocused.focus();
    };

    const openLightbox = (href, imgEl, captionText) => {
      lastFocused = document.activeElement;
      if (lbImg) {
        lbImg.src = href;
        lbImg.alt = imgEl ? imgEl.alt : '';
      }
      if (lbOpen) lbOpen.href = href;
      if (lbCaption) lbCaption.textContent = captionText || '';
      lightbox.hidden = false;
      document.body.style.overflow = 'hidden';
      const closeBtn = lightbox.querySelector('.lightbox-close');
      if (closeBtn) closeBtn.focus();
    };

    document.querySelectorAll('figure > a').forEach((link) => {
      link.addEventListener('click', (event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.button !== 0) return;
        event.preventDefault();
        const figure = link.closest('figure');
        const img = link.querySelector('img');
        const captionEl = figure ? figure.querySelector('figcaption, .table-caption') : null;
        openLightbox(link.getAttribute('href'), img, captionEl ? captionEl.textContent.trim() : '');
      });
    });

    lightbox.querySelectorAll('[data-lightbox-close]').forEach((el) => {
      el.addEventListener('click', closeLightbox);
    });

    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && !lightbox.hidden) closeLightbox();
    });
  }
})();
