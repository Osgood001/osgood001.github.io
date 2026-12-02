(() => {
  // 1. Theme toggle & Giscus sync
  const root = document.documentElement;
  const toggleBtn = document.getElementById('theme-toggle');

  function currentTheme() {
    return root.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  }

  function syncGiscusTheme(theme) {
    const giscusScript = document.querySelector('script[src*="giscus.app/client.js"]');
    if (giscusScript) {
      giscusScript.setAttribute('data-theme', theme === 'dark' ? 'dark_dimmed' : 'light');
    }
    const iframe = document.querySelector('iframe.giscus-frame');
    if (iframe && iframe.contentWindow) {
      iframe.contentWindow.postMessage(
        { giscus: { setConfig: { theme: theme === 'dark' ? 'dark_dimmed' : 'light' } } },
        'https://giscus.app'
      );
    }
  }

  syncGiscusTheme(currentTheme());

  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      const next = currentTheme() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try {
        localStorage.setItem('osgood-theme', next);
      } catch (e) {}
      syncGiscusTheme(next);
    });
  }

  window.addEventListener('message', (ev) => {
    if (ev.origin === 'https://giscus.app') {
      syncGiscusTheme(currentTheme());
    }
  });

  // 2. Wrap markdown tables for horizontal mobile scrolling
  document.querySelectorAll('.prose table').forEach((table) => {
    if (table.parentElement && table.parentElement.classList.contains('table-wrap')) return;
    const wrap = document.createElement('div');
    wrap.className = 'table-wrap';
    table.parentNode.insertBefore(wrap, table);
    wrap.appendChild(table);
  });

  // 3. Homepage Tag Filter (with #tag= URL hash sync)
  const tagBar = document.getElementById('home-tag-bar');
  if (tagBar) {
    const pills = [...tagBar.querySelectorAll('[data-tag-filter]')];
    const items = [...document.querySelectorAll('.feed-item')];
    const years = [...document.querySelectorAll('.year-group')];
    const pickers = [...document.querySelectorAll('[data-tag-pick]')];
    const statusEl = document.getElementById('home-filter-status');

    function applyTagFilter(tag, updateHash) {
      const normalized = tag || 'all';
      let shown = 0;

      pills.forEach((btn) => {
        const match = btn.getAttribute('data-tag-filter') === normalized;
        btn.classList.toggle('is-active', match);
        btn.setAttribute('aria-pressed', match ? 'true' : 'false');
      });

      items.forEach((el) => {
        const raw = el.getAttribute('data-tags') || '';
        const tags = raw ? raw.split('|') : [];
        const visible = normalized === 'all' || tags.includes(normalized);
        el.style.display = visible ? '' : 'none';
        if (visible) shown += 1;
      });

      years.forEach((yg) => {
        const hasVisible = [...yg.querySelectorAll('.feed-item')].some(
          (item) => item.style.display !== 'none'
        );
        yg.style.display = hasVisible ? '' : 'none';
      });

      if (statusEl) {
        if (normalized === 'all') {
          statusEl.hidden = true;
          statusEl.textContent = '';
        } else {
          statusEl.hidden = false;
          statusEl.textContent = `当前筛选：#${normalized}（共 ${shown} 篇）`;
        }
      }

      if (updateHash) {
        if (normalized === 'all') {
          history.replaceState(null, '', window.location.pathname);
        } else {
          history.replaceState(null, '', `#tag=${encodeURIComponent(normalized)}`);
        }
      }
    }

    pills.forEach((btn) => {
      btn.addEventListener('click', () => {
        applyTagFilter(btn.getAttribute('data-tag-filter'), true);
      });
    });

    pickers.forEach((btn) => {
      btn.addEventListener('click', () => {
        const picked = btn.getAttribute('data-tag-pick');
        applyTagFilter(picked, true);
        tagBar.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });
    });

    const m = window.location.hash.match(/^#tag=(.+)$/);
    if (m) {
      const initial = decodeURIComponent(m[1]);
      if (pills.some((b) => b.getAttribute('data-tag-filter') === initial)) {
        applyTagFilter(initial, false);
      }
    }
  }

  // 4. Article TOC & Scroll-Spy
  const prose = document.querySelector('.article-main .prose');
  const tocDesktopAside = document.querySelector('.article-toc');
  const tocDesktopNav = document.querySelector('[data-toc-desktop]');
  const tocMobileWrap = document.querySelector('.toc-mobile');
  const tocMobileNav = document.querySelector('[data-toc-mobile]');
  const articleShell = document.querySelector('.article-shell');

  if (prose && (tocDesktopNav || tocMobileNav)) {
    const headings = [...prose.querySelectorAll('h2, h3')].filter((h) => h.textContent.trim());
    if (!headings.length) {
      if (tocDesktopAside) tocDesktopAside.hidden = true;
      if (tocMobileWrap) tocMobileWrap.hidden = true;
      if (articleShell) articleShell.classList.add('article-shell--no-toc');
    } else {
      const used = new Set();
      const slugify = (text, idx) => {
        const s = text
          .trim()
          .toLowerCase()
          .normalize('NFKD')
          .replace(/[\u0300-\u036f]/g, '')
          .replace(/[^\p{Letter}\p{Number}]+/gu, '-')
          .replace(/^-+|-+$/g, '');
        return s || `section-${idx + 1}`;
      };

      const buildMenu = () => {
        const rootUl = document.createElement('ul');
        rootUl.className = 'toc-list';
        let curH2Li = null;
        let subUl = null;

        headings.forEach((h, i) => {
          if (!h.id) {
            let id = slugify(h.textContent, i);
            const base = id;
            let n = 2;
            while (used.has(id) || (document.getElementById(id) && document.getElementById(id) !== h)) {
              id = `${base}-${n++}`;
            }
            h.id = id;
          }
          used.add(h.id);

          const li = document.createElement('li');
          const a = document.createElement('a');
          a.className = 'toc-link';
          a.href = `#${h.id}`;
          a.textContent = h.textContent.trim();
          li.append(a);

          if (h.tagName === 'H3' && curH2Li) {
            if (!subUl) {
              subUl = document.createElement('ul');
              subUl.className = 'toc-sublist';
              curH2Li.append(subUl);
            }
            subUl.append(li);
          } else {
            rootUl.append(li);
            curH2Li = h.tagName === 'H2' ? li : null;
            subUl = null;
          }
        });
        return rootUl;
      };

      if (tocDesktopNav && tocDesktopAside) {
        tocDesktopNav.append(buildMenu());
        tocDesktopAside.hidden = false;
      }
      if (tocMobileNav) {
        tocMobileNav.append(buildMenu());
      }

      if (tocMobileWrap) {
        const mobileMq = window.matchMedia('(max-width: 1079px)');
        if (mobileMq.matches) tocMobileWrap.open = false;
      }

      // Scroll-spy for desktop TOC
      const desktopLinks = tocDesktopNav ? [...tocDesktopNav.querySelectorAll('.toc-link')] : [];
      if (desktopLinks.length && 'IntersectionObserver' in window) {
        const setActive = (id) => {
          desktopLinks.forEach((link) => {
            link.classList.toggle('is-active', link.getAttribute('href') === `#${id}`);
          });
        };
        const observer = new IntersectionObserver(
          (entries) => {
            const visible = entries.filter((e) => e.isIntersecting);
            if (visible.length) {
              setActive(visible[0].target.id);
            }
          },
          { rootMargin: '-70px 0px -70% 0px', threshold: 0.01 }
        );
        headings.forEach((h) => observer.observe(h));
      }
    }
  }

  // 5. Gallery filter + Unified Lightbox (Gallery & Article images)
  const galleryCards = [...document.querySelectorAll('.gallery-card')];
  const galleryFilters = [...document.querySelectorAll('[data-gallery-filter]')];

  if (galleryFilters.length && galleryCards.length) {
    galleryFilters.forEach((btn) => {
      btn.addEventListener('click', () => {
        const cat = btn.getAttribute('data-gallery-filter');
        galleryFilters.forEach((b) => {
          const on = b === btn;
          b.classList.toggle('is-active', on);
          b.setAttribute('aria-pressed', on ? 'true' : 'false');
        });
        galleryCards.forEach((card) => {
          const match = cat === 'all' || card.getAttribute('data-gallery-category') === cat;
          card.style.display = match ? '' : 'none';
        });
      });
    });
  }

  const lightbox = document.getElementById('lightbox');
  if (lightbox) {
    const lbImg = document.getElementById('lightbox-img');
    const lbCounter = document.getElementById('lightbox-counter');
    const lbTitle = document.getElementById('lightbox-title');
    const lbMeta = document.getElementById('lightbox-meta');
    const lbQuote = document.getElementById('lightbox-quote');
    const lbCitation = document.getElementById('lightbox-citation');
    const btnPrev = lightbox.querySelector('[data-lightbox-prev]');
    const btnNext = lightbox.querySelector('[data-lightbox-next]');
    const closers = lightbox.querySelectorAll('[data-lightbox-close]');

    let activeList = [];
    let activeIdx = 0;

    function renderLightbox(idx) {
      if (!activeList.length) return;
      activeIdx = (idx + activeList.length) % activeList.length;
      const item = activeList[activeIdx];
      lbImg.src = item.src;
      lbImg.alt = item.title || '';
      lbCounter.textContent = activeList.length > 1 ? `${activeIdx + 1} / ${activeList.length}` : '';
      lbTitle.textContent = item.title || '';
      lbMeta.textContent = item.meta || '';
      lbMeta.hidden = !item.meta;
      lbQuote.textContent = item.quote ? `“${item.quote}”` : '';
      lbQuote.hidden = !item.quote;

      if (item.citationUrl) {
        lbCitation.href = item.citationUrl;
        lbCitation.innerHTML = item.citationTitle
          ? `出自《${item.citationTitle}》 <span aria-hidden="true">↗</span>`
          : `前往原文出处 <span aria-hidden="true">↗</span>`;
        lbCitation.hidden = false;
      } else {
        lbCitation.hidden = true;
      }

      const multi = activeList.length > 1;
      btnPrev.hidden = !multi;
      btnNext.hidden = !multi;
    }

    function openLightbox(items, idx) {
      activeList = items;
      renderLightbox(idx);
      lightbox.hidden = false;
      document.body.style.overflow = 'hidden';
    }

    function closeLightbox() {
      lightbox.hidden = true;
      document.body.style.overflow = '';
    }

    // Bind gallery triggers
    const galleryTriggers = [...document.querySelectorAll('[data-lightbox-item]')];
    if (galleryTriggers.length) {
      galleryTriggers.forEach((btn) => {
        btn.addEventListener('click', () => {
          const visibleItems = galleryTriggers
            .filter((el) => {
              const card = el.closest('.gallery-card');
              return !card || card.style.display !== 'none';
            })
            .map((el) => ({
              el,
              src: el.getAttribute('data-src'),
              title: el.getAttribute('data-title'),
              meta: el.getAttribute('data-meta'),
              quote: el.getAttribute('data-quote'),
              citationTitle: el.getAttribute('data-citation-title'),
              citationUrl: el.getAttribute('data-citation-url'),
            }));
          const startIdx = Math.max(0, visibleItems.findIndex((it) => it.el === btn));
          openLightbox(visibleItems, startIdx);
        });
      });
    }

    // Bind article inline zoomable images
    const proseImgs = [...document.querySelectorAll('.prose img[data-zoomable], .prose figure img')];
    if (proseImgs.length) {
      const articleItems = proseImgs.map((img) => {
        const fig = img.closest('figure');
        const cap = fig ? fig.querySelector('figcaption') : null;
        return {
          src: img.currentSrc || img.src,
          title: (cap && cap.textContent.trim()) || img.alt || '',
          meta: '',
          quote: '',
          citationUrl: '',
        };
      });
      proseImgs.forEach((img, idx) => {
        img.addEventListener('click', () => openLightbox(articleItems, idx));
      });
    }

    btnPrev.addEventListener('click', () => renderLightbox(activeIdx - 1));
    btnNext.addEventListener('click', () => renderLightbox(activeIdx + 1));
    closers.forEach((c) => c.addEventListener('click', closeLightbox));

    document.addEventListener('keydown', (ev) => {
      if (lightbox.hidden) return;
      if (ev.key === 'Escape') closeLightbox();
      if (ev.key === 'ArrowLeft') renderLightbox(activeIdx - 1);
      if (ev.key === 'ArrowRight') renderLightbox(activeIdx + 1);
    });
  }

  // 6. Highlight figure target when coming from Gallery Citation link (#fig-NN)
  if (window.location.hash && window.location.hash.startsWith('#fig-')) {
    const targetFig = document.getElementById(window.location.hash.slice(1));
    if (targetFig) {
      targetFig.classList.add('is-highlighted');
      setTimeout(() => {
        targetFig.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 150);
      setTimeout(() => targetFig.classList.remove('is-highlighted'), 4000);
    }
  }
})();
