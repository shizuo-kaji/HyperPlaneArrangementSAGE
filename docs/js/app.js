// Application shell: manages tabs, KaTeX refresh, resize, and particle animation.

import { applyI18n, renderMath } from './i18n.js';
import { initArrangementsTab } from './tab_arrangements.js';
import { initChambersTab } from './tab_chambers.js';
import { initRecon2dTab } from './tab_recon2d.js';
import { initRecon3dTab } from './tab_recon3d.js';

function boot() {
  document.documentElement.lang = 'en';
  applyI18n();

  const tabs = {
    arrangements: initArrangementsTab(),
    chambers: initChambersTab(),
    recon2d: initRecon2dTab(),
    recon3d: initRecon3dTab(),
  };

  let activeTabId = 'arrangements';
  const tabBtns = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-panel');

  function switchTab(id) {
    if (!tabs[id]) return;
    if (tabs[activeTabId]?.onDeactivate) tabs[activeTabId].onDeactivate();
    activeTabId = id;
    tabBtns.forEach((btn) => {
      const match = btn.dataset.tab === id;
      btn.classList.toggle('active', match);
      btn.setAttribute('aria-selected', match ? 'true' : 'false');
    });
    panels.forEach((panel) => {
      panel.classList.toggle('active', panel.id === `panel-${id}`);
    });
    if (tabs[id]?.onActivate) tabs[id].onActivate();
  }

  tabBtns.forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Re-render KaTeX once deferred katex script finishes loading
  window.addEventListener('load', () => {
    renderMath(document);
  });

  window.addEventListener('resize', () => {
    const active = tabs[activeTabId];
    if (active?.onResize) active.onResize();
  });

  // 20 fps animation loop for RK4 particles in active 2D/3D reconstruction tabs
  let lastTick = 0;
  function frame(ts) {
    if (ts - lastTick >= 50) {
      lastTick = ts;
      const active = tabs[activeTabId];
      if (active?.tick) active.tick();
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

boot();
