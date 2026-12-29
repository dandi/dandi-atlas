// Helpers that open the viewer and read what it shows.
const base = require('@playwright/test');

// Every test fails if the page throws or logs an error.
const test = base.test.extend({
  page: async ({ page }, use) => {
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (message.type() !== 'error') return;
      const { url } = message.location();
      // The viewer asks for the electrode file of every dandiset it opens, and
      // most dandisets have none.
      if (/\/electrodes\/\d+\.json/.test(url) && message.text().includes('404')) return;
      errors.push(`${message.text()} ${url}`);
    });
    page.pendingMeshes = new Set();
    page.meshRequests = 0;
    page.on('request', request => {
      if (!isMesh(request.url())) return;
      page.meshRequests++;
      page.pendingMeshes.add(request);
    });
    page.on('requestfinished', request => page.pendingMeshes.delete(request));
    page.on('requestfailed', request => page.pendingMeshes.delete(request));
    await use(page);
    base.expect(errors, 'errors on the page').toEqual([]);
  },
});

const isMesh = (url) => /\/meshes\/\d+\.glb/.test(url);

// Wait until the view is complete: data loaded and every mesh in place.
async function settled(page) {
  await page.waitForFunction(() => (
    window.__debug
    && !document.body.classList.contains('landing-active')
    && document.getElementById('loading-overlay').classList.contains('hidden')
  ), null, { timeout: 60_000 });
  let quiet = 0;
  await base.expect.poll(async () => {
    const progressHidden = await page.evaluate(
      () => document.getElementById('mesh-progress').classList.contains('hidden'));
    quiet = progressHidden && page.pendingMeshes.size === 0 ? quiet + 1 : 0;
    return quiet;
  }, { intervals: [100], timeout: 60_000, message: 'meshes to finish loading' }).toBeGreaterThanOrEqual(4);
}

// target is what follows the site address, such as "?atlas=nmt#region=5".
async function open(page, target) {
  const url = new URL(target, 'http://viewer/');
  url.searchParams.set('debug', '1');
  await page.goto(`.${url.pathname}${url.search}${url.hash}`);
}

async function openAndSettle(page, target) {
  await open(page, target);
  await settled(page);
}

// Go to another view of the open page, as a click on a link would.
async function followHash(page, hash) {
  await page.evaluate(value => { window.location.hash = value; }, hash);
}

// Hold each mesh back for a different time, so that they arrive late and out
// of order. The brain outline is not delayed, since the viewer waits for it.
async function slowMeshes(page, rootId) {
  let count = 0;
  await page.route(isMesh, async route => {
    if (!route.request().url().includes(`/${rootId}.glb`)) {
      await new Promise(resolve => setTimeout(resolve, 300 + (count++ * 137) % 1200));
    }
    await route.continue().catch(() => {});
  });
}

const visibleMeshes = (page) => page.evaluate(() => Object.entries(window.__debug.meshObjects)
  .filter(([, mesh]) => mesh.visible)
  .map(([id]) => Number(id))
  .sort((a, b) => a - b));

async function search(page, text) {
  await page.locator('#search-box').fill(text);
}

module.exports = {
  test, expect: base.expect, open, openAndSettle, settled, followHash, slowMeshes, visibleMeshes, search,
};
