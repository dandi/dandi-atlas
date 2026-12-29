const { devices } = require('@playwright/test');
const {
  test, expect, open, openAndSettle, settled, followHash, slowMeshes, visibleMeshes, search,
} = require('./viewer');
const { index, atlasKeys, loadAtlas } = require('./atlas-data');

const allen = loadAtlas('allen_ccf');

// Isocortex, OLF, HPF, CTXsp, STR, PAL, TH, HY, MB, P, MY, CB
const ALLEN_DIVISIONS = [315, 698, 1089, 703, 477, 803, 549, 1097, 313, 771, 354, 512];
const ALLEN_FIRST_VIEW = allen.visibleMeshes(ALLEN_DIVISIONS);
const firstView = (atlas) => (atlas === allen ? ALLEN_FIRST_VIEW : [atlas.rootId]);

const panel = (page) => page.locator('#region-panel');
const subjectOf = (asset) => asset.path.split('/')[0];
const regionIdsOf = (assets) => [...new Set(assets.flatMap(asset => asset.regions.map(region => region.id)))];

test.describe('landing page', () => {
  test('shows every atlas with its counts and opens the one that is picked', async ({ page }) => {
    await page.goto('./?debug=1');
    await expect(page.locator('.atlas-card')).toHaveCount(index.length);
    for (const atlas of index) {
      const card = page.locator(`.atlas-card[data-atlas-key="${atlas.key}"]`);
      await expect(card).toContainText(atlas.name);
      await expect(card).toContainText(atlas.file_count.toLocaleString('en-US'));
    }

    await page.locator('.atlas-card[data-atlas-key="d99"]').click();
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(firstView(loadAtlas('d99')));
    await expect(page).toHaveURL(/atlas=d99/);

    await page.goBack();
    await expect(page.locator('.atlas-card').first()).toBeVisible();
  });
});

for (const key of atlasKeys) {
  test.describe(key, () => {
    const atlas = loadAtlas(key);

    test('first view', async ({ page }) => {
      await openAndSettle(page, `?atlas=${key}`);
      expect(await visibleMeshes(page)).toEqual(firstView(atlas));
      // Meshes load only when a view shows them.
      expect(page.meshRequests).toBe(firstView(atlas).length);
      await expect(panel(page)).toContainText(atlas.index.file_count.toLocaleString('en-US'));
      await expect(page.locator('#atlas-selector')).toHaveValue(key);
    });

    test('dandiset link', async ({ page }) => {
      const dandisetId = atlas.index.dandisets[0];
      await openAndSettle(page, `?atlas=${key}#dandiset=${dandisetId}`);
      await expect(panel(page)).toContainText(`Dandiset ${dandisetId}`);
      expect(await visibleMeshes(page)).toEqual(atlas.visibleMeshes(atlas.regionsOf(dandisetId)));
    });

    test('region link', async ({ page }) => {
      const [id, region] = Object.entries(atlas.regions)
        .find(([regionId, entry]) => entry.file_count > 0 && atlas.hasMesh(regionId) && Number(regionId) !== atlas.rootId);
      await openAndSettle(page, `?atlas=${key}#region=${id}`);
      await expect(panel(page)).toContainText(region.name);
      expect(await visibleMeshes(page)).toEqual(atlas.visibleMeshes([Number(id)]));
    });
  });
}

test.describe('links into the Allen atlas', () => {
  test('several regions', async ({ page }) => {
    await openAndSettle(page, '?atlas=allen_ccf#region=672,382,985');
    expect(await visibleMeshes(page)).toEqual(allen.visibleMeshes([672, 382, 985]));
  });

  test('a region without a mesh shows the nearest ancestor that has one', async ({ page }) => {
    const id = allen.manifest.no_mesh.find(regionId => allen.structures[regionId] && !allen.hasMesh(regionId));
    await openAndSettle(page, `?atlas=allen_ccf#region=${id}`);
    expect(await visibleMeshes(page)).toEqual(allen.visibleMeshes([id]));
  });

  test('one subject', async ({ page }) => {
    const subject = subjectOf(allen.assets['000458'][0]);
    const assets = allen.assets['000458'].filter(asset => subjectOf(asset) === subject);
    await openAndSettle(page, `?atlas=allen_ccf#dandiset=000458&subject=${subject}`);
    expect(await visibleMeshes(page)).toEqual(allen.visibleMeshes(regionIdsOf(assets)));
    // This dandiset records electrode positions.
    await expect(page.locator('#electrode-control-row')).toBeVisible();
  });

  test('one session', async ({ page }) => {
    const asset = allen.assets['000021'][0];
    await openAndSettle(page, `?atlas=allen_ccf#dandiset=000021&subject=${subjectOf(asset)}&session=${asset.asset_id}`);
    expect(await visibleMeshes(page)).toEqual(allen.visibleMeshes(regionIdsOf([asset])));
  });

  test('a dandiset that is only in other atlases opens one of them', async ({ page }) => {
    const other = index.find(atlas => atlas.key === 'nmt');
    const dandisetId = other.dandisets.find(id => index.every(atlas => atlas === other || !atlas.dandisets.includes(id)));
    await openAndSettle(page, `?atlas=allen_ccf#dandiset=${dandisetId}`);
    await expect(page).toHaveURL(new RegExp(`atlas=nmt.*#dandiset=${dandisetId}$`));
    await expect(panel(page)).toContainText(`Dandiset ${dandisetId}`);
    await expect(page.locator('#link-notice')).toContainText(other.name);
  });

  test('an unknown dandiset opens the first view and says why', async ({ page }) => {
    await openAndSettle(page, '?atlas=allen_ccf#dandiset=999999');
    expect(await visibleMeshes(page)).toEqual(ALLEN_FIRST_VIEW);
    await expect(page.locator('#link-notice')).toContainText('999999');
  });
});

test.describe('moving around', () => {
  test('a dandiset card, Back to all Dandisets, and the browser Back button', async ({ page }) => {
    const dandisetId = allen.index.dandisets[0];
    const dandisetMeshes = allen.visibleMeshes(allen.regionsOf(dandisetId));
    await openAndSettle(page, '?atlas=allen_ccf');

    await page.locator(`.dandiset-card[data-dandiset-id="${dandisetId}"]`).click();
    await expect(page).toHaveURL(new RegExp(`#dandiset=${dandisetId}$`));
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(dandisetMeshes);

    await page.locator('#dandiset-back-btn').click();
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(ALLEN_FIRST_VIEW);

    await page.goBack();
    await expect(panel(page)).toContainText(`Dandiset ${dandisetId}`);
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(dandisetMeshes);
  });

  test('hiding and showing the regions of a dandiset', async ({ page }) => {
    const all = allen.visibleMeshes(allen.regionsOf('000021'));
    await openAndSettle(page, '?atlas=allen_ccf#dandiset=000021');

    const checkbox = page.locator('.region-visibility-row input').first();
    const meshId = allen.meshFor(Number(await checkbox.getAttribute('data-region-id')));
    await checkbox.uncheck();
    expect(await visibleMeshes(page)).toEqual(all.filter(id => id !== meshId));
    await checkbox.check();
    expect(await visibleMeshes(page)).toEqual(all);

    await page.locator('#toggle-all-region-visibility').click();
    expect(await visibleMeshes(page)).toEqual([allen.rootId]);
  });

  test('the opacity slider goes down and back to solid', async ({ page }) => {
    await openAndSettle(page, '?atlas=nmt');
    const material = () => page.evaluate(id => {
      const { opacity, transparent } = window.__debug.meshObjects[id].material;
      return { opacity, transparent };
    }, loadAtlas('nmt').rootId);
    await page.locator('#region-opacity').fill('0.4');
    expect(await material()).toEqual({ opacity: 0.4, transparent: true });
    await page.locator('#region-opacity').fill('1');
    expect(await material()).toEqual({ opacity: 1, transparent: false });
  });
});

// Each of these ends in a view that was reached while meshes were on the way,
// and must look the same as opening that view directly.
test.describe('changing the view while meshes load', () => {
  test('from one dandiset to another', async ({ page }) => {
    await slowMeshes(page, allen.rootId);
    await open(page, '?atlas=allen_ccf#dandiset=000017');
    await expect(panel(page)).toContainText('Dandiset 000017');
    await followHash(page, 'dandiset=000003');
    await expect(panel(page)).toContainText('Dandiset 000003');
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(allen.visibleMeshes(allen.regionsOf('000003')));
  });

  test('from the first view to a region', async ({ page }) => {
    await slowMeshes(page, allen.rootId);
    await open(page, '?atlas=allen_ccf');
    await expect(panel(page)).toContainText('Whole brain');
    await followHash(page, 'region=672');
    await expect(panel(page)).toContainText('Caudoputamen');
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(allen.visibleMeshes([672]));
  });

  test('back to the first view', async ({ page }) => {
    await slowMeshes(page, allen.rootId);
    await open(page, '?atlas=allen_ccf#dandiset=000017');
    await page.locator('#dandiset-back-btn').click();
    await settled(page);
    expect(await visibleMeshes(page)).toEqual(ALLEN_FIRST_VIEW);
  });

  test('to another atlas, when the data of the one in between arrives last', async ({ page }) => {
    const d99 = loadAtlas('d99');
    let release;
    const released = new Promise(resolve => { release = resolve; });
    await page.route(/\/atlases\/nmt\/.*\.json/, async route => {
      await released;
      await route.continue();
    });
    await slowMeshes(page, allen.rootId);
    await open(page, '?atlas=allen_ccf');
    await expect(panel(page)).toContainText('Whole brain');
    await page.locator('#atlas-selector').selectOption('nmt');
    await page.locator('#atlas-selector').selectOption('d99');
    await settled(page);

    const late = page.waitForResponse(/\/atlases\/nmt\/dandiset_assets\.json/);
    release();
    await (await late).finished();
    await settled(page);
    await expect(panel(page)).toContainText(d99.index.file_count.toLocaleString('en-US'));
    expect(await visibleMeshes(page)).toEqual(firstView(d99));
  });
});

test.describe('search', () => {
  const results = (page) => page.locator('.search-result');

  test('finds regions, dandisets, or neither', async ({ page }) => {
    await openAndSettle(page, '?atlas=allen_ccf');

    await search(page, 'caudoputamen');
    await expect(page.locator('.tree-node-content[data-id="672"]')).toBeVisible();
    await expect(page.locator('.tree-node-content[data-id="313"]')).toBeHidden();

    await search(page, 'https://dandiarchive.org/dandiset/000021/draft');
    await expect(results(page)).toHaveCount(1);
    await expect(results(page)).toContainText('000021');
    await expect(page.locator('#search-empty')).toHaveText('No brain regions match.');

    await search(page, 'no such thing');
    await expect(results(page)).toHaveCount(0);
    await expect(page.locator('#search-empty')).toContainText('No brain regions or dandisets match');

    await search(page, '');
    await expect(page.locator('#search-empty')).toBeHidden();
    await expect(page.locator('.tree-node-content[data-id="313"]')).toBeVisible();
  });

  test('opens a dandiset in another atlas', async ({ page }) => {
    const d99 = loadAtlas('d99');
    const dandisetId = d99.index.dandisets.find(id => !allen.index.dandisets.includes(id));
    await openAndSettle(page, '?atlas=allen_ccf');
    await search(page, dandisetId);
    await page.locator('.search-result[data-atlas-key="d99"]').click();
    await expect(panel(page)).toContainText(`Dandiset ${dandisetId}`);
    await settled(page);
    await expect(page.locator('#atlas-selector')).toHaveValue('d99');
    expect(await visibleMeshes(page)).toEqual(d99.visibleMeshes(d99.regionsOf(dandisetId)));
  });
});

test.describe('on a phone', () => {
  const { defaultBrowserType, ...phone } = devices['iPhone 13'];
  test.use(phone);

  test('choosing a search result shows its details', async ({ page }) => {
    await openAndSettle(page, '?atlas=allen_ccf');
    await expect(page.locator('#sidebar-right')).toBeHidden();
    await search(page, '000021');
    await page.locator('.search-result').tap();
    await expect(panel(page)).toBeVisible();
    await expect(panel(page)).toContainText('Dandiset 000021');
    await settled(page);
  });
});
