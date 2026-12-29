// Checks on the committed data files. These need no browser.
const fs = require('fs');
const path = require('path');
const { test, expect } = require('@playwright/test');
const { readJson, index, atlasKeys, loadAtlas, meshBox } = require('./atlas-data');

for (const key of atlasKeys) {
  test.describe(`${key} data`, () => {
    const atlas = loadAtlas(key);

    test('no file is listed twice', () => {
      const repeated = [];
      for (const [dandisetId, assets] of Object.entries(atlas.assets)) {
        const ids = assets.map(asset => asset.asset_id);
        if (new Set(ids).size !== ids.length) repeated.push(dandisetId);
      }
      expect(repeated).toEqual([]);
    });

    test('file and dandiset counts match the file list', () => {
      const direct = {};  // region -> files that name the region
      const total = {};   // region -> files that name the region or a sub-region
      const add = (counts, id, dandisetId, assetId) => {
        counts[id] ??= { files: new Set(), dandisets: new Set() };
        counts[id].files.add(`${dandisetId}/${assetId}`);
        counts[id].dandisets.add(dandisetId);
      };
      for (const [dandisetId, assets] of Object.entries(atlas.assets)) {
        for (const asset of assets) {
          for (const { id } of asset.regions) {
            add(direct, id, dandisetId, asset.asset_id);
            for (let at = id; at != null; at = atlas.structures[at]?.parent_structure_id) {
              add(total, at, dandisetId, asset.asset_id);
            }
          }
        }
      }

      const wrong = [];
      for (const [id, region] of Object.entries(atlas.regions)) {
        const expected = [
          direct[id]?.files.size ?? 0, direct[id]?.dandisets.size ?? 0,
          total[id]?.files.size ?? 0, total[id]?.dandisets.size ?? 0,
        ];
        const found = [
          region.file_count, region.dandiset_count,
          region.total_file_count, region.total_dandiset_count,
        ];
        if (String(expected) !== String(found)) wrong.push({ id, expected, found });
      }
      expect(wrong).toEqual([]);
      expect(Object.keys(total).filter(id => !atlas.regions[id])).toEqual([]);

      const root = total[atlas.rootId];
      expect(atlas.index.file_count).toBe(root.files.size);
      expect(atlas.index.dandiset_count).toBe(root.dandisets.size);
      expect(atlas.index.dandisets).toEqual([...root.dandisets].sort());
      expect(atlas.index.regions_with_data).toBe(Object.keys(direct).length);
    });

    test('every region with data is in the hierarchy and has something to draw', () => {
      const ids = Object.keys(atlas.regions).map(Number);
      expect(ids.filter(id => !atlas.structures[id])).toEqual([]);
      expect(ids.filter(id => atlas.meshFor(id) === null)).toEqual([]);
      expect(atlas.hasMesh(atlas.rootId)).toBe(true);
    });

    // Electrodes in the wrong unit or with swapped axes land outside the
    // regions that their own file names. A few strays are normal: some probes
    // extend past the brain, and region labels are not exact.
    test('electrodes lie in the regions that their files name', () => {
      const dir = path.join(atlas.dir, 'electrodes');
      const dandisets = fs.existsSync(dir)
        ? fs.readdirSync(dir).map(name => path.basename(name, '.json')).filter(id => atlas.index.dandisets.includes(id))
        : [];
      test.skip(dandisets.length === 0, 'This atlas has no electrode positions.');

      const boxes = {};
      const boxFor = (regionId) => {
        const meshId = atlas.meshFor(regionId);
        return (boxes[meshId] ??= meshBox(atlas, meshId));
      };
      const brain = boxFor(atlas.rootId);
      const margin = (brain.max[0] - brain.min[0]) / 60;
      const inside = (point, { min, max }) => point.every(
        (value, axis) => value >= min[axis] - margin && value <= max[axis] + margin);

      const misplaced = {};
      for (const dandisetId of dandisets) {
        const files = new Map(atlas.assets[dandisetId].map(asset => [asset.asset_id, asset]));
        let count = 0;
        let placed = 0;
        for (const [assetId, points] of Object.entries(readJson('atlases', key, 'electrodes', `${dandisetId}.json`))) {
          const regionBoxes = (files.get(assetId)?.regions || [])
            .filter(region => region.id !== atlas.rootId)
            .map(region => boxFor(region.id));
          if (regionBoxes.length === 0) continue;
          for (const point of points) {
            count++;
            if (regionBoxes.some(box => inside(point, box))) placed++;
          }
        }
        if (count > 0 && placed / count < 0.5) misplaced[dandisetId] = `${placed} of ${count} in place`;
      }
      expect(misplaced).toEqual({});
    });
  });
}

test('every dandiset has a title', () => {
  const titles = readJson('dandiset_titles.json');
  const ids = new Set(index.flatMap(atlas => atlas.dandisets));
  expect([...ids].filter(id => !titles[id])).toEqual([]);
});
