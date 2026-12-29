// Reads the committed data files. The tests work out what the viewer should
// show from these files, so the nightly data update does not break them.
const fs = require('fs');
const path = require('path');

const DATA = path.join(__dirname, '..', 'data');
const readJson = (...parts) => JSON.parse(fs.readFileSync(path.join(DATA, ...parts), 'utf8'));

const index = readJson('atlases_index.json').atlases;
const atlasKeys = index.map(atlas => atlas.key);

const cache = {};

function loadAtlas(key) {
  if (cache[key]) return cache[key];
  const dir = path.join(DATA, 'atlases', key);

  const structures = {};
  (function flatten(nodes) {
    for (const node of nodes) {
      structures[node.id] = node;
      flatten(node.children || []);
    }
  })(readJson('atlases', key, 'structure_graph.json'));

  const manifest = readJson('atlases', key, 'mesh_manifest.json');
  const hasMesh = (id) => fs.existsSync(path.join(dir, 'meshes', `${id}.glb`));

  const atlas = {
    key,
    dir,
    index: index.find(entry => entry.key === key),
    structures,
    regions: readJson('atlases', key, 'dandi_regions.json'),
    assets: readJson('atlases', key, 'dandiset_assets.json'),
    manifest,
    rootId: manifest.root_id,
    hasMesh,

    // The region's own mesh or, when it has none, the nearest ancestor's.
    meshFor(id) {
      let current = id;
      while (current != null && !hasMesh(current)) {
        current = structures[current]?.parent_structure_id;
      }
      return current ?? null;
    },

    // Regions that list the dandiset directly, not through a sub-region.
    regionsOf(dandisetId) {
      return Object.entries(atlas.regions)
        .filter(([, region]) => region.dandisets.includes(dandisetId))
        .map(([id]) => Number(id));
    },

    // Every mesh that should be visible when these regions are shown: theirs
    // plus the brain outline.
    visibleMeshes(regionIds) {
      const ids = new Set(regionIds.map(id => atlas.meshFor(id)));
      ids.add(atlas.rootId);
      return [...ids].filter(id => id != null).sort((a, b) => a - b);
    },
  };
  cache[key] = atlas;
  return atlas;
}

// Bounding box of a mesh, from the header of its .glb file.
function meshBox(atlas, meshId) {
  const file = fs.readFileSync(path.join(atlas.dir, 'meshes', `${meshId}.glb`));
  const header = JSON.parse(file.toString('utf8', 20, 20 + file.readUInt32LE(12)));
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const mesh of header.meshes) {
    for (const primitive of mesh.primitives) {
      const position = header.accessors[primitive.attributes.POSITION];
      for (let axis = 0; axis < 3; axis++) {
        min[axis] = Math.min(min[axis], position.min[axis]);
        max[axis] = Math.max(max[axis], position.max[axis]);
      }
    }
  }
  return { min, max };
}

module.exports = { DATA, readJson, index, atlasKeys, loadAtlas, meshBox };
