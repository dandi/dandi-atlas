import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// Cache key for the GLB meshes. They change only when an atlas is rebuilt
// from source, so this stays a manual constant: bump it in the PR that
// commits new meshes. The JSON data files change nightly and are keyed off
// the pipeline's own timestamp instead; see dataVersion().
const MESH_VERSION = '20260519';

// ── State ──────────────────────────────────────────────────────────────────
let scene, camera, renderer, controls, raycaster, mouse;
// Group that wraps every atlas-anchored object (meshes + electrode Points).
// Lights stay on `scene`, so a negative scale on this root would mirror only
// the rendered geometry and not the light directions. No mirror is applied
// today: every atlas renders in its on-disk orientation (the macaque and rat
// meshes are RAS, so +X is the subject's right). The group is kept so a
// viewer-side convention flip could be applied in one place if ever wanted.
let worldRoot;
let structureGraph = [];   // Allen hierarchy tree
let dandiRegions = {};     // structure_id -> {acronym, name, dandisets, ...}
let meshManifest = {};     // {data_structures, ancestor_structures, root_id}
let idToStructure = {};    // structure_id -> flat structure object
let meshObjects = {};      // structure_id -> THREE.Mesh
let selectedId = null;
// Ordered list of currently-selected region IDs. Length 0 = no selection
// (init view), 1 = single-region view (selectedId === selectedRegionIds[0]),
// N = multi-region view (selectedId === last element). The two writers are
// enterRegionView (single) and enterMultiRegionView (multi); both keep
// selectedId in sync as the "primary" (last clicked).
let selectedRegionIds = [];
let hoveredId = null;
let loadingCount = 0;
let brainCenter = new THREE.Vector3();

// ── Helpers ────────────────────────────────────────────────────────────────
function recreateOrbitControls(target) {
  if (controls) controls.dispose();
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.1;
  controls.rotateSpeed = 0.8;
  controls.zoomSpeed = 1.2;
  if (target) {
    controls.target.copy(target);
    controls.update();
  }
}

// ── Atlas Configuration ────────────────────────────────────────────────────
const ATLAS_CONFIGS = {
  allen_ccf: {
    name: "Allen CCF (Mouse)",
    dataPrefix: "data/atlases/allen_ccf/",
    camDist: 18000,
    cameraUp: [0, -1, 0],
    camOffset: [0, 0, 1],  // Z=Right in PIR, lateral view
    nearPlane: 1,
    farPlane: 100000,
    electrodeSize: 150,
    electrodePickThreshold: 180,
    rootOpacity: 0.06,
    coordSystem: 'allen',
    // The regions drawn in the init view: the 12 major divisions of the gray
    // matter, which tile the brain without overlapping. Drawing every region
    // stacked parents on top of their children, and the shared surfaces
    // flickered between the two colors.
    // Isocortex, OLF, HPF, CTXsp, STR, PAL, TH, HY, MB, P, MY, CB
    overviewRegionIds: [315, 698, 1089, 703, 477, 803, 549, 1097, 313, 771, 354, 512],
    attribution: 'Atlas: Allen Institute CCF',
    attributionUrl: 'https://atlas.brain-map.org/',
    regionLinkTemplate: 'https://atlas.brain-map.org/atlas#atlas=2&structure={id}',
  },
  d99: {
    name: "D99 v2.0 (Macaque)",
    dataPrefix: "data/atlases/d99/",
    camDist: 200,
    cameraUp: [0, 0, 1],
    camOffset: [1, 0, 0],  // X=Right in RAS, lateral view
    nearPlane: 0.1,
    farPlane: 1000,
    // Electrode visual size: 0.75 mm matches Allen CCF's ~1.5% of brain width
    // proportion (Allen uses 150 µm in a ~10,000 µm-wide brain). This is a
    // proportional calibration to keep visual identity consistent across
    // atlases — it is not a measurement of real electrode hardware (real
    // Neuropixels contacts are ~12 µm; we exaggerate so users can see them).
    // Re-calibrate when more macaque electrode datasets become available and
    // we have a clearer picture of typical session electrode counts and
    // recording-site distributions on macaque atlases. The pick threshold is
    // ~1.33× the visual size to keep hover picking forgiving without being
    // misleading. Same values across all three macaque atlases by convention
    // (D99, NMT, MEBRAINS share the mm-equivalent RAS coordinate scale).
    electrodeSize: 0.75,
    electrodePickThreshold: 1.0,
    rootOpacity: 0.3,
    coordSystem: 'ras',
    attribution: 'Atlas: D99 v2 (Saleem & Logothetis)',
    attributionUrl: 'https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/nonhuman/macaque_tempatl/atlas_d99v2.html',
    regionLinkTemplate: null,
  },
  nmt: {
    name: "NMT v2.0 sym (Macaque)",
    dataPrefix: "data/atlases/nmt/",
    camDist: 200,
    cameraUp: [0, 0, 1],
    camOffset: [1, 0, 0],  // X=Right in RAS, lateral view
    nearPlane: 0.1,
    farPlane: 1000,
    electrodeSize: 0.75,
    electrodePickThreshold: 1.0,
    rootOpacity: 0.3,
    coordSystem: 'ras',
    attribution: 'Atlas: NMT v2 (Jung et al. 2021)',
    attributionUrl: 'https://afni.nimh.nih.gov/pub/dist/doc/htmldoc/nonhuman/macaque_tempatl/template_nmtv2.html',
    regionLinkTemplate: null,
  },
  mebrains: {
    name: "MEBRAINS (Macaque)",
    dataPrefix: "data/atlases/mebrains/",
    camDist: 200,
    cameraUp: [0, 0, 1],
    camOffset: [1, 0, 0],  // X=Right in RAS, lateral view
    nearPlane: 0.1,
    farPlane: 1000,
    electrodeSize: 0.75,
    electrodePickThreshold: 1.0,
    rootOpacity: 0.25,
    coordSystem: 'ras',
    attribution: 'Atlas: MEBRAINS (EBRAINS)',
    attributionUrl: 'https://ebrains.eu/tools/mebrains',
    regionLinkTemplate: null,
  },
  whs_sd: {
    name: "WHS-SD v4 (Rat)",
    dataPrefix: "data/atlases/whs_sd/",
    // Waxholm space is RAS in mm; rat brain spans ~20 mm AP. Camera distance
    // and clipping picked to comfortably fit the brain at lateral view; tune
    // empirically once the meshes render.
    camDist: 60,
    cameraUp: [0, 0, 1],
    camOffset: [1, 0, 0],  // X=Right in RAS, lateral view
    nearPlane: 0.1,
    farPlane: 500,
    // Electrode dots calibrated proportionally for the rat brain (~half the
    // linear size of a macaque brain at the same atlas scale). DANDI 001699
    // doesn't ship atlas-frame coordinates anyway, so these are placeholders
    // for any future rat dandiset that does.
    electrodeSize: 0.3,
    electrodePickThreshold: 0.5,
    rootOpacity: 0.25,
    coordSystem: 'ras',
    attribution: 'Atlas: WHS-SD v4 (Kleven et al. 2023)',
    attributionUrl: 'https://www.nitrc.org/projects/whs-sd-atlas',
    regionLinkTemplate: null,
  },
};

// Short label shown before electrode coordinates in the hover tooltip.
// Each atlas has its own coordinate frame (Allen uses CCF µm in PIR;
// macaque atlases use native RAS mm), so the tooltip should not lie by
// calling everything "CCF".
const ATLAS_COORD_LABELS = {
  allen_ccf: 'CCF',
  d99: 'D99',
  nmt: 'NMT',
  mebrains: 'MEBRAINS',
  whs_sd: 'WHS',
};

let activeAtlasKey = 'allen_ccf';
let activeAtlas = ATLAS_CONFIGS.allen_ccf;

// Bumped by every loadAtlas call. Async work that touches the scene or the
// panels after an await captures the value first and bails out if it has
// moved on, so a superseded atlas load cannot add its meshes to the atlas
// that replaced it, and a view transition started on one atlas cannot apply
// its selection to the next.
let atlasLoadGeneration = 0;
function atlasChangedSince(gen) { return gen !== atlasLoadGeneration; }

// Single source of truth for which view the user is currently in. Set by the
// navigation functions (enterRegionView, enterDandisetView, enterSubjectViewFromURL,
// applyURLState's no-hash branch). Read by view-conditional logic such as
// the electrode auto-drop in showElectrodePointsForAssets.
//
// Values:
//   'init'     — atlas init view (root selected, no dandiset).
//   'region'   — a non-root region is selected (no dandiset).
//   'dandiset' — a dandiset is selected, no specific subject yet.
//   'subject'  — a subject within a dandiset is selected, no specific session.
//   'session'  — a specific session/asset is selected (electrodes typically shown).
//
// This is somewhat redundant with selectedId / selectedDandiset / etc. but
// centralizes the "what view" question so callers don't have to reconstruct
// it from multiple flags. The flags remain authoritative for their specific
// data (selectedId is the actual region ID); currentView is the categorical
// summary.
let currentView = 'init';

// Sets for quick lookups
let noMeshIds = new Set();
let dandisetToStructures = {};  // dandiset_id -> [structure_ids]
let dandisetTitles = {};        // dandiset_id -> title string
// The pipeline writes data/dandiset_titles.json for every dandiset any atlas
// lists. It is fetched once per page and merged into dandisetTitles, so the
// per-dandiset DANDI API requests are only needed for IDs the file lacks.
let dandisetTitlesPromise = null;
// Entries of data/atlases_index.json: each atlas's key, display name, and the
// dandisets it covers. Lets search and links reach dandisets that are not in
// the loaded atlas.
let atlasIndex = [];
let dandisetAssets = {};        // dandiset_id -> [{path, asset_id, regions}]
let selectedDandiset = null;
let dandisetElectrodes = {};  // cache: dandiset_id -> {asset_id: [[x,y,z], ...]}
let electrodePoints = null;   // THREE.Points object
let sliderRegionOpacity = 1;          // mirrors the Regions slider value (range 0-1)
let sliderElectrodeOpacity = 1;       // mirrors the Electrodes slider value (range 0-1)

// Default Regions slider value when entering a view that displays electrodes.
// Auto-applied in showElectrodePointsForAssets so electrodes inside the active
// region aren't occluded by it. User can re-raise after; the auto-drop only
// fires when the slider was higher than this value.
const ELECTRODE_VIEW_DEFAULT_REGION_OPACITY = 0.5;
// Regions slider value from before the last auto-drop, or null when the
// slider was not auto-dropped. clearElectrodePoints puts it back, so leaving
// an electrode view (to the dandiset, or by browser Back) does not strand the
// regions at half opacity.
let regionOpacityBeforeElectrodeDrop = null;
let dandisetRegionFilter = null; // structure_id when filtering subjects by region within a dandiset
let dandisetSubjectCounts = null; // { directSubjects, totalSubjects } when a dandiset is selected
// "Region-of-interest" overlay: in a dandiset view, the user can tick the
// checkbox of a region NOT in the dandiset to display it alongside the
// dandiset's regions at reduced opacity. Cleared on any non-sub-dandiset view
// transition. dandisetExtraMeshIds is the derived set of mesh IDs (after
// nearest-ancestor fallback) — recomputed whenever the region set changes so
// decideDisplayMode can do an O(1) check.
let dandisetExtraRegionIds = new Set();
let dandisetExtraMeshIds = new Set();
// Regions the current dandiset view spotlights: the whole dandiset, the part
// of it under a region filter, or one subject's or one session's regions. The
// tree checkboxes mean "shown in 3D" while a dandiset is selected, and this is
// the set they are checked against, so a subject view's tree matches its
// scene. Only meaningful while selectedDandiset is set; each view that
// spotlights part of a dandiset assigns it.
let dandisetViewRegionIds = [];
let previousRegionIdsForDandiset = []; // ordered list of region IDs the user came from before entering the current dandiset; powers the "Back to all Dandisets" button
let hiddenRegionIds = new Set();  // regions toggled off by user in dandiset/subject view
let dandisetsWithElectrodes = new Set();  // dandiset IDs that have electrode coordinate data
const SESSION_ELECTRODE_COLORS = [
  'ff4466',
  '4dd6ff',
  'ffd166',
  '8aff80',
  'c084fc',
  'ff9f43',
  '00d1b2',
  'f78fb3',
];

// ── Atlas Loading ──────────────────────────────────────────────────────────

// fetch plus JSON decode with a failure that names the file. Without the
// status check a missing data file surfaced as a JSON parse error
// ("Unexpected token <" from the 404 page) with no hint which URL it was.
async function fetchJson(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText} fetching ${url}`);
  return resp.json();
}

async function loadAtlas(atlasKey, { initView = true } = {}) {
  const gen = ++atlasLoadGeneration;
  loadedAtlasKey = null;  // the old atlas's data and meshes are cleared below
  activeAtlasKey = atlasKey;
  activeAtlas = ATLAS_CONFIGS[atlasKey];

  // Re-tune the electrode picking tolerance for the new atlas's world scale
  // (µm vs mm). Without this the old threshold carries over and hovers pick
  // incorrectly on the new atlas.
  if (raycaster) raycaster.params.Points.threshold = activeAtlas.electrodePickThreshold;

  showLoading();
  updateLoadingText('Fetching data...');

  // Clear existing state
  clearElectrodePoints();
  selectedId = null;
  selectedRegionIds = [];
  hoveredId = null;
  selectedDandiset = null;
  clearDandisetExtras();
  dandisetElectrodes = {};
  dandisetRegionFilter = null;
  dandisetSubjectCounts = null;
  previousRegionIdsForDandiset = [];
  hiddenRegionIds = new Set();
  idToStructure = {};
  dandisetToStructures = {};

  // Reset the Regions slider to full so any auto-drop from the previous
  // atlas's electrode view doesn't bleed into the new atlas's init view.
  // Same reasoning as the reset in enterInitView; loadAtlas is the other
  // entry point that lands the user on a fresh "everything" state.
  const regionSlider = document.getElementById('region-opacity');
  if (regionSlider && parseFloat(regionSlider.value) !== 1) {
    regionSlider.value = 1;
    sliderRegionOpacity = 1;
  }

  // Remove existing meshes from worldRoot
  for (const [id, mesh] of Object.entries(meshObjects)) {
    worldRoot.remove(mesh);
    mesh.geometry.dispose();
    if (mesh.material.dispose) mesh.material.dispose();
  }
  meshObjects = {};
  failedMeshIds.clear();
  pendingMeshLoads.clear();
  // Structure IDs overlap between atlases, so the old view's list must not be
  // applied to the new atlas's meshes.
  sceneRegionIds = [];
  sceneRequest++;
  showMeshProgress(0, 0);

  const v = `?v=${await dataVersion()}`;
  if (atlasChangedSince(gen)) return;
  if (!dandisetTitlesPromise) {
    dandisetTitlesPromise = fetch(`data/dandiset_titles.json${v}`)
      .then(r => (r.ok ? r.json() : {}))
      .catch(() => ({}));
  }
  let graphResp, regionsResp, manifestResp, assetsResp, electrodeManifestResp, titlesResp, indexResp;
  try {
    [graphResp, regionsResp, manifestResp, assetsResp, electrodeManifestResp, titlesResp, indexResp] = await Promise.all([
      fetchJson(`${activeAtlas.dataPrefix}structure_graph.json${v}`),
      fetchJson(`${activeAtlas.dataPrefix}dandi_regions.json${v}`),
      fetchJson(`${activeAtlas.dataPrefix}mesh_manifest.json${v}`),
      fetchJson(`${activeAtlas.dataPrefix}dandiset_assets.json${v}`),
      // Optional: an atlas without electrode data has no manifest.
      fetchJson(`${activeAtlas.dataPrefix}dandisets_with_electrodes.json${v}`).catch(() => []),
      dandisetTitlesPromise,
      // Optional: without the index, search covers the loaded atlas only.
      fetchAtlasIndex().catch(() => []),
    ]);
  } catch (err) {
    // Leave the overlay up with the message so the failure is visible in the
    // page, not only in the console; the scene has already been cleared.
    if (atlasChangedSince(gen)) return;
    console.error(`Failed to load atlas ${atlasKey}:`, err);
    updateLoadingText(`Error: ${err.message}`);
    return;
  }
  if (atlasChangedSince(gen)) return;

  // Titles fetched at runtime (below) win over the file, so merge under them.
  dandisetTitles = { ...titlesResp, ...dandisetTitles };
  atlasIndex = indexResp;

  structureGraph = graphResp;
  dandiRegions = regionsResp;
  meshManifest = manifestResp;
  dandisetAssets = assetsResp;

  dandisetsWithElectrodes = new Set(electrodeManifestResp);
  noMeshIds = new Set(meshManifest.no_mesh || []);

  // Build flat lookup from the tree
  flattenTree(structureGraph);

  // The Allen CCF names its root structure "root", which reads as jargon in
  // the tree, the tooltip, and the right panel, where it heads the list of
  // every dandiset in the atlas. The other atlases name theirs after the atlas.
  const rootStructure = idToStructure[meshManifest.root_id];
  if (rootStructure?.name === 'root') {
    rootStructure.name = 'Whole brain';
    const rootRegion = dandiRegions[String(meshManifest.root_id)];
    if (rootRegion) rootRegion.name = 'Whole brain';
  }

  // Build reverse lookup: dandiset -> structure IDs (direct only)
  for (const [sid, region] of Object.entries(dandiRegions)) {
    for (const did of region.dandisets) {
      if (!dandisetToStructures[did]) dandisetToStructures[did] = [];
      dandisetToStructures[did].push(parseInt(sid));
    }
  }

  // Reconfigure camera for this atlas
  camera.near = activeAtlas.nearPlane;
  camera.far = activeAtlas.farPlane;
  camera.up.set(...activeAtlas.cameraUp);
  camera.updateProjectionMatrix();

  // Update attribution
  const attrEl = document.querySelector('.ccf-attribution');
  if (attrEl) {
    attrEl.textContent = activeAtlas.attribution;
    attrEl.href = activeAtlas.attributionUrl;
  }

  buildHierarchyTree();
  // The search box keeps its text across an atlas switch, so apply it to the
  // new tree.
  runSearch();

  updateLoadingText('Loading brain outline...');
  await loadRootMesh(gen);
  if (atlasChangedSince(gen)) return;

  const rootNode = structureGraph[0];
  if (rootNode && initView) {
    enterRegionView(rootNode.id, { expandTree: true, pushState: false });
  } else if (rootNode) {
    // The caller is about to open the view a link names, so the init view's
    // meshes are not worth fetching. Root still counts as selected, which is
    // what gives that view its "Back to all Dandisets" button.
    selectedId = rootNode.id;
    selectedRegionIds = [rootNode.id];
    expandToNode(rootNode.id);
  }

  loadedAtlasKey = atlasKey;
  hideLoading();

  // Fill in any titles the pipeline file lacks, in the background.
  fetchDandisetTitles(gen);
}

// ── Initialization ─────────────────────────────────────────────────────────
let sceneInitialized = false;

async function init() {
  const urlParams = new URLSearchParams(window.location.search);
  const atlasParam = urlParams.get('atlas');
  const hasHash = !!window.location.hash.slice(1);
  const directEntry = (atlasParam && ATLAS_CONFIGS[atlasParam]) || hasHash;

  if (directEntry) {
    // Uncover the loading overlay now: working out which atlas a link belongs
    // to can take a request of its own.
    document.body.classList.remove('landing-active');
    await applyURLState();
  } else {
    // Bare load: render the landing and defer scene/atlas setup until a card
    // is clicked. The loading overlay is for atlas mesh fetches, not for the
    // landing itself.
    hideLoading();
    setupLanding();
  }
}

function ensureSceneInitialized() {
  if (sceneInitialized) return;
  setupScene();
  setupSearch();
  animate();

  const selector = document.getElementById('atlas-selector');
  if (selector) {
    selector.addEventListener('change', (e) => {
      const newAtlas = e.target.value;
      if (newAtlas !== activeAtlasKey) {
        const url = new URL(window.location);
        url.searchParams.set('atlas', newAtlas);
        url.hash = '';
        window.history.replaceState({}, '', url);
        loadAtlas(newAtlas);
      }
    });
  }

  showLastUpdated('last-updated', 'Data updated');

  sceneInitialized = true;
}

// The update pipeline writes data/last_updated.json. Both the landing header
// and the viewer's control hint report it, and either may run first, so the
// fetch is shared rather than repeated per call site.
let lastUpdatedPromise = null;

function fetchLastUpdated() {
  if (!lastUpdatedPromise) {
    // Revalidated on every page load (the file is tiny) so the data key
    // derived from it is current; the files it keys can then sit in the
    // browser cache until the pipeline next runs.
    lastUpdatedPromise = fetch('data/last_updated.json', { cache: 'no-cache' })
      .then(r => (r.ok ? r.json() : null))
      .catch(() => null);
  }
  return lastUpdatedPromise;
}

// Query-string cache key for the JSON data files: the pipeline's completion
// timestamp reduced to its digits, so every file fetched in one page load
// is keyed to the same run and a new run invalidates them all together.
// Falls back to MESH_VERSION when the timestamp is unavailable, which only
// costs the cache busting, not the data.
async function dataVersion() {
  const resp = await fetchLastUpdated();
  // Digits down to the second (YYYYMMDDhhmmss); sub-second precision adds
  // nothing to a cache key.
  const stamp = resp?.timestamp ? String(resp.timestamp).replace(/\D/g, '').slice(0, 14) : '';
  return stamp || MESH_VERSION;
}

async function showLastUpdated(elementId, label) {
  const el = document.getElementById(elementId);
  if (!el) return;
  const resp = await fetchLastUpdated();
  if (!resp || !resp.timestamp) return;
  const date = new Date(resp.timestamp);
  if (Number.isNaN(date.getTime())) return;
  // The pipeline stamps UTC but this renders in the viewer's zone, so the zone
  // name is shown rather than leaving a bare clock time ambiguous.
  const formatted = date.toLocaleString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric',
    hour: 'numeric', minute: '2-digit', second: '2-digit',
    timeZoneName: 'short',
  });
  el.textContent = `${label} ${formatted}`;
  el.title = resp.timestamp;
}

// The landing cards, search, and links to a dandiset all read the index, so
// the request is shared. A failure is not kept, so the next caller retries.
let atlasIndexPromise = null;

function fetchAtlasIndex() {
  if (!atlasIndexPromise) {
    atlasIndexPromise = dataVersion()
      .then(v => fetchJson(`data/atlases_index.json?v=${v}`))
      .then(index => index.atlases)
      .catch(err => {
        atlasIndexPromise = null;
        throw err;
      });
  }
  return atlasIndexPromise;
}

// The atlas whose data and meshes are currently in the scene. Set when
// loadAtlas finishes; null until the first atlas has loaded. Lets a return
// to an atlas from the landing page skip the reload when nothing changed.
let loadedAtlasKey = null;

// initView: false skips drawing the init view after a load, for callers that
// open a more specific view straight away.
async function enterAtlas(atlasKey, { pushState = true, initView = true } = {}) {
  document.body.classList.remove('landing-active');
  ensureSceneInitialized();

  const selector = document.getElementById('atlas-selector');
  if (selector) selector.value = atlasKey;

  if (pushState) {
    const url = new URL(window.location);
    url.searchParams.set('atlas', atlasKey);
    url.hash = '';
    window.history.pushState({}, '', url);
  }

  if (loadedAtlasKey === atlasKey) {
    // Same atlas the scene already holds (back to the landing, then the
    // same card again): reset the view rather than refetch everything.
    activeAtlasKey = atlasKey;
    activeAtlas = ATLAS_CONFIGS[atlasKey];
    enterInitView();
    return;
  }
  await loadAtlas(atlasKey, { initView });
}

// Bring the landing page back over the viewer. The scene stays initialized
// underneath (the CSS hides it), so returning to the same atlas is instant.
// Renders the cards if this page never showed the landing, which happens
// when the first load was a direct ?atlas= link.
function showLanding() {
  const container = document.getElementById('atlas-landing-groups');
  if (container && container.children.length === 0) setupLanding();
  document.body.classList.add('landing-active');
}

async function setupLanding() {
  showLastUpdated('landing-last-updated', 'Data last updated');

  // A miss here means index.html and this file disagree about the container,
  // which in practice means a stale cached app.js. Silently returning renders
  // an empty landing with nothing in the console to explain it.
  const container = document.getElementById('atlas-landing-groups');
  if (!container) {
    console.error('Landing container #atlas-landing-groups not found; app.js may be a stale cached copy.');
    return;
  }
  let atlases;
  try {
    atlases = await fetchAtlasIndex();
  } catch (err) {
    console.error('Failed to load atlases_index.json', err);
    return;
  }

  const fmt = (n) => n.toLocaleString('en-US');
  const plural = (n, singular, pluralForm) => (n === 1 ? singular : pluralForm);

  // Species order follows first appearance in the index rather than an
  // alphabetical sort, so the index file stays in control of which species
  // leads the page.
  const bySpecies = new Map();
  for (const atlas of atlases) {
    const species = atlas.species || 'Other';
    if (!bySpecies.has(species)) bySpecies.set(species, []);
    bySpecies.get(species).push(atlas);
  }

  container.innerHTML = '';
  for (const [species, speciesAtlases] of bySpecies) {
    const group = document.createElement('section');
    group.className = 'atlas-species-group';
    const heading = document.createElement('h2');
    heading.className = 'atlas-species-heading';
    heading.textContent = species;
    heading.append(Object.assign(document.createElement('span'), {
      className: 'atlas-species-count',
      textContent: `${speciesAtlases.length} ${plural(speciesAtlases.length, 'atlas', 'atlases')}`,
    }));
    group.appendChild(heading);

    const grid = document.createElement('div');
    grid.className = 'atlas-landing-grid';
    group.appendChild(grid);
    container.appendChild(group);

    renderAtlasCards(grid, speciesAtlases, fmt, plural);
  }
}

function renderAtlasCards(grid, atlases, fmt, plural) {
  for (const atlas of atlases) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'atlas-card';
    card.dataset.atlasKey = atlas.key;
    card.innerHTML = `
      <img class="atlas-card-image" src="${escapeHtml(atlas.preview)}" alt="${escapeHtml(atlas.name)} brain preview" loading="lazy">
      <div class="atlas-card-body">
        <h3 class="atlas-card-title">${escapeHtml(atlas.name)}</h3>
        <div class="atlas-card-stats">
          <div class="atlas-card-stat">
            <span class="atlas-card-stat-value">${fmt(atlas.dandiset_count)}</span>
            <span class="atlas-card-stat-label">${plural(atlas.dandiset_count, 'dandiset', 'dandisets')}</span>
          </div>
          <div class="atlas-card-stat">
            <span class="atlas-card-stat-value">${fmt(atlas.file_count)}</span>
            <span class="atlas-card-stat-label">${plural(atlas.file_count, 'NWB file', 'NWB files')}</span>
          </div>
          <div class="atlas-card-stat">
            <span class="atlas-card-stat-value">${fmt(atlas.regions_with_data)}</span>
            <span class="atlas-card-stat-label">${plural(atlas.regions_with_data, 'region with data', 'regions with data')}</span>
          </div>
        </div>
      </div>`;
    card.addEventListener('click', () => {
      if (ATLAS_CONFIGS[atlas.key]) {
        activeAtlasKey = atlas.key;
        activeAtlas = ATLAS_CONFIGS[atlas.key];
        enterAtlas(atlas.key);
      }
    });
    grid.appendChild(card);
  }
}

function flattenTree(nodes) {
  for (const node of nodes) {
    idToStructure[node.id] = node;
    if (node.children) flattenTree(node.children);
  }
}

async function fetchDandisetTitles(gen) {
  // Only IDs with no title yet. Normally that is none, since the pipeline
  // writes titles for every dandiset it lists; this covers a title request
  // that failed on the pipeline side and a viewer running on stale data.
  const ids = Object.keys(dandisetToStructures).filter(did => !dandisetTitles[did]);
  const batchSize = 10;
  for (let i = 0; i < ids.length; i += batchSize) {
    if (atlasChangedSince(gen)) return;
    const batch = ids.slice(i, i + batchSize);
    await Promise.all(batch.map(async (did) => {
      try {
        const resp = await fetch(`https://api.dandiarchive.org/api/dandisets/${did}/`);
        if (!resp.ok) return;
        const data = await resp.json();
        const title = data.draft_version?.name || data.most_recent_published_version?.name;
        if (title) dandisetTitles[did] = title;
      } catch { /* skip failures silently */ }
    }));
    // After each batch, refresh any currently-displayed dandiset info
    refreshDandisetDisplays();
  }
}

function refreshDandisetDisplays() {
  // Update dandiset card titles in the right panel
  document.querySelectorAll('.dandiset-card-title').forEach(el => {
    const did = el.dataset.dandisetId;
    if (dandisetTitles[did]) el.textContent = dandisetTitles[did];
  });
  // Update dandiset detail panel title if viewing a dandiset
  const detailTitle = document.getElementById('dandiset-detail-title');
  if (detailTitle && selectedDandiset && dandisetTitles[selectedDandiset]) {
    detailTitle.textContent = dandisetTitles[selectedDandiset];
  }
  // Update filter bar label
  const filterLabel = document.getElementById('dandiset-filter-label');
  if (filterLabel && selectedDandiset && dandisetTitles[selectedDandiset]) {
    filterLabel.textContent = `${dandisetTitles[selectedDandiset]} (${selectedDandiset})`;
  }
}

// ── Three.js Scene Setup ───────────────────────────────────────────────────
function setupScene() {
  const canvas = document.getElementById('brain-canvas');
  const viewer = document.getElementById('viewer');

  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(viewer.clientWidth, viewer.clientHeight);
  renderer.setClearColor(0x1a1a2e, 1);

  scene = new THREE.Scene();
  worldRoot = new THREE.Group();
  worldRoot.name = 'worldRoot';
  scene.add(worldRoot);

  camera = new THREE.PerspectiveCamera(
    45,
    viewer.clientWidth / viewer.clientHeight,
    activeAtlas.nearPlane,
    activeAtlas.farPlane
  );
  camera.position.set(0, 0, activeAtlas.coordSystem === 'allen' ? 20000 : activeAtlas.camDist);
  camera.up.set(...activeAtlas.cameraUp);

  recreateOrbitControls();

  // Lighting
  const ambient = new THREE.AmbientLight(0xffffff, 0.6);
  scene.add(ambient);
  const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
  dirLight.position.set(10000, 10000, 10000);
  scene.add(dirLight);
  const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.3);
  dirLight2.position.set(-10000, -5000, -10000);
  scene.add(dirLight2);

  // Raycaster for picking. Points threshold is the world-space distance
  // tolerance for Three.js to register an electrode as "hit" by the ray,
  // so it must match the scale of the atlas (µm for Allen, mm for macaque).
  // The value is read from activeAtlas on each atlas switch in loadAtlas.
  raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = activeAtlas.electrodePickThreshold;
  mouse = new THREE.Vector2();

  // Events
  canvas.addEventListener('mousemove', onMouseMove);
  canvas.addEventListener('pointerdown', (e) => {
    pointerDownPos = { x: e.clientX, y: e.clientY };
    // A touch has no hover, so the tooltip and highlight left by the last tap
    // would otherwise sit over the brain for the whole of the next drag.
    if (e.pointerType === 'touch') clearHover();
  });
  canvas.addEventListener('click', onClick);
  // Observe the viewer itself, not the window: its size also changes when the
  // layout switches between the side-by-side and stacked arrangements, when a
  // phone rotates, and when the landing page hides or reveals it.
  new ResizeObserver(onResize).observe(viewer);
}

function onResize() {
  const viewer = document.getElementById('viewer');
  // Hidden under the landing page: nothing to size, and 0/0 would leave a NaN
  // aspect on the camera.
  if (!viewer.clientWidth || !viewer.clientHeight) return;
  camera.aspect = viewer.clientWidth / viewer.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(viewer.clientWidth, viewer.clientHeight);
}

// ── Mesh Loading ───────────────────────────────────────────────────────────
const gltfLoader = new GLTFLoader();
const failedMeshIds = new Set();

// In-flight GLB requests by structure ID. A second caller asking for a mesh
// that is already loading gets the same promise; two separate loads would
// both add a mesh to worldRoot and only the later one would be tracked in
// meshObjects, leaving an orphan in the scene.
const pendingMeshLoads = new Map();

function loadMesh(structureId) {
  if (meshObjects[structureId]) return Promise.resolve(meshObjects[structureId]);
  if (pendingMeshLoads.has(structureId)) return pendingMeshLoads.get(structureId);

  const promise = new Promise((resolve) => {
    const gen = atlasLoadGeneration;
    const path = `${activeAtlas.dataPrefix}meshes/${structureId}.glb?v=${MESH_VERSION}`;
    gltfLoader.load(
      path,
      (gltf) => {
        // Requested under an atlas that has since been replaced: drop it
        // rather than add it to the new atlas's scene.
        if (atlasChangedSince(gen)) { resolve(null); return; }
        let mesh = null;
        gltf.scene.traverse((child) => {
          if (!mesh && child.isMesh) mesh = child;
        });
        if (!mesh) { resolve(null); return; }

        // Get color and style based on whether this structure has data
        const isRoot = structureId === meshManifest.root_id;
        const region = dandiRegions[String(structureId)];
        // Root is never treated as a data region even if a stale
        // dandi_regions.json carries a zero-count entry for it — that was
        // visible in NMT as a "0 dandisets" tooltip on hover of the outline.
        const hasData = !isRoot && !!region;
        const s = idToStructure[structureId];

        let color = 0xaaaaaa;
        if (region && region.color_hex_triplet) {
          color = parseInt(region.color_hex_triplet, 16);
        } else if (s && s.color_hex_triplet) {
          color = parseInt(s.color_hex_triplet, 16);
        }

        let material;
        if (isRoot) {
          material = new THREE.MeshPhongMaterial({
            color: 0xcccccc,
            transparent: true,
            opacity: activeAtlas.rootOpacity,
            side: THREE.FrontSide,
            depthWrite: false,
          });
        } else if (hasData) {
          material = new THREE.MeshPhongMaterial({ color, side: THREE.DoubleSide });
        } else if (activeAtlas.coordSystem === 'allen') {
          // CCF: wireframe context (original behavior)
          material = new THREE.MeshPhongMaterial({
            color,
            transparent: true,
            opacity: 0.05,
            wireframe: true,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
        } else {
          // Macaque: low-opacity solid for anatomical context
          material = new THREE.MeshPhongMaterial({
            color,
            transparent: true,
            opacity: 0.15,
            side: THREE.DoubleSide,
            depthWrite: false,
          });
        }

        mesh.material = material;
        mesh.userData.structureId = structureId;
        mesh.userData.isData = hasData;
        mesh.userData.isRoot = isRoot;
        mesh.userData.originalMaterial = material.clone();

        worldRoot.add(mesh);
        meshObjects[structureId] = mesh;

        // Give the mesh the role the current view has for it, which may not be
        // the view that asked for it.
        applyDisplayMode(mesh, sceneModeFor(structureId));

        resolve(mesh);
      },
      undefined,
      () => {
        // A superseded load's misses must not be recorded against the new
        // atlas; structure IDs overlap between atlases (9999 is root on
        // every non-Allen atlas), so they would block on-demand loads later.
        if (!atlasChangedSince(gen)) failedMeshIds.add(structureId);
        resolve(null);
      }
    );
  }).finally(() => pendingMeshLoads.delete(structureId));
  pendingMeshLoads.set(structureId, promise);
  return promise;
}

async function ensureMeshLoaded(structureId) {
  if (meshObjects[structureId]) return meshObjects[structureId];
  if (failedMeshIds.has(structureId) || noMeshIds.has(structureId)) return null;
  return loadMesh(structureId);
}

// Load a region's own mesh or, when it has none, the nearest ancestor's.
async function loadRegionMesh(structureId) {
  const gen = atlasLoadGeneration;
  let current = structureId;
  while (current != null) {
    const mesh = await ensureMeshLoaded(current);
    if (mesh || atlasChangedSince(gen)) return mesh;
    current = idToStructure[current]?.parent_structure_id;
  }
  return null;
}

// Load the brain outline and frame the camera on it. Every other mesh is
// loaded by the view that shows it (see spotlightRegions).
async function loadRootMesh(gen) {
  await loadMesh(meshManifest.root_id);
  if (atlasChangedSince(gen)) return;

  // Center camera on the brain
  if (meshObjects[meshManifest.root_id]) {
    const box = new THREE.Box3().setFromObject(meshObjects[meshManifest.root_id]);
    brainCenter = box.getCenter(new THREE.Vector3());

    // Position camera along the atlas's offset axis
    const off = activeAtlas.camOffset;
    camera.position.set(
      brainCenter.x + off[0] * activeAtlas.camDist,
      brainCenter.y + off[1] * activeAtlas.camDist,
      brainCenter.z + off[2] * activeAtlas.camDist
    );
    camera.up.set(...activeAtlas.cameraUp);

    // Always recreate OrbitControls so it caches a fresh quaternion
    // from the current up vector. Without this, switching atlases
    // leaves the old atlas's quaternion baked into the controls.
    recreateOrbitControls(brainCenter);
  }
}


// ── Raycasting & Interaction ───────────────────────────────────────────────
function onMouseMove(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);
  const tooltip = document.getElementById('tooltip');

  if (electrodePoints?.parent) {
    const electrodeHits = raycaster.intersectObject(electrodePoints, false);
    if (electrodeHits.length > 0) {
      if (hoveredId !== null) {
        unhighlightMesh(hoveredId);
        hoveredId = null;
      }

      const hit = electrodeHits[0];
      const point = electrodePoints.userData.pointInfo?.[hit.index];
      if (point) {
        tooltip.classList.remove('hidden');
        tooltip.innerHTML = `
          <div class="tooltip-name">Electrode ${point.index + 1}</div>
          <div class="tooltip-acronym">${escapeHtml(point.sessionLabel)}</div>
          <div class="tooltip-info">${escapeHtml(point.subjectLabel)} &middot; ${escapeHtml(point.assetLabel)}</div>
          <div class="tooltip-info">${ATLAS_COORD_LABELS[activeAtlasKey] || activeAtlasKey}: ${formatCoord(point.coord[0])}, ${formatCoord(point.coord[1])}, ${formatCoord(point.coord[2])}</div>
        `;
        placeTooltip(tooltip, event.clientX - rect.left, event.clientY - rect.top);
        renderer.domElement.style.cursor = 'crosshair';
        return;
      }
    }
  }

  const intersects = raycaster.intersectObjects(getHoverPickables(), false);
  const brainHit = pickBrainRegionHit(intersects);

  if (brainHit) {
    const hit = brainHit.object;
    const sid = hit.userData.structureId;

    if (hoveredId !== sid) {
      // Un-highlight previous
      unhighlightMesh(hoveredId);
      hoveredId = sid;
      highlightMesh(sid);
    }

    // Update tooltip. Use the aggregate (total across descendants) counts —
    // intermediate nodes like "Motor cortex" have 0 direct annotations but
    // non-zero descendant counts, and showing "0 dandisets" there would be
    // misleading. Leaf regions have total == direct so the value is the same.
    // Matches how the tree badge renders totals via renderBadge. Regions
    // without a dandiRegions entry fall back to the structure record so they
    // still get a name/acronym tooltip (with a "no dandisets" footer).
    const region = dandiRegions[String(sid)];
    const structure = idToStructure[sid];
    const name = region ? region.name : (structure ? structure.name : null);
    const acronym = region ? region.acronym : (structure ? structure.acronym : '');
    if (name) {
      const infoLine = region
        ? `${region.total_dandiset_count ?? region.dandiset_count ?? 0} dandiset${(region.total_dandiset_count ?? region.dandiset_count ?? 0) !== 1 ? 's' : ''} &middot; ${region.total_file_count ?? region.file_count ?? 0} files`
        : 'No DANDI datasets reference this region';
      tooltip.classList.remove('hidden');
      tooltip.innerHTML = `
        <div class="tooltip-name">${escapeHtml(name)}</div>
        <div class="tooltip-acronym">${escapeHtml(acronym)}</div>
        <div class="tooltip-info">${infoLine}</div>
      `;
      placeTooltip(tooltip, event.clientX - rect.left, event.clientY - rect.top);
    }
    renderer.domElement.style.cursor = 'pointer';
  } else {
    clearHover();
    renderer.domElement.style.cursor = 'default';
  }
}

function clearHover() {
  if (hoveredId !== null) {
    unhighlightMesh(hoveredId);
    hoveredId = null;
  }
  document.getElementById('tooltip').classList.add('hidden');
}

// Put the tooltip just below and right of the pointer, pulled back inside the
// viewer when it would cross the right or bottom edge. On a phone the viewer
// is narrow enough that most of the brain is within a tooltip's width of the
// edge. x and y are relative to the canvas.
function placeTooltip(tooltip, x, y) {
  const viewer = document.getElementById('viewer');
  const margin = 8;
  const left = Math.min(x + 15, viewer.clientWidth - tooltip.offsetWidth - margin);
  let top = y + 15;
  if (top + tooltip.offsetHeight + margin > viewer.clientHeight) {
    top = y - tooltip.offsetHeight - 15;
  }
  tooltip.style.left = Math.max(margin, left) + 'px';
  tooltip.style.top = Math.max(margin, top) + 'px';
}

function highlightMesh(structureId) {
  const mesh = meshObjects[structureId];
  if (!mesh || !mesh.visible) return;
  mesh.material.emissive = new THREE.Color(0x335577);
  mesh.material.emissiveIntensity = 0.5;
}

function unhighlightMesh(structureId) {
  if (structureId === null) return;
  const mesh = meshObjects[structureId];
  if (!mesh || !mesh.visible) return;
  if (selectedRegionIds.includes(structureId)) return;
  mesh.material.emissive = new THREE.Color(0x000000);
  mesh.material.emissiveIntensity = 0;
}

let pointerDownPos = null;

function onClick(event) {
  if (pointerDownPos) {
    const dx = event.clientX - pointerDownPos.x;
    const dy = event.clientY - pointerDownPos.y;
    if (dx * dx + dy * dy > 9) return; // ignore drags (>3px)
  }
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(mouse, camera);

  const intersects = raycaster.intersectObjects(getClickPickables(), false);
  const brainHit = pickBrainRegionHit(intersects);

  if (brainHit) {
    const sid = brainHit.object.userData.structureId;
    if (selectedDandiset) {
      filterDandisetPanelByRegion(sid);
    } else {
      enterRegionView(sid);
    }
    showPanel('details');
  }
}

// Hover includes root when it's the solid init-view mesh, so hovering the
// whole brain at the atlas view surfaces the aggregate tooltip. Root is
// excluded while dimmed (fresnel silhouette during selection) — the rim is
// pure context, not a UI target. Non-data regions are pickable when visible
// (e.g. brought in via multi-select) so the user gets a consistent tooltip.
function getHoverPickables() {
  return Object.values(meshObjects).filter(
    m => m.visible && (!m.userData.isRoot || !m.userData.isDimmed)
  );
}

// Click never targets root. Navigation back to the init view goes through
// the hierarchy tree's root node, not the 3D mesh — giving root a click
// action would create a large accidental-click surface during camera drags.
function getClickPickables() {
  return Object.values(meshObjects).filter(m => m.visible && !m.userData.isRoot);
}

function pickBrainRegionHit(intersects) {
  if (intersects.length === 0) return null;
  return intersects.find(hit => hit.object.userData.structureId !== meshManifest.root_id) || intersects[0];
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatCoord(value) {
  return Number.isInteger(value) ? value.toString() : Number(value).toFixed(1);
}

function getDescendantIds(structureId) {
  const ids = new Set();
  function walk(node) {
    ids.add(node.id);
    if (node.children) node.children.forEach(walk);
  }
  const s = idToStructure[structureId];
  if (s) walk(s);
  return ids;
}

// ── Mesh display mode: policy + mechanism ───────────────────────────────────
//
// The "display mode" of a mesh is its visual role in the current scene state.
// Four possible values:
//   'active'     — spotlight; the focused content of the current view.
//   'glass'      — translucent original material; Allen root only, always.
//   'silhouette' — fresnel-rim outline; macaque root when not active.
//   'hidden'     — visible=false; anything else not in the active set.
//
// Each mesh stores its current display mode in mesh.userData.displayMode.
//
// Two functions cleanly split the concerns:
//
// - decideDisplayMode(meshId, activeIds): pure policy. Given the current
//   selection's active set, returns the display mode for a mesh ID.
//
// - applyDisplayMode(mesh, mode): the single mutator. Given a display mode,
//   sets all relevant material/visibility/depth properties, derived from the
//   current sliderRegionOpacity and atlas. Every code path that mutates a mesh's
//   visual state goes through this function — there is no other place that
//   knows about depthWrite, transparent, etc. This prevents the class of bug
//   where one call site (e.g. the slider handler) updates opacity but forgets
//   depthWrite, leaving the mesh in an inconsistent state.

// Build the fresnel-rim ShaderMaterial used for the macaque root in dimmed
// state. Cached on mesh.userData.outlineMaterial so the shader is compiled
// once per mesh, not per dim cycle.
function buildFresnelMaterial(origMaterial) {
  const color = origMaterial.color ? origMaterial.color.clone() : new THREE.Color(0xcccccc);
  return new THREE.ShaderMaterial({
    uniforms: {
      uColor: { value: color },
      uRimPower: { value: 2.5 },
      uRimStrength: { value: 0.9 },
    },
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        vNormal = normalize(normalMatrix * normal);
        vViewDir = normalize(-mvPosition.xyz);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uRimPower;
      uniform float uRimStrength;
      varying vec3 vNormal;
      varying vec3 vViewDir;
      void main() {
        float facing = abs(dot(normalize(vNormal), vViewDir));
        float rim = pow(1.0 - facing, uRimPower);
        gl_FragColor = vec4(uColor, rim * uRimStrength);
      }
    `,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });
}

// Pure policy: which display mode should this mesh have given the active set?
// Returns one of:
//   'active'     — spotlight (visible, opacity from slider, depthWrite if opaque).
//   'glass'      — translucent original material; currently only Allen root.
//   'silhouette' — fresnel-rim outline; currently only non-active macaque root.
//   'hidden'     — mesh.visible = false; everything else not in the active set.
function decideDisplayMode(meshId, activeIds) {
  const isAllen = activeAtlas.coordSystem === 'allen';
  const isRoot = meshId === meshManifest.root_id;
  // Allen root is always glass, regardless of selection state.
  if (isRoot && isAllen) return 'glass';
  // In the active set → spotlight.
  if (activeIds.has(meshId)) return 'active';
  // Region-of-interest overlay (dandiset view + user-added extras).
  if (dandisetExtraMeshIds.has(meshId)) return 'roi';
  // Macaque root, not in active set → fresnel-rim silhouette for context.
  if (isRoot) return 'silhouette';
  // Anything else not active → completely hidden.
  return 'hidden';
}

// Single mutator. Apply a display mode to a mesh, deriving all properties from
// current sliderRegionOpacity and atlas. Sets mesh.userData.displayMode so callers
// that re-apply (slider handler) can read back the current mode.
function applyDisplayMode(mesh, mode) {
  const orig = mesh.userData.originalMaterial;
  if (!orig) return;
  const isAllen = activeAtlas.coordSystem === 'allen';
  const isRoot = mesh.userData.isRoot;

  if (mode === 'active') {
    if (sliderRegionOpacity === 0) {
      mesh.visible = false;
    } else {
      const mat = orig.clone();
      mat.opacity = sliderRegionOpacity;
      mat.transparent = sliderRegionOpacity < 1;
      mat.depthWrite = sliderRegionOpacity >= 1;
      if (isRoot && !isAllen) {
        // Macaque root coming out of fresnel mode: reset state the
        // outline material left on the mesh so root renders as a solid brain.
        mat.depthTest = true;
        mesh.renderOrder = 0;
      }
      mat.needsUpdate = true;
      mesh.material = mat;
      mesh.visible = true;
    }
  } else if (mode === 'glass') {
    // Allen root only: original (translucent) material at slider-modulated alpha.
    if (sliderRegionOpacity === 0) {
      mesh.visible = false;
    } else {
      const mat = orig.clone();
      mat.opacity = orig.opacity * sliderRegionOpacity;
      mat.transparent = mat.opacity < 1;
      mat.needsUpdate = true;
      mesh.material = mat;
      mesh.visible = true;
    }
  } else if (mode === 'roi') {
    // Soft region-of-interest overlay: like 'active' but at ~35% opacity so
    // the user can visually distinguish it from the dandiset's own regions.
    if (sliderRegionOpacity === 0) {
      mesh.visible = false;
    } else {
      const mat = orig.clone();
      mat.opacity = sliderRegionOpacity * 0.35;
      mat.transparent = true;
      mat.depthWrite = false;
      if (isRoot && !isAllen) {
        mat.depthTest = true;
        mesh.renderOrder = 0;
      }
      mat.needsUpdate = true;
      mesh.material = mat;
      mesh.visible = true;
    }
  } else if (mode === 'silhouette') {
    // Fresnel-rim outline. Currently only used for non-active macaque root,
    // to provide spatial context without the "fog" that a flat-alpha outline
    // produced.
    if (!mesh.userData.outlineMaterial) {
      mesh.userData.outlineMaterial = buildFresnelMaterial(orig);
    }
    mesh.material = mesh.userData.outlineMaterial;
    mesh.renderOrder = -1;
    mesh.visible = true;
  } else if (mode === 'hidden') {
    // Not drawn. Used for everything not in the active set on Allen, and for
    // macaque non-root meshes not in the active set.
    mesh.visible = false;
  }

  mesh.userData.displayMode = mode;
  // Back-compat: existing readers of `isDimmed` (hover-pickable filter at
  // ~line 734, region-visibility overlay handler) check this flag. Maintained
  // as a derived value from `displayMode` — true when the mesh is in any
  // non-focal state (silhouette or hidden) — so we don't have to update
  // every reader at once. New code should read `displayMode` directly.
  mesh.userData.isDimmed = (mode === 'silhouette' || mode === 'hidden');
}

// Thin wrappers for existing call sites (e.g. updateDandisetPanel's checkbox
// handlers). New code should prefer applyDisplayMode(mesh, mode) directly. The
// applyDimmed wrapper dispatches to 'hidden' because its callers (right-panel
// region toggles) only ever target data meshes, never the macaque root.
function applyActive(mesh)     { applyDisplayMode(mesh, 'active'); }
function applyDimmed(mesh)     { applyDisplayMode(mesh, 'hidden'); }

// The mesh that stands for a region: its own or, when it has none, the nearest
// ancestor's. Null while that is not known yet because a mesh on the way up
// has not loaded; loadRegionMesh settles it.
function meshIdForRegion(structureId) {
  let current = structureId;
  while (current != null) {
    if (meshObjects[current]) return current;
    if (!failedMeshIds.has(current) && !noMeshIds.has(current)) return null;
    current = idToStructure[current]?.parent_structure_id;
  }
  return null;
}

// ── Scene state ─────────────────────────────────────────────────────────────
//
// sceneRegionIds is the set of regions the current view spotlights: one for a
// region view, a dandiset's (or subject's, or session's) regions, the major
// divisions for the Allen init view, the root for the other atlases' init
// view. Meshes arrive at any time, so visibility is always derived from this
// list: syncScene applies it to every loaded mesh, and loadMesh applies it to
// each mesh as it arrives. Both go through sceneModeFor.
let sceneRegionIds = [];
// Bumped by every spotlightRegions call, so one that waited for meshes can
// tell that the user has moved on to another view.
let sceneRequest = 0;

// Display mode of one loaded mesh in the current view. regionIds are the
// spotlighted regions the mesh stands for. A mesh whose regions the user has
// all unticked in the visibility list is hidden.
function sceneModeFor(meshId, regionIds = sceneRegionIds.filter(rid => meshIdForRegion(rid) === meshId)) {
  const mode = decideDisplayMode(meshId, new Set(regionIds.length > 0 ? [meshId] : []));
  if (mode === 'active' && regionIds.every(rid => hiddenRegionIds.has(rid))) return 'hidden';
  return mode;
}

function syncScene() {
  const meshToRegions = new Map();
  for (const rid of sceneRegionIds) {
    const meshId = meshIdForRegion(rid);
    if (meshId === null) continue;
    if (!meshToRegions.has(meshId)) meshToRegions.set(meshId, []);
    meshToRegions.get(meshId).push(rid);
  }
  for (const [idStr, mesh] of Object.entries(meshObjects)) {
    const id = parseInt(idStr);
    applyDisplayMode(mesh, sceneModeFor(id, meshToRegions.get(id) || []));
  }
}

// Show only the given regions, loading the meshes that are missing. What is
// already loaded shows at once and the rest appears as it arrives. Resolves to
// false if another view or atlas took over the scene in the meantime.
async function spotlightRegions(structureIds) {
  const gen = atlasLoadGeneration;
  const request = ++sceneRequest;
  const isCurrent = () => request === sceneRequest && !atlasChangedSince(gen);

  sceneRegionIds = structureIds.slice();
  syncScene();

  const pending = structureIds.filter(rid => meshIdForRegion(rid) === null);
  let done = 0;
  showMeshProgress(done, pending.length);
  await Promise.all(pending.map(async (rid) => {
    await loadRegionMesh(rid);
    if (isCurrent()) showMeshProgress(++done, pending.length);
  }));
  if (!isCurrent()) return false;

  // A region that turned out to have no mesh of its own falls back to an
  // ancestor that may have been loaded, and hidden, all along.
  if (pending.length > 0) syncScene();
  return true;
}

function showMeshProgress(done, total) {
  const el = document.getElementById('mesh-progress');
  el.classList.toggle('hidden', done >= total);
  el.textContent = `Loading regions: ${done} of ${total}`;
}

function computeDandisetSubjectCounts(dandisetId) {
  const assets = dandisetAssets[dandisetId] || [];

  // Build regionId -> Set<subjectDir> for direct counts
  const directSubjects = {};
  for (const asset of assets) {
    const parts = asset.path.split('/');
    const subjectDir = parts.length > 1 ? parts[0] : asset.path.split('_')[0];
    for (const r of asset.regions) {
      if (!directSubjects[r.id]) directSubjects[r.id] = new Set();
      directSubjects[r.id].add(subjectDir);
    }
  }

  // Build total counts by walking up ancestry
  const totalSubjects = {};
  for (const [ridStr, subjects] of Object.entries(directSubjects)) {
    const rid = parseInt(ridStr);
    if (!totalSubjects[rid]) totalSubjects[rid] = new Set();
    for (const s of subjects) totalSubjects[rid].add(s);
    let current = idToStructure[rid]?.parent_structure_id;
    while (current != null) {
      if (!totalSubjects[current]) totalSubjects[current] = new Set();
      for (const s of subjects) totalSubjects[current].add(s);
      current = idToStructure[current]?.parent_structure_id;
    }
  }

  return { directSubjects, totalSubjects };
}

function renderBadge(badge, nodeId) {
  const region = dandiRegions[String(nodeId)];
  if (!region) { badge.innerHTML = ''; badge.title = ''; return; }

  let direct, total, unit;
  if (dandisetSubjectCounts) {
    direct = dandisetSubjectCounts.directSubjects[nodeId]?.size || 0;
    total = dandisetSubjectCounts.totalSubjects[nodeId]?.size || 0;
    unit = 'subjects';
  } else {
    direct = region.dandiset_count;
    total = region.total_dandiset_count || direct;
    unit = 'dandisets';
  }

  if (total === 0) {
    badge.innerHTML = '';
    badge.title = '';
  } else if (direct > 0 && direct !== total) {
    badge.innerHTML = `<span class="badge-direct">${direct}</span><span class="badge-sep">/</span><span class="badge-total">${total}</span>`;
    badge.title = `${direct} direct, ${total} incl. sub-regions ${unit}`;
  } else if (direct > 0) {
    badge.innerHTML = `<span class="badge-direct">${direct}</span>`;
    badge.title = `${direct} ${unit}`;
  } else {
    badge.innerHTML = `<span class="badge-total">${total}</span>`;
    badge.title = `${total} ${unit} in sub-regions`;
  }
}

function updateTreeBadges() {
  document.getElementById('hierarchy-tree').querySelectorAll('.tree-badge').forEach(badge => {
    const content = badge.closest('.tree-node-content');
    if (content) renderBadge(badge, parseInt(content.dataset.id));
  });
}

// initialSubjectDir: when a deep link names a subject, the panel renders the
// page that contains that subject so enterSubjectViewFromURL can find its
// card. Otherwise the panel starts on page zero.
async function enterDandisetView(dandisetId, { pushState = true, initialSubjectDir = null } = {}) {
  return transitionView('dandiset', async () => {
    // Capture prior region(s) so the dandiset panel can offer a back button.
    // Root is kept: enterRegionView(rootId) is what renders the "all
    // dandisets" home view, so going back there is the right behavior.
    // Returning to the same dandiset from one of its subject or session views
    // (browser Back) keeps the regions captured on the way in; the sub-views
    // leave selectedRegionIds empty, so recapturing would drop the button.
    // Going straight to another dandiset, as search does, keeps them too.
    if (selectedDandiset !== dandisetId && selectedRegionIds.length > 0) {
      previousRegionIdsForDandiset = selectedRegionIds.slice();
    }

    selectedDandiset = dandisetId;
    selectedId = null;
    selectedRegionIds = [];
    dandisetSubjectCounts = computeDandisetSubjectCounts(dandisetId);
    hiddenRegionIds = new Set();
    clearDandisetExtras();
    clearElectrodePoints();
    hideSubjectFilter();

    if (pushState) setHash(`dandiset=${dandisetId}`);

    const structureIds = dandisetToStructures[dandisetId] || [];
    dandisetViewRegionIds = structureIds.slice();

    // Not awaited: the panel is useful before the last mesh has arrived.
    spotlightRegions(structureIds);

    // Awaited so that callers (applyURLState in particular) can rely on the
    // panel's cards being in the DOM when this resolves. The render waits on
    // the electrode fetch, so without the await a subject deep link would
    // look for its card before the card exists.
    const gen = atlasLoadGeneration;
    await updateDandisetPanel(dandisetId, structureIds, { initialSubjectDir });
    if (atlasChangedSince(gen) || selectedDandiset !== dandisetId) return;
    filterTreeByDandiset(dandisetId);
    updateTreeBadges();
    syncTreeCheckboxes();
  });
}

function filterTreeByDandiset(dandisetId) {
  const structureIds = dandisetToStructures[dandisetId] || [];
  const activeIds = new Set(structureIds);

  // Add all ancestors so tree paths remain visible
  for (const sid of structureIds) {
    let current = idToStructure[sid]?.parent_structure_id;
    while (current != null) {
      activeIds.add(current);
      current = idToStructure[current]?.parent_structure_id;
    }
  }

  // Show the filter bar
  const filterBar = document.getElementById('dandiset-filter-bar');
  const filterLabel = document.getElementById('dandiset-filter-label');
  filterBar.classList.remove('hidden');
  filterLabel.textContent = dandisetTitles[dandisetId]
    ? `${dandisetTitles[dandisetId]} (${dandisetId})`
    : `Dandiset ${dandisetId}`;

  // Expand tree paths to matching nodes so they're visible
  for (const sid of structureIds) {
    expandToNode(sid);
  }

  // Apply dandiset-inactive class to tree nodes NOT in the active set
  const container = document.getElementById('hierarchy-tree');
  container.querySelectorAll('.tree-node').forEach(node => {
    const id = parseInt(node.dataset.id);
    const label = node.querySelector(':scope > .tree-node-content .tree-label');
    const dot = node.querySelector(':scope > .tree-node-content .tree-color-dot');
    if (!activeIds.has(id)) {
      if (label) { label.classList.add('dandiset-inactive'); label.classList.remove('dandiset-active'); }
      if (dot) { dot.classList.add('dandiset-inactive'); dot.classList.remove('dandiset-active'); }
    } else {
      if (label) { label.classList.remove('dandiset-inactive'); label.classList.add('dandiset-active'); }
      if (dot) { dot.classList.remove('dandiset-inactive'); dot.classList.add('dandiset-active'); }
    }
  });
}

// Cross-cutting boundary discipline that runs on every view transition.
// Per-view enter*View functions wrap their body in transitionView(newView,
// () => { ... }) so the shared cleanup happens in exactly one place and
// currentView gets updated by exactly one writer.
//
// What runs BEFORE per-view work:
// - currentView = newView. Single writer guarantees this categorical state
//   is always consistent with what just happened.
// - dandisetRegionFilter = null. Only the dandiset view ever uses this field
//   to mean anything, and entering any view starts that filter fresh.
// - Deselect any tree node carrying .selected. Per-view work re-adds it if
//   the new view wants a node selected (e.g. enterRegionView selects the
//   target region's node).
//
// What stays in per-view work:
// - selectedId / selectedDandiset writes (each view owns its primary identifier).
// - hiddenRegionIds reset (different rule per view: reset on init/region/dandiset,
//   inherit on subject/session).
// - clearElectrodePoints (region/dandiset/init clear; subject/session re-render
//   via showElectrodePoints*).
// - region-visibility-overlay show/hide (dandiset re-shows via panel render;
//   region/init hide).
// - Filter bar visibility.
// - Mesh display modes, panel render, hash push.
function transitionView(newView, work) {
  currentView = newView;
  dandisetRegionFilter = null;
  hideLinkNotice();
  // Clear every selected tree row (multi-select can mark more than one). Each
  // per-view function re-adds .selected on the rows it owns.
  document.querySelectorAll('.tree-node-content.selected').forEach(el => el.classList.remove('selected'));
  return work();
}

// Reset selection state, DOM overlays, and the 3D scene back to the atlas-init
// look. Shared by every code path that returns the user to the "no selection"
// state: the root row in the tree, the dandiset-filter clear button, removing
// the last region from a multi-region selection, and the no-hash branch of
// applyURLState (popstate / external hash clear).
//
// pushState drops the hash with a new history entry, keeping ?atlas=. The
// user-driven callers pass it; applyURLState does not, since it is reacting to
// a hash that is already empty. Without it the previous view's hash stayed in
// the address bar, so a reload or a copied link reopened that view.
//
// The scene and the right panel go through enterRegionView(root), the same
// path loadAtlas takes, so the init view looks the same however it was
// reached: Allen shows its major divisions, the other atlases show only the
// root, and the panel lists every dandiset in the atlas.
function enterInitView({ pushState = false } = {}) {
  transitionView('init', () => {
    selectedDandiset = null;
    dandisetSubjectCounts = null;

    // Restore the Regions slider to full. Any prior auto-drop from an
    // electrode view should not bleed into the "everything" view — root
    // mesh becomes 'active' here and would otherwise inherit the dropped
    // value as its applied opacity.
    const regionSlider = document.getElementById('region-opacity');
    if (regionSlider && parseFloat(regionSlider.value) !== 1) {
      regionSlider.value = 1;
      regionSlider.dispatchEvent(new Event('input', { bubbles: true }));
    }

    if (meshManifest && meshManifest.root_id != null) {
      enterRegionView(meshManifest.root_id, { pushState: false, expandTree: false });
    }

    updateTreeBadges();
  });
  if (pushState && window.location.hash) {
    history.pushState(null, '', window.location.pathname + window.location.search);
  }
}

function clearDandisetFilter() {
  enterInitView({ pushState: true });
}

// Narrow the current dandiset view to one region. This is a dandiset
// sub-state, so it routes through transitionView('dandiset') like the other
// returns to the dandiset view, so currentView reads 'dandiset' however it
// was reached.
function filterDandisetPanelByRegion(structureId, { pushState = true } = {}) {
  if (!selectedDandiset) return;

  transitionView('dandiset', () => {
    // Set after transitionView, which resets the filter on every transition.
    dandisetRegionFilter = structureId;

    // Update URL hash to include region
    if (pushState) {
      setHash(`dandiset=${selectedDandiset}&region=${structureId}`);
    }

    // Re-render the panel with the region filter active
    const structureIds = dandisetToStructures[selectedDandiset] || [];
    updateDandisetPanel(selectedDandiset, structureIds);

    // Show region filter indicator
    const s = idToStructure[structureId];
    const regionName = s ? (s.name || s.acronym) : `Region ${structureId}`;
    showSubjectFilter(`Region: ${regionName}`);

    // Clear electrodes (no specific subject selected)
    clearElectrodePoints();

    // Update 3D view: isolate to matching structures within this dandiset
    const descendantIds = getDescendantIds(structureId);
    const matchingStructures = structureIds.filter(id => descendantIds.has(id));
    if (matchingStructures.length > 0) {
      spotlightDandisetRegions(matchingStructures);
    } else {
      spotlightDandisetRegions([structureId]);
    }

    // Highlight region in tree. transitionView already cleared .selected.
    const el = document.querySelector(`.tree-node-content[data-id="${structureId}"]`);
    if (el) el.classList.add('selected');
  });
}

function showSubjectFilter(filterText) {
  const bar = document.getElementById('subject-filter-bar');
  const label = document.getElementById('subject-filter-label');
  bar.classList.remove('hidden');
  label.textContent = filterText;
}

function hideSubjectFilter() {
  document.getElementById('subject-filter-bar').classList.add('hidden');
}

async function updateDandisetPanel(dandisetId, structureIds, { initialSubjectDir = null } = {}) {
  const panel = document.getElementById('region-panel');
  const assets = dandisetAssets[dandisetId] || [];

  // Pre-fetch electrode data for this dandiset (lazy, cached)
  const gen = atlasLoadGeneration;
  await fetchElectrodes(dandisetId);
  if (atlasChangedSince(gen) || selectedDandiset !== dandisetId) return;

  const title = dandisetTitles[dandisetId] || '';

  // Group assets by subject, merging regions across sessions
  const subjectMap = new Map();
  for (const asset of assets) {
    const parts = asset.path.split('/');
    const subjectDir = parts.length > 1 ? parts[0] : asset.path.split('_')[0];
    const subjectId = subjectDir.replace(/^sub-/, '');

    if (!subjectMap.has(subjectId)) {
      subjectMap.set(subjectId, { regions: new Map(), assets: [], subjectDir });
    }
    const entry = subjectMap.get(subjectId);
    entry.assets.push(asset);
    for (const r of asset.regions) {
      if (!entry.regions.has(r.id)) {
        entry.regions.set(r.id, r);
      }
    }
  }

  const uniqueRegionIds = new Set();
  for (const [, entry] of subjectMap) {
    for (const rid of entry.regions.keys()) uniqueRegionIds.add(rid);
  }

  const allRegionIds = [...uniqueRegionIds];
  // Natural sort: Intl.Collator with numeric: true sorts "2" before "10".
  // JS has no natsort equivalent, so this is the idiomatic zero-dependency approach.
  const natCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
  const allSubjects = [...subjectMap.entries()].sort((a, b) => natCollator.compare(a[0], b[0]));
  for (const [, entry] of allSubjects) {
    entry.assets.sort((a, b) => natCollator.compare(a.session || a.path, b.session || b.path));
  }

  // Filter subjects by region if a region filter is active
  let displaySubjects = allSubjects;
  if (dandisetRegionFilter) {
    const filterDescendants = getDescendantIds(dandisetRegionFilter);
    displaySubjects = allSubjects.filter(([, entry]) => {
      return [...entry.regions.keys()].some(rid => filterDescendants.has(rid));
    });
  }

  const subjects = displaySubjects;
  const PAGE_SIZE = 20;
  let currentPage = 0;
  const totalPages = Math.ceil(subjects.length / PAGE_SIZE);

  // Open on the page that holds the requested subject, if any. Subjects are
  // paginated, so a deep link to one on a later page would otherwise have no
  // card in the DOM for enterSubjectViewFromURL to select.
  let initialPage = 0;
  if (initialSubjectDir) {
    const idx = subjects.findIndex(([, entry]) => entry.subjectDir === initialSubjectDir);
    if (idx >= 0) initialPage = Math.floor(idx / PAGE_SIZE);
  }

  function render(page) {
    currentPage = page;
    const start = page * PAGE_SIZE;
    const end = Math.min(start + PAGE_SIZE, subjects.length);
    const pageSubjects = subjects.slice(start, end);

    const backButtonHtml = previousRegionIdsForDandiset.length > 0
      ? `<button class="dandiset-back-btn" id="dandiset-back-btn">&larr; Back to all Dandisets</button>`
      : '';

    let html = `
      <div class="region-header">
        ${backButtonHtml}
        <div class="region-name">Dandiset ${dandisetId}</div>
        <div class="dandiset-detail-title" id="dandiset-detail-title">${escapeHtml(title)}</div>
        <a class="dandiset-external-link" href="https://dandiarchive.org/dandiset/${dandisetId}" target="_blank" rel="noopener">
          View on DANDI Archive &#8599;
        </a>
      </div>
      <div class="region-stats">
        <div class="stat-item">
          <div class="stat-value">${dandisetRegionFilter ? `${subjects.length} / ${subjectMap.size}` : subjectMap.size}</div>
          <div class="stat-label">Subjects</div>
        </div>
        <div class="stat-item">
          <div class="stat-value">${uniqueRegionIds.size || structureIds.length}</div>
          <div class="stat-label">Brain Regions</div>
        </div>
      </div>
    `;

    if (subjectMap.size === 0) {
      html += '<p class="no-data-msg">No asset data available for this dandiset.</p>';
    } else {
      // Region visibility toggles
      const displayRegionIds = new Set();
      for (const [, entry] of subjects) {
        for (const rid of entry.regions.keys()) displayRegionIds.add(rid);
      }
      const regionList = [...displayRegionIds].map(rid => {
        const r = dandiRegions[String(rid)] || {};
        const s = idToStructure[rid] || {};
        return {
          id: rid,
          name: r.name || s.name || `Region ${rid}`,
          acronym: r.acronym || s.acronym || '',
          color: r.color_hex_triplet || s.color_hex_triplet || 'aaaaaa',
        };
      }).sort((a, b) => a.name.localeCompare(b.name));

      // Render region toggles into the 3D viewer overlay
      const toggleOverlay = document.getElementById('region-visibility-overlay');
      if (regionList.length > 0) {
        const wasCollapsed = toggleOverlay.classList.contains('collapsed');
        let toggleHtml = `<div class="region-visibility-header"><label class="region-visibility-all-label"><input type="checkbox" id="toggle-all-region-visibility"> Brain Regions (${regionList.length})</label><button class="region-visibility-collapse-btn" title="Collapse">${wasCollapsed ? '&#x25B6;' : '&#x25BC;'}</button></div>`;
        toggleHtml += `<div class="region-visibility-list">`;
        for (const r of regionList) {
          const checked = !hiddenRegionIds.has(r.id);
          toggleHtml += `<label class="region-visibility-row" title="${escapeHtml(r.name)}">`;
          toggleHtml += `<input type="checkbox" data-region-id="${r.id}" ${checked ? 'checked' : ''}>`;
          toggleHtml += `<span class="region-visibility-dot" style="background:#${escapeHtml(r.color)}"></span>`;
          toggleHtml += `<span class="region-visibility-name">${escapeHtml(r.acronym || r.name)}</span>`;
          toggleHtml += `</label>`;
        }
        toggleHtml += `</div>`;
        toggleOverlay.innerHTML = toggleHtml;
        toggleOverlay.classList.remove('hidden');
      } else {
        toggleOverlay.innerHTML = '';
        toggleOverlay.classList.add('hidden');
      }

      // "All Subjects" button above the header
      html += `<div class="asset-card${dandisetRegionFilter ? '' : ' asset-card-selected'}" data-region-ids='${JSON.stringify(allRegionIds)}' data-all="true">`;
      html += `<span class="asset-card-filename">All Subjects</span>`;
      html += `<span class="asset-card-region-count">${uniqueRegionIds.size} regions</span>`;
      html += `</div>`;

      html += `<div class="dandiset-list-header">Subjects <span class="dandiset-list-hint">click to filter</span></div>`;

      for (const [subjectId, entry] of pageSubjects) {
        const regionIds = JSON.stringify([...entry.regions.keys()]);
        const dandiFilesUrl = `https://dandiarchive.org/dandiset/${dandisetId}/draft/files?location=${encodeURIComponent(entry.subjectDir)}`;
        const regionCount = entry.regions.size;
        const electrodeData = dandisetElectrodes[dandisetId] || {};
        const hasAnyElectrodes = entry.assets.some(a => electrodeData[a.asset_id]?.length > 0);
        const isMultiSession = entry.assets.length > 1;

        if (isMultiSession) {
          const sessionKeys = [...new Set(entry.assets.map(a => a.session || a.path))];
          const electrodeAssets = entry.assets.map(a => {
            const sessionKey = a.session || a.path;
            return {
              id: a.asset_id,
              label: a.session ? `ses-${a.session}` : a.path.split('/').pop(),
              sessionKey,
              color: SESSION_ELECTRODE_COLORS[sessionKeys.indexOf(sessionKey) % SESSION_ELECTRODE_COLORS.length],
            };
          });

          // Expandable subject card with session rows
          html += `<div class="subject-group">`;
          html += `<div class="asset-card subject-card-expandable" data-region-ids='${regionIds}' data-electrode-assets="${escapeHtml(JSON.stringify(electrodeAssets))}" data-subject-dir="${escapeHtml(entry.subjectDir)}">`;
          if (hasAnyElectrodes) html += `<span class="electrode-indicator" title="Has electrode coordinates"></span>`;
          html += `<span class="expand-arrow">&#x25B6;</span>`;
          html += `<span class="asset-card-filename">${escapeHtml(subjectId)}</span>`;
          const uniqueSessions = new Set(entry.assets.map(a => a.session || a.path)).size;
          const sessionWord = uniqueSessions === 1 ? 'session' : 'sessions';
          const fileInfo = entry.assets.length > uniqueSessions ? `, ${entry.assets.length} files` : '';
          html += `<span class="asset-card-region-count">${uniqueSessions} ${sessionWord}${fileInfo}, ${regionCount} region${regionCount !== 1 ? 's' : ''}</span>`;
          html += `<a class="asset-card-ext" href="${escapeHtml(dandiFilesUrl)}" target="_blank" rel="noopener" title="View on DANDI Archive">&#8599;</a>`;
          html += `</div>`;
          html += `<div class="session-list hidden">`;
          for (const asset of entry.assets) {
            const sessionLabel = asset.session || '';
            let descLabel = '';
            if (asset.desc) {
              descLabel = ` (${asset.desc})`;
            } else {
              // Derive a short type label from the filename
              const fname = asset.path.split('/').pop();
              if (fname.includes('processed-only_behavior')) descLabel = ' (behavior-only)';
              else if (fname.includes('behavior+ecephys+image')) descLabel = ' (processed)';
              else if (fname.includes('behavior+ecephys')) descLabel = ' (processed)';
              else if (fname.includes('ecephys+image')) descLabel = ' (ecephys+image)';
            }
            const label = sessionLabel ? `ses-${sessionLabel}${descLabel}` : asset.path.split('/').pop();
            const assetRegionIds = JSON.stringify(asset.regions.map(r => r.id));
            const sessionHasElectrodes = electrodeData[asset.asset_id]?.length > 0;
            const tooltip = `Session: ${sessionLabel || 'unknown'}\nPath: ${asset.path}\nAsset ID: ${asset.asset_id}`;
            html += `<div class="session-row" title="${escapeHtml(tooltip)}" data-asset-id="${escapeHtml(asset.asset_id)}" data-region-ids='${assetRegionIds}' data-subject-dir="${escapeHtml(entry.subjectDir)}">`;
            if (sessionHasElectrodes) {
              const sessionKey = asset.session || asset.path;
              const color = SESSION_ELECTRODE_COLORS[sessionKeys.indexOf(sessionKey) % SESSION_ELECTRODE_COLORS.length];
              html += `<span class="electrode-indicator" title="Has electrode coordinates" style="background:#${color}; box-shadow:0 0 4px #${color}99"></span>`;
            }
            html += `<span class="session-row-label">${escapeHtml(label)}</span>`;
            html += `<span class="asset-card-region-count">${asset.regions.length} region${asset.regions.length !== 1 ? 's' : ''}</span>`;
            html += `</div>`;
          }
          html += `</div>`;
          html += `</div>`;
        } else {
          // Single-session subject card (original behavior)
          const singleAsset = entry.assets[0];
          const singleHasElectrodes = electrodeData[singleAsset.asset_id]?.length > 0;
          // The session label is carried on the card so the session view can
          // name it in the filter bar, matching the rows of multi-session
          // subjects. Empty when the filename has no _ses- part.
          const singleSessionLabel = singleAsset.session ? `ses-${singleAsset.session}` : '';
          html += `<div class="asset-card" data-region-ids='${regionIds}' data-subject-dir="${escapeHtml(entry.subjectDir)}" data-asset-id="${escapeHtml(singleAsset.asset_id)}" data-session-label="${escapeHtml(singleSessionLabel)}">`;
          if (singleHasElectrodes) html += `<span class="electrode-indicator" title="Has electrode coordinates"></span>`;
          html += `<span class="asset-card-filename">${escapeHtml(subjectId)}</span>`;
          html += `<span class="asset-card-region-count">${regionCount} region${regionCount !== 1 ? 's' : ''}</span>`;
          html += `<a class="asset-card-ext" href="${escapeHtml(dandiFilesUrl)}" target="_blank" rel="noopener" title="View on DANDI Archive">&#8599;</a>`;
          html += `</div>`;
        }
      }

      // Pagination controls
      if (totalPages > 1) {
        html += `<div class="pagination">`;
        html += `<button class="pagination-btn" data-page="${page - 1}" ${page === 0 ? 'disabled' : ''}>&laquo; Prev</button>`;
        html += `<span class="pagination-info">${start + 1}&ndash;${end} of ${subjects.length}</span>`;
        html += `<button class="pagination-btn" data-page="${page + 1}" ${page >= totalPages - 1 ? 'disabled' : ''}>Next &raquo;</button>`;
        html += `</div>`;
      }
    }

    panel.innerHTML = html;
    attachCardListeners();

    const backBtn = document.getElementById('dandiset-back-btn');
    if (backBtn) {
      backBtn.addEventListener('click', () => {
        const targets = previousRegionIdsForDandiset.slice();
        if (targets.length === 1) {
          enterRegionView(targets[0]);
        } else if (targets.length > 1) {
          enterMultiRegionView(targets);
        }
      });
    }
  }

  function attachCardListeners() {
    // Multi-session subject card: expand/collapse the inline session list,
    // then route to enterSubjectView. The expand/collapse is panel chrome
    // (specific to this card layout); the navigation work lives in
    // enterSubjectView and is shared with enterSubjectViewFromURL.
    panel.querySelectorAll('.subject-card-expandable').forEach(card => {
      card.addEventListener('click', (e) => {
        if (e.target.closest('.asset-card-ext')) return;

        const group = card.closest('.subject-group');
        const sessionList = group.querySelector('.session-list');
        const arrow = card.querySelector('.expand-arrow');
        const isExpanded = group.classList.contains('expanded');
        if (isExpanded) {
          group.classList.remove('expanded');
          sessionList.classList.add('hidden');
          arrow.classList.remove('expanded');
        } else {
          group.classList.add('expanded');
          sessionList.classList.remove('hidden');
          arrow.classList.add('expanded');
        }

        enterSubjectView(subjectViewParamsFromCard(card, dandisetId));

        panel.querySelectorAll('.asset-card').forEach(c => c.classList.remove('asset-card-selected'));
        panel.querySelectorAll('.session-row').forEach(r => r.classList.remove('session-row-selected'));
        card.classList.add('asset-card-selected');
      });
    });

    // Session row inside an expanded subject group: route to enterSessionView.
    panel.querySelectorAll('.session-row').forEach(row => {
      row.addEventListener('click', () => {
        enterSessionView(sessionViewParamsFromRow(row, dandisetId));

        panel.querySelectorAll('.asset-card').forEach(c => c.classList.remove('asset-card-selected'));
        panel.querySelectorAll('.session-row').forEach(r => r.classList.remove('session-row-selected'));
        row.classList.add('session-row-selected');
      });
    });

    // Single-session subject card or "All Subjects" card. The "All Subjects"
    // branch is structurally a return-to-dandiset-view (not a subject/session
    // entry) so it stays inline rather than going through enterSubjectView.
    // The single-session subject branch routes to enterSessionView (assetId
    // present) or enterSubjectView (assetId absent).
    panel.querySelectorAll('.asset-card:not(.subject-card-expandable)').forEach(card => {
      card.addEventListener('click', (e) => {
        if (e.target.closest('.asset-card-ext')) return;

        if (card.dataset.all) {
          // "All Subjects" — return to the full dandiset view from a subject /
          // session / region-filter sub-state. Routes through transitionView
          // so currentView and the cross-cutting cleanup land in one place.
          const hadRegionFilter = dandisetRegionFilter !== null;
          transitionView('dandiset', () => {
            filterTreeByDandiset(dandisetId);
            hideSubjectFilter();
            clearElectrodePoints();
            setHash(`dandiset=${dandisetId}`);
            if (hadRegionFilter) {
              spotlightDandisetRegions(structureIds);
              updateDandisetPanel(dandisetId, structureIds);
              const newAllCard = panel.querySelector('.asset-card[data-all]');
              if (newAllCard) newAllCard.classList.add('asset-card-selected');
              return;
            }
            spotlightDandisetRegions(JSON.parse(card.dataset.regionIds || '[]'));
            filterRegionVisibilityRows(null);
          });
          if (hadRegionFilter) return;
        } else if (card.dataset.assetId) {
          enterSessionView({
            dandisetId,
            subjectDir: card.dataset.subjectDir,
            assetId: card.dataset.assetId,
            regionIds: JSON.parse(card.dataset.regionIds || '[]'),
            sessionLabel: card.dataset.sessionLabel || '',
          });
        } else {
          enterSubjectView({
            dandisetId,
            subjectDir: card.dataset.subjectDir,
            regionIds: JSON.parse(card.dataset.regionIds || '[]'),
            electrodeAssets: [],
            subjectName: card.querySelector('.asset-card-filename')?.textContent
              || (card.dataset.subjectDir || '').replace(/^sub-/, ''),
          });
        }

        panel.querySelectorAll('.asset-card').forEach(c => c.classList.remove('asset-card-selected'));
        panel.querySelectorAll('.session-row').forEach(r => r.classList.remove('session-row-selected'));
        card.classList.add('asset-card-selected');
      });
    });

    // Pagination buttons
    panel.querySelectorAll('.pagination-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const page = parseInt(btn.dataset.page);
        if (page >= 0 && page < totalPages) {
          render(page);
        }
      });
    });

    // Region visibility toggles
    // After updating hiddenRegionIds, update the mesh for a given region
    function applyVisibilityToMesh(rid) {
      const meshId = meshIdForRegion(rid);
      if (!meshId || !meshObjects[meshId]) return;
      const overlay = document.getElementById('region-visibility-overlay');
      // Check if ANY visible toggle region sharing this mesh is still checked
      const shouldShow = [...overlay.querySelectorAll('.region-visibility-row:not(.row-filtered) input[type="checkbox"]')].some(otherCb => {
        const otherRid = parseInt(otherCb.dataset.regionId);
        if (hiddenRegionIds.has(otherRid)) return false;
        return meshIdForRegion(otherRid) === meshId;
      });
      if (shouldShow) {
        applyActive(meshObjects[meshId]);
      } else {
        applyDimmed(meshObjects[meshId]);
      }
    }

    const overlay = document.getElementById('region-visibility-overlay');
    overlay.querySelectorAll('.region-visibility-row input[type="checkbox"]').forEach(cb => {
      cb.addEventListener('change', () => {
        const rid = parseInt(cb.dataset.regionId);
        if (cb.checked) {
          hiddenRegionIds.delete(rid);
        } else {
          hiddenRegionIds.add(rid);
        }
        applyVisibilityToMesh(rid);
        filterRegionVisibilityRows();  // update toggle-all state
        syncTreeCheckboxes();
      });
    });

    const collapseBtn = overlay.querySelector('.region-visibility-collapse-btn');
    if (collapseBtn) {
      collapseBtn.addEventListener('click', (e) => {
        e.preventDefault();
        overlay.classList.toggle('collapsed');
        collapseBtn.innerHTML = overlay.classList.contains('collapsed') ? '&#x25B6;' : '&#x25BC;';
      });
    }

    const toggleAll = overlay.querySelector('#toggle-all-region-visibility');
    if (toggleAll) {
      filterRegionVisibilityRows();  // set initial toggle-all state
      toggleAll.addEventListener('change', () => {
        const checked = toggleAll.checked;
        // Collect affected mesh IDs to update after all checkboxes are set
        const affectedMeshIds = new Set();
        overlay.querySelectorAll('.region-visibility-row:not(.row-filtered) input[type="checkbox"]').forEach(cb => {
          const rid = parseInt(cb.dataset.regionId);
          cb.checked = checked;
          if (checked) {
            hiddenRegionIds.delete(rid);
          } else {
            hiddenRegionIds.add(rid);
          }
          const meshId = meshIdForRegion(rid);
          if (meshId) affectedMeshIds.add(meshId);
        });
        // Apply visibility for all affected meshes
        for (const meshId of affectedMeshIds) {
          if (!meshObjects[meshId]) continue;
          if (checked) {
            applyActive(meshObjects[meshId]);
          } else {
            applyDimmed(meshObjects[meshId]);
          }
        }
        syncTreeCheckboxes();
      });
    }
  }

  render(initialPage);
}

function filterTreeByStructureIds(structureIds) {
  const activeIds = new Set(structureIds);

  // Add all ancestors so tree paths remain visible
  for (const sid of structureIds) {
    let current = idToStructure[sid]?.parent_structure_id;
    while (current != null) {
      activeIds.add(current);
      current = idToStructure[current]?.parent_structure_id;
    }
  }

  // Expand tree paths to matching nodes
  for (const sid of structureIds) {
    expandToNode(sid);
  }

  // Apply active/inactive styling
  const container = document.getElementById('hierarchy-tree');
  container.querySelectorAll('.tree-node').forEach(node => {
    const id = parseInt(node.dataset.id);
    const label = node.querySelector(':scope > .tree-node-content .tree-label');
    const dot = node.querySelector(':scope > .tree-node-content .tree-color-dot');
    if (!activeIds.has(id)) {
      if (label) { label.classList.add('dandiset-inactive'); label.classList.remove('dandiset-active'); }
      if (dot) { dot.classList.add('dandiset-inactive'); dot.classList.remove('dandiset-active'); }
    } else {
      if (label) { label.classList.remove('dandiset-inactive'); label.classList.add('dandiset-active'); }
      if (dot) { dot.classList.remove('dandiset-inactive'); dot.classList.add('dandiset-active'); }
    }
  });
}

// Spotlight part of the selected dandiset (a region filter, a subject, a
// session, or all of it) and point the tree checkboxes at the same set.
function spotlightDandisetRegions(structureIds) {
  dandisetViewRegionIds = structureIds.slice();
  syncTreeCheckboxes();
  return spotlightRegions(structureIds);
}

function filterRegionVisibilityRows(regionIds) {
  const overlay = document.getElementById('region-visibility-overlay');
  const activeSet = regionIds ? new Set(regionIds) : null;
  let visibleCount = 0;
  const rows = overlay.querySelectorAll('.region-visibility-row');
  rows.forEach(row => {
    const rid = parseInt(row.querySelector('input[type="checkbox"]').dataset.regionId);
    if (!activeSet || activeSet.has(rid)) {
      row.classList.remove('row-filtered');
      visibleCount++;
    } else {
      row.classList.add('row-filtered');
    }
  });
  const headerLabel = overlay.querySelector('.region-visibility-all-label');
  if (headerLabel) {
    const total = rows.length;
    headerLabel.lastChild.textContent = ` Brain Regions (${activeSet ? visibleCount : total})`;
  }
  // Update toggle-all checkbox state
  const ta = overlay.querySelector('#toggle-all-region-visibility');
  if (ta) {
    const cbs = [...overlay.querySelectorAll('.region-visibility-row:not(.row-filtered) input[type="checkbox"]')];
    if (cbs.length === 0) { ta.checked = false; ta.indeterminate = false; }
    else {
      const allChecked = cbs.every(c => c.checked);
      const noneChecked = cbs.every(c => !c.checked);
      ta.checked = allChecked;
      ta.indeterminate = !allChecked && !noneChecked;
    }
  }
}

// Enter the subject view: a dandiset's recordings narrowed to one subject.
// Updates state, scene, tree filter, electrodes, URL hash, and visibility
// overlay. Does NOT touch panel-card selection styling — callers (the
// inline click handlers in attachCardListeners and enterSubjectViewFromURL) own
// that because it depends on which DOM element was the click target.
function enterSubjectView({ dandisetId, subjectDir, regionIds, electrodeAssets, subjectName }) {
  transitionView('subject', () => {
    filterTreeByStructureIds(regionIds);
    showSubjectFilter(`Subject: ${subjectName}`);

    showElectrodePointsForAssets(dandisetId, electrodeAssets, { colorBySession: true });
    setHash(`dandiset=${dandisetId}&subject=${encodeURIComponent(subjectDir)}`);

    spotlightDandisetRegions(regionIds);
    filterRegionVisibilityRows(regionIds);
  });
}

// Enter the session view: a single recording session (asset) within a subject.
// Same shape as enterSubjectView but renders single-session electrodes and
// includes the session asset ID in the URL hash. If assetId is missing the
// view degrades to "subject" semantics (no electrodes); kept on this entry
// point so the single-session-card click can route through it without a
// per-case branch.
function enterSessionView({ dandisetId, subjectDir, assetId, regionIds, sessionLabel }) {
  transitionView('session', () => {
    filterTreeByStructureIds(regionIds);
    // A single-file subject whose filename carries no session ID has nothing
    // to put after the separator, so it gets the subject view's label rather
    // than "name / " with a dangling slash.
    const subjectName = subjectDir.replace(/^sub-/, '');
    showSubjectFilter(sessionLabel ? `${subjectName} / ${sessionLabel}` : `Subject: ${subjectName}`);

    if (assetId) {
      showElectrodePoints(dandisetId, assetId);
      setHash(`dandiset=${dandisetId}&subject=${encodeURIComponent(subjectDir)}&session=${encodeURIComponent(assetId)}`);
    } else {
      clearElectrodePoints();
      setHash(`dandiset=${dandisetId}&subject=${encodeURIComponent(subjectDir)}`);
    }

    spotlightDandisetRegions(regionIds);
    filterRegionVisibilityRows(regionIds);
  });
}

// Helpers: extract enterSubjectView/enterSessionView params from a panel
// DOM element. Used by both the inline click handlers and enterSubjectViewFromURL
// so all four entry paths read the same data attributes the same way.
function subjectViewParamsFromCard(card, dandisetId) {
  return {
    dandisetId,
    subjectDir: card.dataset.subjectDir,
    regionIds: JSON.parse(card.dataset.regionIds || '[]'),
    electrodeAssets: JSON.parse(card.dataset.electrodeAssets || '[]'),
    subjectName: card.querySelector('.asset-card-filename')?.textContent
      || (card.dataset.subjectDir || '').replace(/^sub-/, ''),
  };
}

function sessionViewParamsFromRow(row, dandisetId) {
  return {
    dandisetId,
    subjectDir: row.dataset.subjectDir,
    assetId: row.dataset.assetId,
    regionIds: JSON.parse(row.dataset.regionIds || '[]'),
    sessionLabel: row.querySelector('.session-row-label')?.textContent || '',
  };
}

// Deep-link entry point. Called from applyURLState when the URL contains
// &subject= (and optionally &session=). Looks up the matching DOM element
// in the dandiset panel (rendered by the prior enterDandisetView call) and
// calls enterSubjectView / enterSessionView directly. Replaces the prior
// pattern of synthesizing element.click() to delegate to inline handlers.
function enterSubjectViewFromURL(dandisetId, subjectDir, sessionAssetId) {
  const panel = document.getElementById('region-panel');

  // Specific session: find the row, expand the parent group for visibility,
  // route to enterSessionView.
  if (sessionAssetId) {
    const sessionRow = panel.querySelector(`.session-row[data-asset-id="${CSS.escape(sessionAssetId)}"]`);
    if (sessionRow) {
      const group = sessionRow.closest('.subject-group');
      if (group) {
        group.classList.add('expanded');
        const sessionList = group.querySelector('.session-list');
        const arrow = group.querySelector('.expand-arrow');
        if (sessionList) sessionList.classList.remove('hidden');
        if (arrow) arrow.classList.add('expanded');
      }
      enterSessionView(sessionViewParamsFromRow(sessionRow, dandisetId));
      panel.querySelectorAll('.asset-card').forEach(c => c.classList.remove('asset-card-selected'));
      panel.querySelectorAll('.session-row').forEach(r => r.classList.remove('session-row-selected'));
      sessionRow.classList.add('session-row-selected');
      return;
    }
  }

  // Subject only: find the subject card.
  const card = panel.querySelector(`.asset-card[data-subject-dir="${CSS.escape(subjectDir)}"]`);
  if (!card) return;

  if (card.classList.contains('subject-card-expandable')) {
    // Multi-session subject: expand and enter subject view.
    const group = card.closest('.subject-group');
    if (group) {
      group.classList.add('expanded');
      const sessionList = group.querySelector('.session-list');
      const arrow = card.querySelector('.expand-arrow');
      if (sessionList) sessionList.classList.remove('hidden');
      if (arrow) arrow.classList.add('expanded');
    }
    enterSubjectView(subjectViewParamsFromCard(card, dandisetId));
  } else {
    // Single-session card: assetId presence selects between session and subject view.
    const assetId = card.dataset.assetId;
    const regionIds = JSON.parse(card.dataset.regionIds || '[]');
    const subjectName = card.querySelector('.asset-card-filename')?.textContent || '';
    if (assetId) {
      enterSessionView({ dandisetId, subjectDir, assetId, regionIds, sessionLabel: card.dataset.sessionLabel || '' });
    } else {
      enterSubjectView({ dandisetId, subjectDir, regionIds, electrodeAssets: [], subjectName });
    }
  }

  panel.querySelectorAll('.asset-card').forEach(c => c.classList.remove('asset-card-selected'));
  panel.querySelectorAll('.session-row').forEach(r => r.classList.remove('session-row-selected'));
  card.classList.add('asset-card-selected');
}

// ── Electrode Points ───────────────────────────────────────────────────────
async function fetchElectrodes(dandisetId) {
  if (dandisetElectrodes[dandisetId]) return dandisetElectrodes[dandisetId];
  try {
    const resp = await fetch(`${activeAtlas.dataPrefix}electrodes/${dandisetId}.json?v=${await dataVersion()}`);
    if (!resp.ok) return null;
    const data = await resp.json();
    dandisetElectrodes[dandisetId] = data;
    return data;
  } catch { return null; }
}

async function showElectrodePoints(dandisetId, assetId) {
  return showElectrodePointsForAssets(dandisetId, [assetId]);
}

async function showElectrodePointsForAssets(dandisetId, assetRefs, { colorBySession = false } = {}) {
  clearElectrodePoints();
  const gen = atlasLoadGeneration;
  const assetCoords = await fetchElectrodes(dandisetId);
  if (!assetCoords || atlasChangedSince(gen)) return;

  const subjectLabel = document.getElementById('subject-filter-label')?.textContent || `Dandiset ${dandisetId}`;
  const assets = assetRefs.map(ref => (
    typeof ref === 'string'
      ? { id: ref, label: 'Selected session', sessionKey: ref, color: 'ff4466' }
      : ref
  ));
  const coords = [];
  const colors = [];
  const pointInfo = [];
  for (const asset of assets) {
    const assetPoints = assetCoords[asset.id];
    if (!assetPoints?.length) continue;
    const validPoints = assetPoints.filter(coord => !isZeroCoordinate(coord));
    if (validPoints.length === 0) continue;

    const startIndex = coords.length;
    coords.push(...validPoints);
    const sessionLabel = asset.label || asset.sessionKey || 'Session';
    const assetLabel = `Asset ${asset.id.slice(0, 8)}`;
    for (let i = 0; i < validPoints.length; i++) {
      pointInfo.push({
        index: startIndex + i,
        sessionLabel,
        subjectLabel,
        assetLabel,
        coord: validPoints[i],
      });
    }

    if (colorBySession) {
      const color = new THREE.Color(`#${asset.color || 'ff4466'}`);
      for (let i = 0; i < validPoints.length; i++) {
        colors.push(color.r, color.g, color.b);
      }
    }
  }
  if (!coords || coords.length === 0) return;

  // The pipeline writes coordinates in the unit of the atlas meshes (µm for
  // the Allen CCF, mm for the others), so no scaling is needed here.
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(coords.length * 3);
  for (let i = 0; i < coords.length; i++) {
    positions[i * 3] = coords[i][0];
    positions[i * 3 + 1] = coords[i][1];
    positions[i * 3 + 2] = coords[i][2];
  }
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  if (colorBySession && colors.length === coords.length * 3) {
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  }

  const material = new THREE.PointsMaterial({
    color: 0xff4466,
    size: activeAtlas.electrodeSize,
    sizeAttenuation: true,
    vertexColors: colorBySession,
    transparent: true,
    opacity: sliderElectrodeOpacity,
  });

  electrodePoints = new THREE.Points(geometry, material);
  electrodePoints.userData.pointInfo = pointInfo;
  worldRoot.add(electrodePoints);
  document.getElementById('electrode-control-row').classList.remove('hidden');

  // Auto-drop the Regions slider when electrodes appear so the active region
  // mesh stops occluding them. User can still raise the slider if they want
  // the region fully opaque. Only drops, never raises — respects users who
  // had set the slider lower already. Triggered here (rather than at view
  // transitions) because this is the precise moment electrodes become
  // visible; views without electrode data don't need the auto-drop.
  const regionSlider = document.getElementById('region-opacity');
  if (regionSlider && parseFloat(regionSlider.value) > ELECTRODE_VIEW_DEFAULT_REGION_OPACITY) {
    regionOpacityBeforeElectrodeDrop = parseFloat(regionSlider.value);
    regionSlider.value = ELECTRODE_VIEW_DEFAULT_REGION_OPACITY;
    regionSlider.dispatchEvent(new Event('input', { bubbles: true }));
  }
}

function isZeroCoordinate(coord) {
  return coord?.length >= 3 && (
    (coord[0] === 0 && coord[1] === 0 && coord[2] === 0) ||
    (coord[0] === -1 && coord[1] === -1 && coord[2] === -1)
  );
}

function clearElectrodePoints() {
  if (electrodePoints) {
    worldRoot.remove(electrodePoints);
    electrodePoints.geometry.dispose();
    electrodePoints.material.dispose();
    electrodePoints = null;
  }
  document.getElementById('electrode-control-row').classList.add('hidden');

  // Undo the auto-drop, unless the user has moved the slider since; their
  // setting wins.
  if (regionOpacityBeforeElectrodeDrop !== null) {
    const regionSlider = document.getElementById('region-opacity');
    if (regionSlider && parseFloat(regionSlider.value) === ELECTRODE_VIEW_DEFAULT_REGION_OPACITY) {
      regionSlider.value = regionOpacityBeforeElectrodeDrop;
      regionSlider.dispatchEvent(new Event('input', { bubbles: true }));
    }
    regionOpacityBeforeElectrodeDrop = null;
  }
}

function enterRegionView(structureId, { expandTree = true, pushState = true } = {}) {
  // The atlas-init view is "enterRegionView(root)" — same code path, different
  // categorical view. Compute newView before transitionView so the wrapper
  // sets currentView correctly.
  const newView = (structureId === meshManifest.root_id) ? 'init' : 'region';
  transitionView(newView, () => {
    // Drop the highlight tint from previously selected regions (if any).
    // The .selected tree-node class is already cleared by transitionView.
    for (const prevId of selectedRegionIds) unhighlightMesh(prevId);

    selectedId = structureId;
    selectedRegionIds = [structureId];
    selectedDandiset = null;
    previousRegionIdsForDandiset = [];
    hiddenRegionIds = new Set();
    clearDandisetExtras();
    document.getElementById('region-visibility-overlay').classList.add('hidden');
    leaveDandisetTreeUI();
    clearElectrodePoints();
    syncTreeCheckboxes();

    // The init view's URL has no hash, the same one enterInitView pushes, so
    // the back button to the home view does not leave #region=<root> behind.
    if (pushState && newView === 'init') {
      history.pushState(null, '', window.location.pathname + window.location.search);
    } else if (pushState) {
      setHash(`region=${structureId}`);
    }

    // The init view shows the atlas's overview regions, where it names any.
    // Every other region, and the root of the other atlases, shows on its own.
    if (newView === 'init' && activeAtlas.overviewRegionIds) {
      spotlightRegions(activeAtlas.overviewRegionIds);
    } else {
      spotlightRegions([structureId]).then((current) => {
        if (current) highlightMesh(structureId);
      });
      highlightMesh(structureId);
    }

    if (expandTree) expandToNode(structureId);
    // Query after expandToNode so lazily-rendered nodes exist in DOM
    const el = document.querySelector(`.tree-node-content[data-id="${structureId}"]`);
    if (el) {
      el.classList.add('selected');
      if (expandTree) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    updateRegionPanel(structureId);
  });
}

// Recompute the mesh-ID cache from dandisetExtraRegionIds. Call after any
// mutation to dandisetExtraRegionIds so decideDisplayMode can read it cheaply.
function recomputeExtraMeshIds() {
  dandisetExtraMeshIds = new Set();
  for (const rid of dandisetExtraRegionIds) {
    const meshId = meshIdForRegion(rid);
    if (meshId !== null) dandisetExtraMeshIds.add(meshId);
  }
}

// Clear the region-of-interest extras and refresh the cache. Used by any
// view transition that leaves the dandiset context.
function clearDandisetExtras() {
  dandisetExtraRegionIds = new Set();
  dandisetExtraMeshIds = new Set();
}

// Strip dandiset-filter visual state from the tree and hide the dandiset
// filter bar. Called by any non-dandiset view that may be entered from a
// dandiset view (e.g. checkbox-driven multi-region entry).
function leaveDandisetTreeUI() {
  document.getElementById('dandiset-filter-bar').classList.add('hidden');
  hideSubjectFilter();
  const tree = document.getElementById('hierarchy-tree');
  tree.querySelectorAll('.dandiset-inactive').forEach(el => el.classList.remove('dandiset-inactive'));
  tree.querySelectorAll('.dandiset-active').forEach(el => el.classList.remove('dandiset-active'));
}

// Reflect current selection in tree row checkboxes. In region/init/multi
// views this mirrors selectedRegionIds. In a dandiset view (and its region
// filter, subject, and session sub-views) the semantics shift to "is this
// region currently visible in 3D": regions the view spotlights are checked
// unless user-hidden, and other regions are checked iff the user added them
// as a region-of-interest extra.
function syncTreeCheckboxes() {
  if (selectedDandiset !== null) {
    const viewRegionSet = new Set(dandisetViewRegionIds.map(String));
    const extraSet = new Set([...dandisetExtraRegionIds].map(String));
    document.querySelectorAll('.tree-checkbox').forEach(cb => {
      const id = cb.dataset.id;
      if (viewRegionSet.has(id)) {
        cb.checked = !hiddenRegionIds.has(parseInt(id));
      } else {
        cb.checked = extraSet.has(id);
      }
    });
    return;
  }
  const selectedSet = new Set(selectedRegionIds.map(String));
  document.querySelectorAll('.tree-checkbox').forEach(cb => {
    cb.checked = selectedSet.has(cb.dataset.id);
  });
}

// Enter the multi-region view: spotlight all given regions, push the
// comma-joined hash, and render the stacked region panel. Treats the most
// recently added id as the "primary" (selectedId) so other code that reads
// selectedId continues to work.
function enterMultiRegionView(ids, { pushState = true, expandTree = true } = {}) {
  const uniqueIds = [...new Set(ids)];
  if (uniqueIds.length === 0) { enterInitView({ pushState }); return; }
  if (uniqueIds.length === 1) { enterRegionView(uniqueIds[0], { pushState, expandTree }); return; }

  transitionView('region', () => {
    for (const prevId of selectedRegionIds) unhighlightMesh(prevId);

    selectedRegionIds = uniqueIds.slice();
    selectedId = uniqueIds[uniqueIds.length - 1];
    selectedDandiset = null;
    previousRegionIdsForDandiset = [];
    hiddenRegionIds = new Set();
    clearDandisetExtras();
    document.getElementById('region-visibility-overlay').classList.add('hidden');
    leaveDandisetTreeUI();
    clearElectrodePoints();

    if (pushState) setHash(`region=${uniqueIds.join(',')}`);

    spotlightRegions(uniqueIds);

    if (expandTree) {
      for (const rid of uniqueIds) expandToNode(rid);
    }
    for (const rid of uniqueIds) {
      const el = document.querySelector(`.tree-node-content[data-id="${rid}"]`);
      if (el) el.classList.add('selected');
    }
    syncTreeCheckboxes();

    updateMultiRegionPanel(uniqueIds);
  });
}

// ── Region Panel (Right Sidebar) ───────────────────────────────────────────
function updateRegionPanel(structureId) {
  const panel = document.getElementById('region-panel');
  const region = dandiRegions[String(structureId)];
  const s = idToStructure[structureId];

  if (!region && !s) {
    panel.innerHTML = '<p class="placeholder-text">No data for this region.</p>';
    return;
  }

  const name = region ? region.name : s.name;
  const acronym = region ? region.acronym : s.acronym;
  const color = region ? region.color_hex_triplet : (s.color_hex_triplet || 'aaaaaa');
  const atlasLinkTemplate = activeAtlas.regionLinkTemplate;
  const atlasUrl = atlasLinkTemplate ? atlasLinkTemplate.replace('{id}', structureId) : null;

  // Merge all dandisets (direct + sub-region) into one deduplicated list
  let allDandisets = [];
  if (region) {
    const seen = new Set();
    for (const did of (region.dandisets || [])) { seen.add(did); allDandisets.push(did); }
    for (const did of (region.total_dandisets || [])) { if (!seen.has(did)) { seen.add(did); allDandisets.push(did); } }
  }

  const PAGE_SIZE = 20;
  const totalPages = Math.ceil(allDandisets.length / PAGE_SIZE);
  let currentPage = 0;

  function render(page) {
    currentPage = page;
    const start = page * PAGE_SIZE;
    const end = Math.min(start + PAGE_SIZE, allDandisets.length);
    const pageDandisets = allDandisets.slice(start, end);

    const extLink = atlasUrl
      ? ` <a class="region-ext-link" href="${atlasUrl}" target="_blank" rel="noopener" title="View on atlas">&#8599;</a>`
      : '';
    let html = `
      <div class="region-header">
        <div class="region-name">${escapeHtml(name)}${extLink}</div>
        <div class="region-acronym">${escapeHtml(acronym)}</div>
        <div class="region-color-bar" style="background: #${escapeHtml(color)}"></div>
      </div>
    `;

    if (region) {
      const totalCount = region.total_dandiset_count || region.dandiset_count || allDandisets.length;
      html += `<div class="region-stats">
        <div class="stat-item">
          <div class="stat-value">${totalCount}</div>
          <div class="stat-label">Dandisets</div>
        </div>
        <div class="stat-item">
          <div class="stat-value">${(region.total_file_count || region.file_count).toLocaleString()}</div>
          <div class="stat-label">NWB Files</div>
        </div>
      </div>`;

      if (allDandisets.length > 0) {
        html += `<div class="dandiset-list-header">Dandisets <span class="dandiset-list-hint">click to view in 3D</span></div>`;
        for (const did of pageDandisets) {
          const regionCount = (dandisetToStructures[did] || []).length;
          const hasElectrodes = dandisetsWithElectrodes.has(did);
          html += `
            <div class="dandiset-card" data-dandiset-id="${did}">
              <div class="dandiset-card-top">
                ${hasElectrodes ? '<span class="electrode-indicator" title="Has electrode coordinates"></span>' : ''}
                <span class="dandiset-card-id">${did}</span>
                <span class="dandiset-card-count">${regionCount} region${regionCount !== 1 ? 's' : ''}</span>
                <a class="dandiset-card-ext" href="https://dandiarchive.org/dandiset/${did}" target="_blank" rel="noopener" title="Open on DANDI Archive">&#8599;</a>
              </div>
              <div class="dandiset-card-title" data-dandiset-id="${did}">${escapeHtml(dandisetTitles[did] || '')}</div>
            </div>`;
        }

        if (totalPages > 1) {
          html += `<div class="pagination">`;
          html += `<button class="pagination-btn" data-page="${page - 1}" ${page === 0 ? 'disabled' : ''}>&laquo; Prev</button>`;
          html += `<span class="pagination-info">${start + 1}&ndash;${end} of ${allDandisets.length}</span>`;
          html += `<button class="pagination-btn" data-page="${page + 1}" ${page >= totalPages - 1 ? 'disabled' : ''}>Next &raquo;</button>`;
          html += `</div>`;
        }
      }
    } else {
      html += '<p class="no-data-msg">No DANDI datasets reference this region.</p>';
    }

    panel.innerHTML = html;

    // Click dandiset cards
    panel.querySelectorAll('.dandiset-card').forEach(card => {
      card.addEventListener('click', (e) => {
        if (e.target.closest('.dandiset-card-ext')) return;
        enterDandisetView(card.dataset.dandisetId);
      });
    });

    // Pagination buttons
    panel.querySelectorAll('.pagination-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const p = parseInt(btn.dataset.page);
        if (p >= 0 && p < totalPages) render(p);
      });
    });
  }

  render(0);
}

// Renders the right panel for the multi-region view: a stack of selected
// region cards (with a remove control) followed by the union of dandisets
// across all selections. Pagination over the union list, same widget as the
// single-region panel.
function updateMultiRegionPanel(ids) {
  const panel = document.getElementById('region-panel');

  const regionInfos = ids.map(rid => {
    const r = dandiRegions[String(rid)];
    const s = idToStructure[rid];
    return {
      id: rid,
      name: r ? r.name : (s ? s.name : `Region ${rid}`),
      acronym: r ? r.acronym : (s ? s.acronym : ''),
      color: r ? r.color_hex_triplet : (s && s.color_hex_triplet) || 'aaaaaa',
      dandisets: r ? mergedDandisetsForRegion(r) : [],
    };
  });

  const seen = new Set();
  const unionDandisets = [];
  for (const info of regionInfos) {
    for (const did of info.dandisets) {
      if (!seen.has(did)) { seen.add(did); unionDandisets.push(did); }
    }
  }

  const PAGE_SIZE = 20;
  const totalPages = Math.max(1, Math.ceil(unionDandisets.length / PAGE_SIZE));

  function render(page) {
    const start = page * PAGE_SIZE;
    const end = Math.min(start + PAGE_SIZE, unionDandisets.length);
    const pageDandisets = unionDandisets.slice(start, end);

    let html = `<div class="multi-region-header"><div class="multi-region-title">${ids.length} regions selected</div></div>`;
    html += `<div class="multi-region-card-stack">`;
    for (const info of regionInfos) {
      html += `
        <div class="multi-region-card" data-region-id="${info.id}">
          <span class="multi-region-card-dot" style="background:#${escapeHtml(info.color)}"></span>
          <div class="multi-region-card-text">
            <div class="multi-region-card-name">${escapeHtml(info.name)}</div>
            ${info.acronym ? `<div class="multi-region-card-acronym">${escapeHtml(info.acronym)}</div>` : ''}
          </div>
          <button class="multi-region-card-remove" data-region-id="${info.id}" title="Remove from selection">&times;</button>
        </div>`;
    }
    html += `</div>`;

    if (unionDandisets.length > 0) {
      html += `<div class="dandiset-list-header">Dandisets <span class="dandiset-list-hint">union across selected regions &middot; click to view in 3D</span></div>`;
      for (const did of pageDandisets) {
        const regionCount = (dandisetToStructures[did] || []).length;
        const hasElectrodes = dandisetsWithElectrodes.has(did);
        html += `
          <div class="dandiset-card" data-dandiset-id="${did}">
            <div class="dandiset-card-top">
              ${hasElectrodes ? '<span class="electrode-indicator" title="Has electrode coordinates"></span>' : ''}
              <span class="dandiset-card-id">${did}</span>
              <span class="dandiset-card-count">${regionCount} region${regionCount !== 1 ? 's' : ''}</span>
              <a class="dandiset-card-ext" href="https://dandiarchive.org/dandiset/${did}" target="_blank" rel="noopener" title="Open on DANDI Archive">&#8599;</a>
            </div>
            <div class="dandiset-card-title" data-dandiset-id="${did}">${escapeHtml(dandisetTitles[did] || '')}</div>
          </div>`;
      }

      if (totalPages > 1) {
        html += `<div class="pagination">`;
        html += `<button class="pagination-btn" data-page="${page - 1}" ${page === 0 ? 'disabled' : ''}>&laquo; Prev</button>`;
        html += `<span class="pagination-info">${start + 1}&ndash;${end} of ${unionDandisets.length}</span>`;
        html += `<button class="pagination-btn" data-page="${page + 1}" ${page >= totalPages - 1 ? 'disabled' : ''}>Next &raquo;</button>`;
        html += `</div>`;
      }
    } else {
      html += '<p class="no-data-msg">No DANDI datasets reference these regions.</p>';
    }

    panel.innerHTML = html;

    panel.querySelectorAll('.multi-region-card-remove').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const rid = parseInt(btn.dataset.regionId);
        const remaining = selectedRegionIds.filter(x => x !== rid);
        if (remaining.length === 0) enterInitView({ pushState: true });
        else if (remaining.length === 1) enterRegionView(remaining[0]);
        else enterMultiRegionView(remaining);
      });
    });

    panel.querySelectorAll('.dandiset-card').forEach(card => {
      card.addEventListener('click', (e) => {
        if (e.target.closest('.dandiset-card-ext')) return;
        enterDandisetView(card.dataset.dandisetId);
      });
    });

    panel.querySelectorAll('.pagination-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const p = parseInt(btn.dataset.page);
        if (p >= 0 && p < totalPages) render(p);
      });
    });
  }

  render(0);
}

function mergedDandisetsForRegion(region) {
  const seen = new Set();
  const out = [];
  for (const did of (region.dandisets || [])) { seen.add(did); out.push(did); }
  for (const did of (region.total_dandisets || [])) { if (!seen.has(did)) { seen.add(did); out.push(did); } }
  return out;
}

// ── Hierarchy Tree (Left Sidebar) ──────────────────────────────────────────
function buildHierarchyTree() {
  const container = document.getElementById('hierarchy-tree');
  container.innerHTML = '';

  for (const rootNode of structureGraph) {
    container.appendChild(createTreeNode(rootNode, 0));
  }
}

function createTreeNode(node, depth) {
  const el = document.createElement('div');
  el.className = 'tree-node';
  el.dataset.id = node.id;
  // Recorded so lazy renderers (expandAllForSearch) can pass depth + 1 to
  // children instead of reverse-engineering it from the row's padding.
  el.dataset.depth = depth;

  const hasChildren = node.children && node.children.length > 0;
  const region = dandiRegions[String(node.id)];
  const hasData = !!region;
  const hasMesh = !noMeshIds.has(node.id);
  const color = node.color_hex_triplet || 'aaaaaa';

  // Content row
  const content = document.createElement('div');
  content.className = 'tree-node-content';
  content.dataset.id = node.id;
  // The indent itself is in style.css, which narrows the step on small screens.
  content.style.setProperty('--depth', depth);

  // Toggle arrow
  const toggle = document.createElement('span');
  toggle.className = `tree-toggle ${hasChildren ? '' : 'leaf'}`;
  toggle.textContent = '\u25B6'; // right triangle

  // Multi-select checkbox. Shown for any region that has a 3D mesh and isn't
  // the root (root has its own "everything" semantics via init view). Regions
  // without dandiset data are still selectable; their right-panel content just
  // reports that no dandisets reference them.
  const isRoot = node.id === meshManifest.root_id;
  const showCheckbox = hasMesh && !isRoot;
  let checkbox = null;
  if (showCheckbox) {
    checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.className = 'tree-checkbox';
    checkbox.dataset.id = node.id;
    checkbox.title = 'Add to / remove from multi-region selection';
    // Initial checked state mirrors syncTreeCheckboxes' rules so lazy-rendered
    // tree branches don't desync with the active view.
    if (selectedDandiset !== null) {
      if (dandisetViewRegionIds.includes(node.id)) {
        checkbox.checked = !hiddenRegionIds.has(node.id);
      } else {
        checkbox.checked = dandisetExtraRegionIds.has(node.id);
      }
    } else {
      checkbox.checked = selectedRegionIds.includes(node.id);
    }
  }

  // Color dot — hollow ring if no mesh
  const dot = document.createElement('span');
  dot.className = 'tree-color-dot';
  if (hasData && !hasMesh) {
    dot.style.background = 'transparent';
    dot.style.border = `2px solid #${color}`;
  } else {
    dot.style.background = `#${color}`;
  }
  if (!hasData) dot.style.opacity = '0.3';

  // Label
  const label = document.createElement('span');
  let labelClass = hasData ? 'has-data' : 'no-data';
  if (hasData && !hasMesh) labelClass += ' no-mesh';
  label.className = `tree-label ${labelClass}`;
  label.textContent = node.acronym ? `${node.name} (${node.acronym})` : node.name;
  label.title = hasData && !hasMesh ? `${node.name} (no 3D mesh available)` : node.name;

  content.appendChild(toggle);
  if (checkbox) content.appendChild(checkbox);
  content.appendChild(dot);
  content.appendChild(label);

  if (selectedRegionIds.includes(node.id)) content.classList.add('selected');

  if (checkbox) {
    // Stop propagation so the row click handler doesn't ALSO fire (which
    // would replace the selection with the just-toggled region).
    checkbox.addEventListener('click', (e) => e.stopPropagation());
    checkbox.addEventListener('change', async (e) => {
      e.stopPropagation();

      if (selectedDandiset !== null) {
        // Dandiset view and its region filter, subject, and session
        // sub-views: the checkbox toggles visibility (for regions the view
        // spotlights) or ROI overlay membership (for any other region).
        // Branching on currentView === 'dandiset' sent subject and session
        // views down the multi-region path below, so unticking a region
        // dropped the user out of the dandiset into the atlas init view.
        const isInView = dandisetViewRegionIds.includes(node.id);

        if (isInView) {
          if (checkbox.checked) hiddenRegionIds.delete(node.id);
          else hiddenRegionIds.add(node.id);
          // The 3D viewer's region-visibility-overlay holds a sibling
          // checkbox for the same region. Dispatching change on it reuses
          // the overlay's existing handler (which updates the mesh + the
          // toggle-all state) and keeps both control surfaces in sync.
          const overlayCb = document.querySelector(`.region-visibility-row input[data-region-id="${node.id}"]`);
          if (overlayCb) {
            overlayCb.checked = checkbox.checked;
            overlayCb.dispatchEvent(new Event('change'));
          } else {
            syncScene();
          }
        } else {
          if (checkbox.checked) {
            dandisetExtraRegionIds.add(node.id);
            const gen = atlasLoadGeneration;
            await loadRegionMesh(node.id);
            if (atlasChangedSince(gen)) return;
          } else {
            dandisetExtraRegionIds.delete(node.id);
          }
          recomputeExtraMeshIds();
          syncScene();
        }
        return;
      }

      // Region / init / multi-region context: checkbox drives the
      // selectedRegionIds set directly. Root is filtered out: in non-Allen
      // init view selectedRegionIds = [root] as an internal "everything is
      // active" marker, but a user-driven selection should never include
      // root (otherwise root renders 'active' = opaque brain, defeating the
      // glass-brain context view).
      const rootId = meshManifest.root_id;
      const baseIds = selectedRegionIds.filter(x => x !== node.id && x !== rootId);
      const nextIds = checkbox.checked ? [...baseIds, node.id] : baseIds;
      if (nextIds.length === 0) enterInitView({ pushState: true });
      else if (nextIds.length === 1) enterRegionView(nextIds[0], { expandTree: false });
      else enterMultiRegionView(nextIds, { expandTree: false });
    });
  }

  // Badge: show counts (dandisets normally, subjects when a dandiset is selected)
  if (hasData) {
    const badge = document.createElement('span');
    badge.className = 'tree-badge';
    renderBadge(badge, node.id);
    content.appendChild(badge);
  }

  el.appendChild(content);

  // Children container (lazy: only rendered when expanded)
  let childrenEl = null;
  if (hasChildren) {
    childrenEl = document.createElement('div');
    childrenEl.className = 'tree-children';
    childrenEl.dataset.parentId = node.id;
    el.appendChild(childrenEl);

    // Disclosure triangle: expand/collapse ONLY. Selection and view changes
    // are intentionally decoupled — clicking the triangle should not pick the
    // region (so users can browse the hierarchy without disturbing the
    // current selection or the multi-region checkboxes).
    toggle.addEventListener('click', (e) => {
      e.stopPropagation();

      if (childrenEl.children.length === 0) {
        for (const child of node.children) {
          childrenEl.appendChild(createTreeNode(child, depth + 1));
        }
      }

      const isExpanded = childrenEl.classList.toggle('expanded');
      toggle.classList.toggle('expanded', isExpanded);
    });
  }

  // Row click (label / color dot / badge / empty space): select the region.
  // Clicks that originate on the toggle triangle or the checkbox are handled
  // by their own listeners and stop propagation, so they never reach here.
  content.addEventListener('click', (e) => {
    e.stopPropagation();
    if (node.id === meshManifest.root_id) {
      enterInitView({ pushState: true });
    } else if (selectedDandiset) {
      filterDandisetPanelByRegion(node.id);
    } else {
      enterRegionView(node.id, { expandTree: false });
    }
    showPanel('details');
  });

  return el;
}

function expandToNode(structureId) {
  // Walk up the tree to find ancestors, then expand each
  const path = [];
  let current = structureId;
  while (current != null) {
    path.unshift(current);
    const s = idToStructure[current];
    current = s ? s.parent_structure_id : null;
  }

  for (const id of path) {
    const nodeEl = document.querySelector(`.tree-node[data-id="${id}"]`);
    if (!nodeEl) continue;
    const childrenEl = nodeEl.querySelector(':scope > .tree-children');
    if (!childrenEl) continue;
    const contentEl = nodeEl.querySelector(':scope > .tree-node-content');
    const toggle = contentEl?.querySelector('.tree-toggle');

    // Lazy-render children if needed
    if (childrenEl.children.length === 0) {
      const s = idToStructure[id];
      if (s && s.children) {
        const depth = path.indexOf(id);
        for (const child of s.children) {
          childrenEl.appendChild(createTreeNode(child, depth + 1));
        }
      }
    }

    childrenEl.classList.add('expanded');
    if (toggle) toggle.classList.add('expanded');
  }
}

// ── Search ─────────────────────────────────────────────────────────────────
// One box searches two things: brain regions, by filtering the tree, and
// dandisets, which are listed above the tree.
function setupSearch() {
  const searchBox = document.getElementById('search-box');
  let debounceTimer;

  searchBox.addEventListener('input', () => {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(runSearch, 200);
  });

  // Enter opens a dandiset typed or pasted by number.
  searchBox.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' || !/^\d{6}$/.test(searchQuery())) return;
    clearTimeout(debounceTimer);
    runSearch();
    document.querySelector('#search-results .search-result')?.click();
  });

  document.getElementById('search-results').addEventListener('click', (e) => {
    const result = e.target.closest('.search-result');
    if (result) openSearchResult(result.dataset.atlasKey, result.dataset.dandisetId);
  });
}

// The search box's text in lower case. A pasted reference such as
// "DANDI:000021" or a dandiarchive.org URL is reduced to the number.
function searchQuery() {
  const text = document.getElementById('search-box').value.trim().toLowerCase();
  const reference = text.match(/(?:dandi:|dandiset\/)(\d{6})/);
  return reference ? reference[1] : text;
}

function runSearch() {
  const query = searchQuery();
  const regionCount = filterTree(query);
  const dandisetCount = renderDandisetResults(query);
  // With no regions to show, the list may use the tree's space as well.
  document.getElementById('search-results').classList.toggle('full-height', regionCount === 0);

  const empty = document.getElementById('search-empty');
  empty.classList.toggle('hidden', !query || regionCount > 0);
  empty.textContent = dandisetCount > 0
    ? 'No brain regions match.'
    : `No brain regions or dandisets match \u201c${query}\u201d.`;
}

// List the dandisets whose number or title contains every word of the query:
// those in the loaded atlas first, then those in other atlases. A dandiset in
// several atlases gets a row for each. Returns the number of rows.
function renderDandisetResults(query) {
  const container = document.getElementById('search-results');
  // One letter matches nearly every title.
  const words = query.length > 1 ? query.split(/\s+/) : [];
  const matches = (did) => {
    const text = `${did} ${dandisetTitles[did] || ''}`.toLowerCase();
    return words.length > 0 && words.every(word => text.includes(word));
  };

  const here = Object.keys(dandisetToStructures).filter(matches).sort()
    .map(did => ({ did, atlasKey: activeAtlasKey }));
  const elsewhere = atlasIndex
    .filter(atlas => atlas.key !== activeAtlasKey && ATLAS_CONFIGS[atlas.key])
    .flatMap(atlas => atlas.dandisets
      .filter(matches)
      .map(did => ({ did, atlasKey: atlas.key, atlasName: atlas.name })));

  const row = ({ did, atlasKey, atlasName }) => `
    <button type="button" class="search-result" data-atlas-key="${escapeHtml(atlasKey)}" data-dandiset-id="${escapeHtml(did)}">
      <span class="search-result-top">
        <span class="search-result-id">${escapeHtml(did)}</span>
        ${atlasName ? `<span class="search-result-atlas">${escapeHtml(atlasName)}</span>` : ''}
      </span>
      <span class="search-result-title">${escapeHtml(dandisetTitles[did] || '')}</span>
    </button>`;
  const group = (heading, rows) => (rows.length === 0 ? '' : `
    <h3 class="search-results-heading">${heading} (${rows.length})</h3>${rows.map(row).join('')}`);

  container.innerHTML = group('Dandisets', here) + group('Dandisets in other atlases', elsewhere);
  container.scrollTop = 0;
  const count = here.length + elsewhere.length;
  container.classList.toggle('hidden', count === 0);
  return count;
}

function openSearchResult(atlasKey, dandisetId) {
  // The tree is about to show the dandiset's regions, which the search text
  // would hide.
  document.getElementById('search-box').value = '';
  runSearch();

  if (atlasKey === loadedAtlasKey) {
    enterDandisetView(dandisetId);
  } else {
    const url = new URL(window.location);
    url.searchParams.set('atlas', atlasKey);
    url.hash = `dandiset=${dandisetId}`;
    history.pushState(null, '', url);
    applyURLState();
  }
  showPanel('details');
}

// Hide the tree rows that do not match and are not on the way to one that
// does. Returns the number of matching regions.
function filterTree(query) {
  const container = document.getElementById('hierarchy-tree');

  if (!query) {
    // Show all nodes
    container.querySelectorAll('.tree-node').forEach(n => {
      n.classList.remove('search-hidden');
    });
    return 0;
  }

  // First expand the entire tree so we can search all nodes
  expandAllForSearch();

  // Mark matching nodes
  const allNodes = container.querySelectorAll('.tree-node');
  const matchingIds = new Set();
  let matchCount = 0;

  // Find which structure IDs match
  for (const [sid, region] of Object.entries(dandiRegions)) {
    if (
      region.acronym.toLowerCase().includes(query) ||
      region.name.toLowerCase().includes(query)
    ) {
      matchingIds.add(parseInt(sid));
      // Also include ancestors so the path is visible
      let current = idToStructure[parseInt(sid)]?.parent_structure_id;
      while (current != null) {
        matchingIds.add(current);
        current = idToStructure[current]?.parent_structure_id;
      }
    }
  }

  // Also match non-data structures by name/acronym in the tree
  for (const [idStr, s] of Object.entries(idToStructure)) {
    const id = parseInt(idStr);
    if (
      (s.acronym && s.acronym.toLowerCase().includes(query)) ||
      (s.name && s.name.toLowerCase().includes(query))
    ) {
      matchingIds.add(id);
      matchCount++;
      let current = s.parent_structure_id;
      while (current != null) {
        matchingIds.add(current);
        current = idToStructure[current]?.parent_structure_id;
      }
    }
  }

  allNodes.forEach(n => {
    const id = parseInt(n.dataset.id);
    if (matchingIds.has(id)) {
      n.classList.remove('search-hidden');
    } else {
      n.classList.add('search-hidden');
    }
  });
  return matchCount;
}

function expandAllForSearch() {
  // Expand top-level nodes so search can find rendered tree nodes
  // We only expand nodes that have DANDI data descendants to keep it manageable
  const container = document.getElementById('hierarchy-tree');

  function expandNode(node) {
    const childrenEl = node.querySelector(':scope > .tree-children');
    if (!childrenEl) return;

    const id = parseInt(node.dataset.id);
    const s = idToStructure[id];

    // Lazy-render children
    if (childrenEl.children.length === 0 && s && s.children) {
      // Children sit one level below this node. The previous version divided
      // the row's paddingLeft by 16, which yields depth + 0.5 (padding is
      // depth * 16 + 8) and was then passed as the child depth, so
      // search-rendered rows sat 8px short of toggle-rendered ones.
      const depth = parseInt(node.dataset.depth || '0', 10);
      for (const child of s.children) {
        childrenEl.appendChild(createTreeNode(child, depth + 1));
      }
    }

    childrenEl.classList.add('expanded');
    const toggle = node.querySelector(':scope > .tree-node-content .tree-toggle');
    if (toggle) toggle.classList.add('expanded');

    // Recursively expand children
    childrenEl.querySelectorAll(':scope > .tree-node').forEach(expandNode);
  }

  container.querySelectorAll(':scope > .tree-node').forEach(expandNode);
}

// ── Loading UI ─────────────────────────────────────────────────────────────
function updateLoadingText(text) {
  const el = document.getElementById('loading-text');
  if (el) el.textContent = text;
}

function showLoading() {
  document.getElementById('loading-overlay').classList.remove('hidden');
}

function hideLoading() {
  document.getElementById('loading-overlay').classList.add('hidden');
}

// ── Animation Loop ─────────────────────────────────────────────────────────
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

// ── Orientation Buttons ────────────────────────────────────────────────────
function setView(view) {
  const c = brainCenter;
  const d = activeAtlas.camDist;

  if (activeAtlas.coordSystem === 'ras') {
    // RAS: X=Right, Y=Anterior, Z=Superior
    switch (view) {
      case 'dorsal':    camera.position.set(c.x, c.y, c.z + d); camera.up.set(0, 1, 0); break;
      case 'ventral':   camera.position.set(c.x, c.y, c.z - d); camera.up.set(0, -1, 0); break;
      case 'anterior':  camera.position.set(c.x, c.y + d, c.z); camera.up.set(0, 0, 1); break;
      case 'posterior': camera.position.set(c.x, c.y - d, c.z); camera.up.set(0, 0, 1); break;
      case 'left':      camera.position.set(c.x - d, c.y, c.z); camera.up.set(0, 0, 1); break;
      case 'right':     camera.position.set(c.x + d, c.y, c.z); camera.up.set(0, 0, 1); break;
    }
  } else {
    // Allen CCF: X = anterior-posterior, Y = dorsal(low)-ventral(high), Z = left-right
    switch (view) {
      case 'dorsal':    camera.position.set(c.x, c.y - d, c.z); camera.up.set(-1, 0, 0); break;
      case 'ventral':   camera.position.set(c.x, c.y + d, c.z); camera.up.set(1, 0, 0);  break;
      case 'anterior':  camera.position.set(c.x - d, c.y, c.z); camera.up.set(0, -1, 0); break;
      case 'posterior': camera.position.set(c.x + d, c.y, c.z); camera.up.set(0, -1, 0); break;
      case 'left':      camera.position.set(c.x, c.y, c.z - d); camera.up.set(0, -1, 0); break;
      case 'right':     camera.position.set(c.x, c.y, c.z + d); camera.up.set(0, -1, 0); break;
    }
  }
  // Recreate OrbitControls so it caches a fresh quaternion matching
  // the new camera.up. Without this, mouse orbit uses the stale axis.
  recreateOrbitControls(c);
}

document.getElementById('orient-buttons').addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (btn) setView(btn.dataset.view);
});

// ── Panel Tabs (narrow screens) ────────────────────────────────────────────
// On a narrow screen the two sidebars share one slot below the viewer and
// body[data-panel] says which one is showing. On a wide screen both are always
// visible and the attribute has no effect, so callers do not need to know
// which layout is active.
function showPanel(name) {
  document.body.dataset.panel = name;
  for (const tab of document.querySelectorAll('#panel-tabs [role="tab"]')) {
    tab.setAttribute('aria-selected', String(tab.dataset.panel === name));
  }
  // The tree was not laid out while it was hidden, so the scroll that follows
  // a selection made in the 3D view did nothing. Catch up now.
  if (name === 'regions') {
    document.querySelector('.tree-node-content.selected')?.scrollIntoView({ block: 'nearest' });
  }
}

document.getElementById('panel-tabs').addEventListener('click', (e) => {
  const tab = e.target.closest('[role="tab"]');
  if (tab) showPanel(tab.dataset.panel);
});

// Sideways phone: the handle on the viewer's right edge hides the tabs and
// panel so the brain gets the full screen, and brings them back. The class
// only has CSS behind it in that layout, so turning the phone upright shows
// the panel again without touching the state here. The viewer's
// ResizeObserver picks up the new canvas size.
document.getElementById('panel-toggle').addEventListener('click', (e) => {
  const collapsed = document.body.classList.toggle('panel-collapsed');
  const label = collapsed ? 'Show panel' : 'Hide panel';
  e.currentTarget.setAttribute('aria-expanded', String(!collapsed));
  e.currentTarget.setAttribute('aria-label', label);
  e.currentTarget.title = label;
});

// A link that names a region or dandiset is asking for the details; a bare
// atlas starts on the tree.
if (window.location.hash.slice(1)) showPanel('details');

// The per-region visibility list opens over the top right of the viewer. On a
// narrow screen that is a large share of the brain, so it starts collapsed
// there. Keep the query in step with the narrow-screen block in style.css.
if (window.matchMedia('(max-width: 768px), (pointer: coarse) and (max-height: 500px)').matches) {
  document.getElementById('region-visibility-overlay').classList.add('collapsed');
}

// ── Sidebar Resize ─────────────────────────────────────────────────────────
function setupResize() {
  const handle = document.getElementById('resize-handle');
  const sidebar = document.getElementById('sidebar-left');
  let dragging = false;

  handle.addEventListener('mousedown', (e) => {
    e.preventDefault();
    dragging = true;
    handle.classList.add('dragging');
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';
  });

  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    const newWidth = Math.max(200, Math.min(e.clientX, window.innerWidth * 0.5));
    sidebar.style.width = newWidth + 'px';
    onResize();
  });

  window.addEventListener('mouseup', () => {
    if (!dragging) return;
    dragging = false;
    handle.classList.remove('dragging');
    document.body.style.cursor = '';
    document.body.style.userSelect = '';
  });
}

setupResize();

// ── Alpha Sliders ───────────────────────────────────────────────────────────
document.getElementById('electrode-opacity').addEventListener('input', (e) => {
  sliderElectrodeOpacity = parseFloat(e.target.value);
  if (electrodePoints) {
    if (sliderElectrodeOpacity === 0) {
      worldRoot.remove(electrodePoints);
    } else {
      if (!electrodePoints.parent) worldRoot.add(electrodePoints);
      electrodePoints.material.opacity = sliderElectrodeOpacity;
    }
  }
});

document.getElementById('region-opacity').addEventListener('input', (e) => {
  sliderRegionOpacity = parseFloat(e.target.value);
  // In-place opacity update on each non-dimmed mesh's existing material.
  // Deliberately does NOT re-run applyDisplayMode and does NOT touch
  // depthWrite. Reason: applyDisplayMode for 'active' sets
  // `depthWrite = sliderRegionOpacity >= 1`, which turns depth writes off as
  // soon as the user drags the slider below 1. Without depth writes, Three.js
  // falls back to sort-by-mesh-center for transparent rendering, which
  // produces wrong layering when meshes overlap volumetrically (e.g. the
  // hippocampus mesh ends up behind a larger surrounding region whose center
  // is closer to the camera). Production main avoids this by leaving
  // depthWrite at whatever applyDisplayMode set on the last selection change
  // (true at slider=1, the entry value). The cost of leaving depthWrite=true
  // is that geometry strictly inside the active mesh (e.g. electrodes inside
  // a region) gets culled by the depth test even at low alpha; that's an
  // accepted trade-off, see [[depth_rendering_issues]] and the PR #17
  // discussion. Revisit if we adopt order-independent transparency or a
  // hierarchy-aware renderOrder scheme.
  for (const mesh of Object.values(meshObjects)) {
    const mode = mesh.userData.displayMode;
    if (mode === 'hidden' || mode === 'silhouette') continue;
    if (sliderRegionOpacity === 0) {
      mesh.visible = false;
      continue;
    }
    mesh.visible = true;
    const orig = mesh.userData.originalMaterial;
    if (!orig) continue;
    // Match the per-mode opacity formulas in applyDisplayMode. Using a
    // single 'orig.opacity * slider' formula for all modes leaks the
    // material's intrinsic translucency into the active/roi modes, which
    // caps the effective opacity below 1 even when the slider reads 1.
    let opacity;
    if (mode === 'active') opacity = sliderRegionOpacity;
    else if (mode === 'roi') opacity = sliderRegionOpacity * 0.35;
    else opacity = orig.opacity * sliderRegionOpacity;  // 'glass'
    mesh.material.opacity = opacity;
    mesh.material.transparent = opacity < 1;
    mesh.material.needsUpdate = true;
  }
});

// ── Dandiset Filter Clear Button ────────────────────────────────────────────
document.getElementById('dandiset-filter-clear').addEventListener('click', clearDandisetFilter);
document.getElementById('subject-filter-clear').addEventListener('click', () => {
  // Return-to-dandiset-view from subject / session / region-filter sub-state.
  // Routes through transitionView so currentView and the cross-cutting cleanup
  // happen in one place. No-op if no dandiset is selected (subject filter
  // shouldn't be visible in that case anyway).
  if (!selectedDandiset) return;
  const hadRegionFilter = dandisetRegionFilter !== null;
  transitionView('dandiset', () => {
    hideSubjectFilter();
    clearElectrodePoints();
    setHash(`dandiset=${selectedDandiset}`);

    filterTreeByDandiset(selectedDandiset);
    const structureIds = dandisetToStructures[selectedDandiset] || [];
    spotlightDandisetRegions(structureIds);
    if (hadRegionFilter) {
      updateDandisetPanel(selectedDandiset, structureIds);
    }
    // Card selection: deselect everything, mark "All Subjects" selected.
    const panel = document.getElementById('region-panel');
    panel.querySelectorAll('.asset-card').forEach(c => c.classList.remove('asset-card-selected'));
    panel.querySelectorAll('.session-row').forEach(r => r.classList.remove('session-row-selected'));
    const allCard = panel.querySelector('.asset-card[data-all]');
    if (allCard) allCard.classList.add('asset-card-selected');
  });
});

// ── URL State ──────────────────────────────────────────────────────────────
//
// The app's deep-link state lives in the URL hash (`location.hash`):
//   #region=672                                           → region view
//   #dandiset=000017                                       → dandiset view
//   #dandiset=000017&region=672                            → dandiset filtered by region
//   #dandiset=000017&subject=sub-M1                        → subject view
//   #dandiset=000017&subject=sub-M1&session=<assetId>      → session view
//   (empty)                                                → atlas init view
//
// setHash writes a new URL via pushState so browser back/forward navigates
// across views. applyURLState reads location.hash and dispatches to the
// matching enter*View function with pushState:false (so the entry function
// doesn't re-push the URL it's reacting to).
function setHash(hash) {
  history.pushState(null, '', '#' + hash);
}

// The atlas to open for a link to a dandiset: the one the link asks for if it
// covers the dandiset, otherwise the first one that does.
async function atlasForDandiset(dandisetId, wantedKey) {
  let atlases;
  try {
    atlases = await fetchAtlasIndex();
  } catch {
    return wantedKey;
  }
  const keys = atlases
    .filter(atlas => ATLAS_CONFIGS[atlas.key] && atlas.dandisets.includes(dandisetId))
    .map(atlas => atlas.key);
  return keys.length === 0 || keys.includes(wantedKey) ? wantedKey : keys[0];
}

// A line above the right panel that explains why a link opened something other
// than what it asked for. The next change of view removes it.
function showLinkNotice(text) {
  document.getElementById('link-notice-text').textContent = text;
  document.getElementById('link-notice').classList.remove('hidden');
}

function hideLinkNotice() {
  document.getElementById('link-notice').classList.add('hidden');
}

document.getElementById('link-notice-close').addEventListener('click', hideLinkNotice);

function atlasSwitchNotice(dandisetId, fromKey, toKey) {
  const name = (key) => atlasIndex.find(atlas => atlas.key === key)?.name || key;
  const others = atlasIndex
    .filter(atlas => atlas.key !== toKey && ATLAS_CONFIGS[atlas.key] && atlas.dandisets.includes(dandisetId))
    .map(atlas => atlas.name);
  return `Dandiset ${dandisetId} has no regions in ${name(fromKey)}, so the viewer opened ${name(toKey)}.`
    + (others.length > 0 ? ` It is also in ${others.join(' and ')}.` : '');
}

async function applyURLState() {
  // URLSearchParams handles URL-decoding and edge cases like '=' in values.
  // location.hash includes the leading '#' which URLSearchParams doesn't want.
  const params = new URLSearchParams(location.hash.slice(1));

  // The query string names the atlas. enterAtlas pushes ?atlas= when a card
  // is picked, so history steps can cross from the landing into an atlas
  // and back, or between atlases; handle those before the hash.
  const atlasParam = new URLSearchParams(window.location.search).get('atlas');
  const atlasKey = ATLAS_CONFIGS[atlasParam] ? atlasParam : null;
  if (!atlasKey && params.size === 0) {
    showLanding();
    return;
  }

  const did = params.get('dandiset');
  let wantedKey = atlasKey || activeAtlasKey;
  let switchedFrom = null;
  if (did) {
    const href = location.href;
    const key = await atlasForDandiset(did, wantedKey);
    // The user went somewhere else in the meantime.
    if (location.href !== href) return;
    if (key !== wantedKey) {
      // A link that names no atlas was not wrong about it.
      if (atlasKey) switchedFrom = atlasKey;
      wantedKey = key;
      // Region IDs mean different things in different atlases.
      params.delete('region');
      const url = new URL(location);
      url.searchParams.set('atlas', key);
      url.hash = params;
      history.replaceState(null, '', url);
    }
  }
  if (!sceneInitialized || wantedKey !== loadedAtlasKey) {
    activeAtlasKey = wantedKey;
    activeAtlas = ATLAS_CONFIGS[wantedKey];
    await enterAtlas(wantedKey, { pushState: false, initView: params.size === 0 });
    // The load failed, or another one replaced it.
    if (loadedAtlasKey !== wantedKey) return;
    if (params.size === 0) return;
  } else if (document.body.classList.contains('landing-active')) {
    // Forward from the landing into the atlas that is already loaded.
    enterAtlas(wantedKey, { pushState: false });
    if (params.size === 0) return;
  }

  if (params.size === 0) {
    // No hash — show default (init) view. Guard avoids redundant DOM thrash
    // when a hashchange fires but the init view is already showing.
    if (currentView !== 'init') {
      enterInitView();
    }
    return;
  }

  const region = params.get('region');
  const subject = params.get('subject');
  const session = params.get('session');

  if (did && dandisetToStructures[did]) {
    await enterDandisetView(did, { pushState: false, initialSubjectDir: subject });
    if (region) {
      const rid = parseInt(region);
      if (idToStructure[rid]) filterDandisetPanelByRegion(rid, { pushState: false });
    }
    if (subject) {
      enterSubjectViewFromURL(did, subject, session || null);
    }
    if (switchedFrom && selectedDandiset === did) {
      showLinkNotice(atlasSwitchNotice(did, switchedFrom, wantedKey));
    }
  } else if (region) {
    const ids = region.split(',').map(x => parseInt(x)).filter(x => idToStructure[x]);
    if (ids.length === 1) {
      enterRegionView(ids[0], { expandTree: true, pushState: false });
    } else if (ids.length > 1) {
      enterMultiRegionView(ids, { expandTree: true, pushState: false });
    } else {
      enterInitView();
    }
  } else {
    // Nothing in this atlas matches the link.
    enterInitView();
    if (did) showLinkNotice(`Dandiset ${did} has no brain region data in any of these atlases.`);
  }
}

// popstate alone covers every history step, including fragment-only ones
// (back, forward, and editing the hash in the address bar), because the
// browser fires popstate before hashchange for those. A second hashchange
// listener used to call applyURLState as well, which ran every view
// transition twice per navigation. setHash uses pushState, which fires
// neither event, so nothing depends on hashchange.
window.addEventListener('popstate', () => applyURLState());

// ── Start ──────────────────────────────────────────────────────────────────
init().catch(err => {
  console.error('Failed to initialize:', err);
  updateLoadingText(`Error: ${err.message}`);
});

// Debug hook (opt-in via ?debug=1). Exposes internal state to Playwright and
// DevTools so rendering issues can be diagnosed without UI clicking.
if (new URLSearchParams(window.location.search).get('debug') === '1') {
  window.__debug = {
    get scene() { return scene; },
    get worldRoot() { return worldRoot; },
    get camera() { return camera; },
    get controls() { return controls; },
    get meshObjects() { return meshObjects; },
    get meshManifest() { return meshManifest; },
    get dandiRegions() { return dandiRegions; },
    get activeAtlas() { return activeAtlas; },
    get THREE() { return THREE; },
    meshBounds(id) {
      const m = meshObjects[id];
      if (!m) return null;
      const box = new THREE.Box3().setFromObject(m);
      const c = box.getCenter(new THREE.Vector3());
      return {
        id,
        visible: m.visible,
        worldPosition: m.getWorldPosition(new THREE.Vector3()).toArray(),
        boundsMin: box.min.toArray(),
        boundsMax: box.max.toArray(),
        center: c.toArray(),
      };
    },
    cameraState() {
      return {
        position: camera.position.toArray(),
        up: camera.up.toArray(),
        target: controls ? controls.target.toArray() : null,
        matrixWorld: camera.matrixWorld.elements,
      };
    },
  };
  console.log('[debug] window.__debug exposed');
}
