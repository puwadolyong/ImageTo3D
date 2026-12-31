import { Viewer, parseView } from '/viewer.js';
import { Rig, Bones } from '/rig.js';

const $ = id => document.getElementById(id);
const number = n => Number(n).toLocaleString('en-US');
const radio = (name, value) => {
  if (value !== undefined) document.querySelector(`input[name=${name}][value=${value}]`).checked = true;
  return document.querySelector(`input[name=${name}]:checked`).value;
};

let state = { assets: [], job: null };
let picture = null;      // { data: base64, name }
let face = null;         // base64 of the close-up of the face
const SIDES = { front: 'หน้า', right: 'ขวา', back: 'หลัง', left: 'ซ้าย', top: 'บน' };
const sides = {};        // side -> base64 of a picture that is not sent yet
let selected = null;     // asset id
let layer = 'result';
let shown = '';          // what the viewer currently holds
let deleteArmed = 0;
let viewer = null;
let bones = null;        // the skeleton drawn over the model

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'เกิดข้อผิดพลาด');
  return data;
}

/** Run a user action, show its error, and refresh. */
async function run(action) {
  $('formError').textContent = '';
  try { return await action(); } catch (e) { $('formError').textContent = e.message === 'Failed to fetch' ? 'ติดต่อโปรแกรมไม่ได้ ตรวจว่ายังเปิดอยู่' : e.message; } finally { await refresh(); }
}

// ------------------------------------------------------------ picture

function read(file, use) {
  if (!file) return;
  if (!/^image\/(png|jpeg|webp)$/.test(file.type)) { $('formError').textContent = 'รองรับเฉพาะ PNG, JPG และ WebP'; return; }
  const reader = new FileReader();
  reader.onload = () => { $('formError').textContent = ''; use(reader); };
  reader.readAsDataURL(file);
}

function choose(file) {
  read(file, reader => {
    picture = { data: reader.result.split(',')[1], name: (file.name || 'ภาพ').replace(/\.[^.]+$/, '') };
    $('preview').src = reader.result;
    $('preview').hidden = false;
    $('dropText').hidden = true;
    $('name').value = '';
    $('name').placeholder = picture.name;
    $('generate').disabled = false;
    render();
  });
}

function showFace(url) {
  face = url ? url.split(',')[1] : null;
  if (url) $('facePreview').src = url; else $('facePreview').removeAttribute('src');
  $('facePreview').hidden = $('faceClear').hidden = !url;
  $('faceText').hidden = !!url;
  render();
}
const chooseFace = file => read(file, reader => showFace(reader.result));

$('file').addEventListener('change', e => { choose(e.target.files[0]); e.target.value = ''; });
$('faceFile').addEventListener('change', e => { chooseFace(e.target.files[0]); e.target.value = ''; });
$('faceClear').addEventListener('click', () => showFace(null));
for (const [box, input] of [['drop', 'file'], ['faceDrop', 'faceFile']]) {
  $(box).addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $(input).click(); } });
}

function showSide(side, url) {
  if (url) sides[side] = url.split(',')[1]; else delete sides[side];
  const box = $('side-' + side), image = box.querySelector('img');
  if (url) image.src = url; else image.removeAttribute('src');
  image.hidden = box.querySelector('button').hidden = !url;
  box.querySelector('span').hidden = !!url;
  render();
}
const chooseSide = (side, file) => read(file, reader => showSide(side, reader.result));
const clearSides = () => Object.keys(sides).forEach(side => showSide(side, null));
for (const [side, name] of Object.entries(SIDES)) {
  const box = document.createElement('div');
  box.className = 'side';
  box.id = 'side-' + side;
  box.innerHTML = `<label class="drop small" tabindex="0"><input type="file" accept="image/png,image/jpeg,image/webp" class="hidden" tabindex="-1"><img alt="ภาพด้าน${name}" hidden><span>${name}</span></label><button type="button" aria-label="เอาภาพด้าน${name}ออก" hidden>×</button>`;
  const input = box.querySelector('input');
  input.addEventListener('change', () => { chooseSide(side, input.files[0]); input.value = ''; });
  box.querySelector('label').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  box.querySelector('button').addEventListener('click', () => showSide(side, null));
  $('sideBoxes').append(box);
}
// a picture dropped anywhere is the main picture, unless it lands on another box
const boxOf = e => e.target.closest?.('.side')?.id || (e.target.closest?.('#faceDrop') ? 'faceDrop' : 'drop');
const mark = where => document.querySelectorAll('.drop').forEach(d => d.classList.toggle('over', !!where && (d.id || d.parentElement.id) === where));
addEventListener('dragover', e => { e.preventDefault(); mark(boxOf(e)); });
addEventListener('dragleave', e => { if (!e.relatedTarget) mark(); });
addEventListener('drop', e => {
  e.preventDefault();
  mark();
  const where = boxOf(e), file = e.dataTransfer.files[0];
  if (/\.(glb|gltf|fbx|obj|stl|blend|dae|usdz|zip)$/i.test(file?.name || '')) bring(file); else if (where === 'drop') choose(file); else if (where === 'faceDrop') chooseFace(file); else chooseSide(where.slice(5), file);
});
addEventListener('paste', e => choose([...e.clipboardData.files][0]));

// ------------------------------------------------------------ settings

const LOW = 500, HIGH = 100000;  // the slider is logarithmic
const toSlider = n => Math.log(Math.max(n, LOW) / LOW) / Math.log(HIGH / LOW) * 100;
const setTarget = n => { $('target').value = n; $('targetRange').value = toSlider(n); };
$('targetRange').addEventListener('input', e => { $('target').value = Math.round(LOW * (HIGH / LOW) ** (e.target.value / 100) / 100) * 100; });
$('target').addEventListener('input', e => { $('targetRange').value = toSlider(+e.target.value); });
setTarget(15000);
const settings = () => ({ mode: radio('mode'), target: +$('target').value, height: +$('height').value });

$('create').addEventListener('submit', e => {
  e.preventDefault();
  if (!picture) return;
  $('generate').disabled = true;
  const painted = radio('paint') !== 'none';
  run(async () => {
    const asset = await api('/api/generate', { image: picture.data, name: $('name').value || picture.name, quality: radio('quality'), seed: +$('seed').value, paint: radio('paint'), face: painted ? face : null, ...(painted ? { sides } : {}), ...settings(), mode: radio('mode') === 'keep' ? 'quad' : radio('mode') });
    showFace(null);
    clearSides();
    select(asset.id, false);
  }).then(() => { $('generate').disabled = false; });
});
$('remesh').addEventListener('click', () => {
  if ($('create').reportValidity()) run(async () => { await api(`/api/assets/${selected}/remesh`, settings()); layer = 'result'; });
});

$('repaint').addEventListener('click', () => {
  if ($('create').reportValidity()) run(async () => { await api(`/api/assets/${selected}/paint`, { seed: +$('seed').value, ...(Object.keys(sides).length ? { sides } : {}), ...settings() }); layer = 'result'; clearSides(); });
});
$('sidesRemove').addEventListener('click', () => {
  if ($('create').reportValidity()) run(async () => { await api(`/api/assets/${selected}/paint`, { seed: +$('seed').value, sides: {}, ...settings() }); layer = 'result'; });
});

const sendFace = image => run(async () => { await api(`/api/assets/${selected}/face`, { image, ...settings() }); layer = 'result'; if (image) showFace(null); });
$('faceApply').addEventListener('click', () => { if ($('create').reportValidity()) sendFace(face); });
$('faceRemove').addEventListener('click', () => { if ($('create').reportValidity()) sendFace(null); });

// ------------------------------------------------------------ files from other programs

let arriving = null;     // asset id of a file that is being read; its settings are taken over when it is done
async function bring(file) {
  $('importError').textContent = '';
  if (!file) return;
  if (!/\.glb$/i.test(file.name)) { $('importError').textContent = 'รองรับเฉพาะไฟล์ .glb ไฟล์ชนิดอื่นให้เปิดใน Blender แล้วส่งออกเป็น glTF Binary (.glb)'; return; }
  if (!$('create').reportValidity()) return;
  $('import').disabled = true;
  $('import').textContent = 'กำลังส่งไฟล์…';
  try {
    const about = new URLSearchParams({ name: file.name.replace(/\.[^.]+$/, ''), target: $('target').value, height: $('height').value });
    const response = await fetch('/api/import?' + about, { method: 'POST', headers: { 'Content-Type': 'model/gltf-binary' }, body: file });
    const asset = await response.json();
    if (!response.ok) throw new Error(asset.error || 'นำเข้าไม่สำเร็จ');
    arriving = asset.id;
    layer = 'result';
    await refresh();
    select(asset.id, false);
  } catch (e) {
    $('importError').textContent = e.message === 'Failed to fetch' ? 'ส่งไฟล์ไม่สำเร็จ ไฟล์อาจใหญ่เกินไปหรือโปรแกรมปิดอยู่' : e.message;
  }
  $('import').disabled = false;
  $('import').textContent = 'นำเข้าโมเดล (GLB)';
}
$('import').addEventListener('click', () => $('importFile').click());
$('importFile').addEventListener('change', e => { bring(e.target.files[0]); e.target.value = ''; });
const turn = way => run(async () => { await api(`/api/assets/${selected}/turn`, { way }); layer = 'result'; endEdit(true); });
$('turnYaw').addEventListener('click', () => turn('yaw'));
$('turnTip').addEventListener('click', () => turn('tip'));

// ------------------------------------------------------------ library

const current = () => state.assets.find(a => a.id === selected);
/** Made with the AI the program used before TRELLIS.2: its colours can be projected again, but not painted again. */
const old = a => a.has_dense && a.engine !== 'trellis' && !foreign(a);
const foreign = a => a?.engine === 'import';
const busy = a => a && (a.status === 'queued' || a.status === 'working');

function select(id, copySettings = true) {
  if (id !== selected) { endEdit(true); pose('rest'); }
  selected = id;
  disarm();
  const a = current();
  if (a && copySettings) {
    radio('mode', a.mode); setTarget(a.target); $('height').value = a.height;
  }
  render();
}

function note(a) {
  if (a.status === 'working') return 'กำลังทำ';
  if (a.status === 'queued') return 'รอคิว';
  if (a.status === 'error') return 'ไม่สำเร็จ';
  return number(a.stats.triangles) + ' สามเหลี่ยม';
}

function renderLibrary() {
  $('noAssets').hidden = state.assets.length > 0;
  const box = $('assets'), old = new Map([...box.children].map(c => [c.dataset.id, c]));
  state.assets.forEach((a, i) => {
    let card = old.get(a.id);
    old.delete(a.id);
    if (!card) {
      card = document.createElement('button');
      card.type = 'button';
      card.className = 'asset';
      card.dataset.id = a.id;
      card.append(document.createElement('img'), document.createElement('span'));
      card.firstChild.alt = '';
      card.lastChild.append(document.createTextNode(''), document.createElement('small'));
      card.addEventListener('click', () => select(a.id));
    }
    const src = `/files/${a.id}/thumb.png?v=${a.version}${a.has_dense ? 'd' : ''}`;
    if (card.firstChild.getAttribute('src') !== src) card.firstChild.src = src;
    card.lastChild.firstChild.data = a.name;
    card.lastChild.lastChild.textContent = note(a);
    card.title = a.name;
    card.setAttribute('aria-pressed', a.id === selected);
    if (box.children[i] !== card) box.insertBefore(card, box.children[i] || null);
  });
  old.forEach(c => c.remove());
}

function renderDetails(a) {
  $('details').hidden = !a;
  if (!a) return;
  if (document.activeElement !== $('rename')) $('rename').value = a.name;
  const s = a.stats, rows = !s ? [] : [
    ['สามเหลี่ยม', number(s.triangles)], ...(s.quads ? [['สี่เหลี่ยม', number(s.quads)]] : []), ['จุด', number(s.vertices)],
    ['ต้นฉบับ', number(a.dense_triangles)], ...(a.mode === 'keep' ? [] : [['คลาดจากต้นฉบับ', s.error.toFixed(2) + '%']]), ['ขนาด (ม.)', s.size_m.map(x => x.toFixed(2)).join(' × ')],
    ...(a.face && a.face !== 'none' ? [['ภาพใบหน้า', { used: 'ใช้แล้ว', unused: 'ทาบไม่ตรง', waiting: 'รอใช้' }[a.face]]] : []),
    ...Object.entries({ used: 'ใช้แล้ว', unused: 'ทาบไม่ตรง', waiting: 'รอใช้' }).flatMap(([key, text]) => {
      const names = Object.keys(SIDES).filter(side => a.sides?.[side] === key).map(side => SIDES[side]);
      return names.length ? [['ภาพมุมอื่น ' + text, names.join(' ')]] : [];
    }),
    ...(a.rig ? [['กระดูก', `${a.rig.bones} ชิ้น`], ['นิ้วที่ขยับได้', a.rig.fingers.join(' + ')]] : []),
    foreign(a) ? ['ที่มา', 'ไฟล์ GLB'] : ['โมเดล AI', old(a) ? 'ตัวเก่า (Hunyuan3D)' : 'TRELLIS.2'],
    [foreign(a) ? 'อ่านไฟล์' : 'สร้างรูปทรง', a.generate_seconds + ' วิ'], ...(a.has_colour && a.paint_seconds >= 1 ? [['ลงสี', a.paint_seconds + ' วิ']] : []), ['จัด mesh', a.mesh_seconds + ' วิ'],
  ];
  $('stats').replaceChildren(...rows.flatMap(([k, v]) => { const t = document.createElement('dt'), d = document.createElement('dd'); t.textContent = k; d.textContent = v; return [t, d]; }));
  const warnings = [];
  if (a.message) warnings.push(a.message);
  if (s && s.error > 1) warnings.push(a.mode === 'quad' ? 'รูปทรงเพี้ยนจากต้นฉบับมาก ลองเพิ่มจำนวนสามเหลี่ยม หรือเปลี่ยนเป็นของประกอบฉาก' : 'รูปทรงเพี้ยนจากต้นฉบับมาก ลองเพิ่มจำนวนสามเหลี่ยม');
  if (s && a.mode !== 'keep' && s.holes + s.overlaps) warnings.push(`mesh มีจุดเสีย ${number(s.holes + s.overlaps)} จุด`);
  $('warning').textContent = warnings.join(' · ');
  $('warning').hidden = !warnings.length;
  for (const [id, file] of [['glb', a.rig ? 'rigged.glb' : 'result.glb'], ['fbx', 'unity.zip'], ['obj', 'result.obj'], ['nmap', 'normal.png'], ['cmap', 'albedo.png'], ['mmap', 'material.png']]) {
    $(id).hidden = !s;
    $(id).href = `/files/${a.id}/${file}?download&v=${a.version}`;
  }
  $('colourFiles').hidden = !a.has_colour;
  $('looks').hidden = !s || !a.has_colour || !!bones?.editing;
  $('gloss').disabled = $('metal').disabled = busy(a);
  if (!sliding) {
    const [rough, metal] = a.look || [1, 1];
    $('gloss').value = Math.round((1 - rough) * 100);
    $('metal').value = Math.round(metal * 100);
    showLook();
  }
  $('open').hidden = !state.local;
  $('delete').disabled = busy(a);
  $('faceRemove').hidden = !a.painted || !a.face || a.face === 'none';
  $('faceRemove').disabled = busy(a);
  $('sidesRemove').hidden = !a.painted || !Object.keys(a.sides || {}).length;
  $('sidesRemove').disabled = busy(a);
  const editing = !!bones?.editing;
  $('turns').hidden = $('turnHint').hidden = !foreign(a) || !s || editing || !!a.rig;  // turning would lose the bones
  $('turnYaw').disabled = $('turnTip').disabled = busy(a);
  $('rig').hidden = !s || !!a.rig;
  $('rigged').hidden = !a.rig || editing;
  $('rigEditor').hidden = !editing;
  for (const id of ['rig', 'rigEdit', 'unrig', 'rigAgain']) $(id).disabled = busy(a) || (id === 'rigEdit' && !viewer?.rig);
  $('rigSave').disabled = busy(a) || !viewer?.rig || !Object.keys(viewer.rig.moved).length;
}

$('rename').addEventListener('change', e => run(() => api(`/api/assets/${selected}/rename`, { name: e.target.value })));
$('rename').addEventListener('keydown', e => { if (e.key === 'Enter') e.target.blur(); });
$('open').addEventListener('click', () => run(() => api(`/api/assets/${selected}/open`, {})));
$('cancel').addEventListener('click', () => { if (state.job) run(() => api(`/api/assets/${state.job.asset}/cancel`, {})); });
function disarm() { clearTimeout(deleteArmed); deleteArmed = 0; $('delete').textContent = 'ลบ'; }
$('delete').addEventListener('click', () => {
  if (!deleteArmed) { $('delete').textContent = 'กดอีกครั้งเพื่อลบ'; deleteArmed = setTimeout(disarm, 4000); return; }
  disarm();
  run(async () => { await api(`/api/assets/${selected}/delete`, {}); selected = null; });
});

// ------------------------------------------------------------ bones

let stale = false;       // the joints on the screen may differ from the saved ones
const sendRig = body => run(async () => { await api(`/api/assets/${selected}/rig`, body); layer = 'result'; endEdit(false); stale = true; });
$('rig').addEventListener('click', () => sendRig({}));
$('rigAgain').addEventListener('click', () => sendRig({}));
$('rigSave').addEventListener('click', () => sendRig({ joints: viewer.rig.moved }));
$('unrig').addEventListener('click', () => run(() => api(`/api/assets/${selected}/unrig`, {})));
$('rigEdit').addEventListener('click', () => { layer = 'result'; pose('rest'); bones.editing = true; viewer.draw(); render(); });
$('rigCancel').addEventListener('click', () => { endEdit(true); render(); });
$('rigBoth').addEventListener('change', e => { bones.both = e.target.checked; });
$('showBones').addEventListener('click', () => { bones.shown = !bones.shown; $('showBones').setAttribute('aria-pressed', bones.shown); viewer.draw(); });
document.querySelectorAll('[data-pose]').forEach(b => b.addEventListener('click', () => pose(b.dataset.pose)));

let posed = 'rest';
function pose(name) {
  posed = name;
  if (viewer?.rig) viewer.rig.pose = name;
  document.querySelectorAll('[data-pose]').forEach(b => b.setAttribute('aria-pressed', b.dataset.pose === name));
  viewer?.draw();
}

function endEdit(undo) {
  if (!bones?.editing) return;
  bones.editing = false;
  if (undo) viewer.rig?.undo();
  viewer.draw();
}

// ------------------------------------------------------------ shine

let sliding = false;    // the user has hold of a slider, or its value is on its way
function showLook() {
  $('glossText').value = +$('gloss').value ? `+${$('gloss').value}%` : 'ตามเดิม';
  $('metalText').value = +$('metal').value === 100 ? 'ตามเดิม' : `${$('metal').value}%`;
  if (!viewer) return;
  viewer.looks = [1 - $('gloss').value / 100, $('metal').value / 100];
  viewer.draw();
}
for (const id of ['gloss', 'metal']) {
  $(id).addEventListener('input', () => { sliding = true; showLook(); });
  $(id).addEventListener('change', () => run(async () => {
    sliding = true;
    try { await api(`/api/assets/${selected}/look`, { rough: 1 - $('gloss').value / 100, metal: $('metal').value / 100 }); } finally { sliding = false; }
  }));
}

// ------------------------------------------------------------ viewer

document.querySelectorAll('[data-layer]').forEach(b => b.addEventListener('click', () => { layer = b.dataset.layer; render(); }));
document.querySelectorAll('[data-view]').forEach(b => b.addEventListener('click', () => viewer?.look(+b.dataset.view)));
for (const [id, key] of [['wire', 'wire'], ['colour', 'colour'], ['shine', 'shine'], ['detail', 'detail']]) {
  $(id).addEventListener('click', () => { if (!viewer) return; viewer[key] = !viewer[key]; $(id).setAttribute('aria-pressed', viewer[key]); viewer.draw(); });
}

async function loadModel(a, which) {
  if (stale && !busy(a)) { stale = false; shown = ''; }
  const key = a && which ? `${a.id}/${which}/${which === 'result' ? a.version : a.generate_seconds + '/' + (a.turn || '')}` : '';
  if (key === shown || !viewer) return;
  shown = key;
  if (!key) { viewer.clear(); return; }
  try {
    const grab = async name => { const r = await fetch(`/files/${a.id}/${name}`); if (!r.ok) throw new Error('โหลดโมเดลไม่สำเร็จ'); return r; };
    const picture = name => grab(name).then(r => r.blob()).then(b => createImageBitmap(b, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }));
    const [data, map, colour, material, skeleton, skin] = await Promise.all([
      grab(which + '.view').then(r => r.arrayBuffer()).then(parseView),
      which === 'result' ? picture('normal.png') : null,
      which === 'result' && a.has_colour ? picture('albedo.png') : null,
      which === 'result' && a.has_colour ? picture('material.png') : null,
      which === 'result' && a.rig ? grab('rig.json').then(r => r.json()) : null,
      which === 'result' && a.rig ? grab('rig.view').then(r => r.arrayBuffer()).then(parseView) : null,
    ]);
    if (shown !== key) return;
    viewer.show(data, map, colour, material, skeleton && new Rig(skeleton, skin));
    pose(posed);
    render();
  } catch (e) {
    if (shown === key) { shown = ''; $('formError').textContent = e.message; }
  }
}

function renderStage(a) {
  const has = { dense: !!a?.has_dense, result: !!a?.stats };
  const which = has[layer] ? layer : has.result ? 'result' : has.dense ? 'dense' : null;
  document.querySelectorAll('[data-layer]').forEach(b => { b.setAttribute('aria-pressed', b.dataset.layer === which); b.disabled = !has[b.dataset.layer]; });
  $('detail').disabled = which !== 'result';
  $('colour').disabled = $('shine').disabled = which !== 'result' || !a.has_colour;
  if (which !== 'result') endEdit(true);
  loadModel(a, which);
  $('poses').hidden = which !== 'result' || !a.rig || !!bones?.editing;
  $('showBones').hidden = which !== 'result' || !a.rig;
  $('readout').textContent = which ? `${number(which === 'result' ? a.stats.triangles : a.dense_triangles)} สามเหลี่ยม` : '';
  $('empty').hidden = !!which || !viewer;
  $('emptyTitle').textContent = !a ? 'ใส่ภาพทางซ้าย หรือลากไฟล์ GLB มาวาง' : a.status === 'error' ? (foreign(a) ? 'นำเข้าไม่สำเร็จ' : 'สร้างโมเดลไม่สำเร็จ') : a.name;
  $('emptyText').textContent = !a ? (state.assets.length ? 'หรือเลือกโมเดลจากคลังทางขวา' : 'ภาพเดียวก็สร้างได้ ตัวละครราว 4 นาที บ้านหรือของรายละเอียดเยอะราว 10 นาที') : a.status === 'error' ? a.message : 'รอสักครู่ โมเดลจะขึ้นตรงนี้';
  const job = state.job;
  $('progress').hidden = !job;
  if (job) {
    const owner = state.assets.find(x => x.id === job.asset);
    $('progressText').textContent = (job.asset === selected || !owner ? '' : owner.name + ': ') + job.text;
    $('progressTime').textContent = Math.max(0, Math.round(Date.now() / 1000 - job.started)) + ' วิ';
    $('progressBar').value = job.progress;
  }
}

// ------------------------------------------------------------ loop

function render() {
  const a = current(), more = Object.keys(sides).length > 0;
  renderLibrary();
  renderDetails(a);
  renderStage(a);
  $('keepMode').hidden = !foreign(a);
  if (!foreign(a) && radio('mode') === 'keep') radio('mode', 'quad');
  $('remesh').disabled = !a || busy(a);
  $('remesh').textContent = a && !a.has_dense ? (foreign(a) ? 'ลองนำเข้าไฟล์นี้อีกครั้ง' : 'ลองสร้างโมเดลที่เลือกอีกครั้ง') : 'จัด mesh ใหม่ให้โมเดลที่เลือก';
  $('repaint').disabled = !a || busy(a) || !a.has_dense || foreign(a) || (old(a) && !(more && a.painted));
  $('repaint').textContent = foreign(a) ? 'ใช้สีจากไฟล์ที่นำเข้า' : more ? 'ลงสีใหม่ด้วยภาพมุมอื่น' : a?.has_dense && old(a) ? 'โมเดลเก่า ต้องสร้างใหม่จากภาพ' : a?.painted ? 'ลงสีใหม่ด้วย seed นี้' : 'ลงสีให้โมเดลที่เลือก';
  $('faceApply').hidden = !face || !a?.painted;
  $('faceApply').disabled = busy(a);
  $('faceApply').textContent = a?.face && a.face !== 'none' ? 'เปลี่ยนภาพใบหน้าของโมเดลที่เลือก' : 'ใส่ภาพใบหน้าให้โมเดลที่เลือก';
}


let timer = 0;
async function refresh() {
  clearTimeout(timer);
  try {
    state = await api('/api/state');
    if (selected && !current()) selected = null;
    const come = state.assets.find(a => a.id === arriving);
    if (come && !busy(come)) { arriving = null; if (selected === come.id) select(come.id); }
    render();
  } catch {
    $('formError').textContent = 'ติดต่อโปรแกรมไม่ได้ ตรวจว่ายังเปิดอยู่';
  }
  clearTimeout(timer);
  timer = setTimeout(refresh, state.job || state.assets.some(busy) ? 600 : 4000);
}

try {
  viewer = new Viewer($('view'));
  bones = new Bones($('bones'), viewer);
  bones.onMove = render;
} catch (e) {
  $('formError').textContent = e.message;
}
await refresh();
if (!selected && state.assets.length) select(state.assets[0].id);
