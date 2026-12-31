const $ = id => document.getElementById(id);
const STATES = { ok: '✓ พร้อม', missing: '✕ ยังไม่มี', damaged: '✕ ไฟล์ไม่ครบ', restart: '↻ รอเปิดใหม่', warn: '! ควรดู' };
let state = null;
let failed = '';       // message of the last button press
let restarting = false;

const size = n => n >= 1e9 ? (n / 1e9).toFixed(1) + ' GB' : Math.max(1, Math.round(n / 1e6)) + ' MB';
const span = s => s < 90 ? 'ไม่ถึง 2 นาที' : s < 5400 ? `ราว ${Math.round(s / 60)} นาที` : `ราว ${(s / 3600).toFixed(1)} ชั่วโมง`;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function post(action, body = {}) {
  failed = '';
  try {
    const response = await fetch('/api/setup/' + action, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!response.ok) throw new Error((await response.json()).error);
  } catch (e) {
    failed = e instanceof TypeError ? 'ติดต่อโปรแกรมไม่ได้ ตรวจว่ายังเปิดอยู่' : e.message;
  }
  await refresh();
  return !failed;
}

/** Rows are made once and then filled in, so that focus and opened details survive an update. */
const rows = {};
function row(key) {
  if (rows[key]) return rows[key];
  const r = { root: el('li'), about: el('div') };
  r.title = el('h2');
  r.state = el('span', 'state');
  r.what = el('p');
  r.detail = el('p', 'detail');
  r.about.append(r.title, r.state, r.what, r.detail);
  r.button = el('button');
  r.button.hidden = true;
  r.button.addEventListener('click', () => post('install', { items: [key] }));
  r.work = el('div', 'work');
  r.work.hidden = true;
  r.text = el('span');
  r.time = el('span');
  r.bar = el('progress');
  const line = el('div');
  line.append(r.text, r.time);
  r.work.append(line, r.bar);
  r.root.append(r.about, r.button, r.work);
  $('items').append(r.root);
  return rows[key] = r;
}

function more(r, item) {
  if (r.more) return;
  r.more = el('details');
  r.more.append(el('summary', '', 'แหล่งที่มาและที่เก็บไฟล์'), el('p', '', 'โหลดจาก ' + item.source), el('p', '', 'เก็บที่ ' + item.home));
  if (item.license) {
    const p = el('p', '', item.license.text + ' '), a = el('a', '', 'อ่านสัญญา');
    a.href = item.license.link; a.target = '_blank'; a.rel = 'noopener';
    p.append(a);
    r.more.append(p);
  }
  r.root.append(r.more);
}

function render() {
  const { card, items, job, local } = state;
  const c = row('card');
  c.title.textContent = card.title;
  c.state.textContent = STATES[card.state];
  c.state.className = 'state ' + card.state;
  c.detail.textContent = card.detail;
  if (card.link && !c.link) {
    c.link = el('a', 'button', 'หน้าไดรเวอร์ NVIDIA');
    c.link.href = card.link; c.link.target = '_blank'; c.link.rel = 'noopener';
    c.button.replaceWith(c.link);
  }
  for (const item of items) {
    const r = row(item.key), here = job?.key === item.key, waiting = job?.waiting.includes(item.key), need = item.state === 'missing' || item.state === 'damaged';
    r.title.textContent = item.title;
    r.state.textContent = here ? '↓ กำลังทำ' : waiting ? '… รอคิว' : item.state === 'missing' && !item.required ? '– ยังไม่มี (ไม่บังคับ)' : STATES[item.state];
    r.state.className = 'state ' + (here || waiting ? 'busy' : item.state === 'missing' && !item.required ? 'optional' : item.state);
    r.what.textContent = item.what;
    r.detail.textContent = here ? '' : item.detail;
    r.button.hidden = !need || here || waiting || !local;
    r.button.textContent = item.left < item.size * .999 && item.left > 0 ? `โหลดต่อ อีก ${size(item.left)}` : `ดาวน์โหลด ${size(item.left)}`;
    r.button.setAttribute('aria-label', `${r.button.textContent} ${item.title}`);
    more(r, item);
    r.work.hidden = !here;
    if (here) {
      const loading = job.total > 0;
      r.text.textContent = loading ? `${job.text} ${size(job.done)} จาก ${size(job.total)}` : job.text;
      r.time.textContent = loading && job.speed > 1e4 ? `${(job.speed / 1e6).toFixed(1)} MB/วินาที เหลือ${span((job.total - job.done) / job.speed)}` : '';
      if (loading) { r.bar.max = job.total; r.bar.value = job.done; } else r.bar.removeAttribute('value');
    }
  }
  const lacking = items.filter(i => i.state === 'missing' || i.state === 'damaged');
  const left = lacking.reduce((sum, i) => sum + i.left, 0);
  $('summary').textContent = restarting ? 'กำลังเปิดโปรแกรมใหม่…'
    : state.restart ? 'ติดตั้ง library แล้ว เปิดโปรแกรมใหม่หนึ่งครั้งเพื่อเริ่มใช้'
    : state.complete ? 'ครบทุกอย่าง ใช้งานได้เลย'
    : state.ready ? 'ใช้งานได้แล้ว บางส่วนที่ไม่บังคับยังไม่มี'
    : `ยังใช้งานไม่ได้ ขาดส่วนที่จำเป็น ${lacking.filter(i => i.required).length} รายการ`;
  $('all').hidden = !local || !!job || !lacking.length;
  $('all').textContent = lacking.length > 1 ? `ดาวน์โหลดที่ขาดทั้งหมด ${size(left)}` : lacking.length ? `ดาวน์โหลด ${size(left)}` : '';
  $('restart').hidden = !state.restart || !!job || !local || restarting;
  $('stop').hidden = !job || !local;
  $('enter').hidden = !state.can_enter || state.restart;
  $('enter').textContent = state.ready ? 'เข้าโปรแกรม' : 'เข้าดูคลังโมเดล';
  $('enter').className = state.complete || (state.ready && !lacking.length) ? 'primary' : '';
  $('error').textContent = failed || (state.error ? `${items.find(i => i.key === state.error.key).title}: ${state.error.text}` : '');
  $('note').textContent = !local ? 'ดาวน์โหลดได้จากเครื่องที่เปิดโปรแกรมเท่านั้น'
    : job ? 'ปิดหน้านี้ได้ การดาวน์โหลดทำต่อในหน้าต่างดำ ถ้าปิดโปรแกรม ครั้งหน้าจะโหลดต่อจากเดิม'
    : lacking.length ? `พื้นที่ว่าง ${size(state.free)} การดาวน์โหลดถือว่ายอมรับสัญญาอนุญาตของโมเดลนั้น` : '';
}

let timer = 0;
async function refresh() {
  clearTimeout(timer);
  try {
    state = await (await fetch('/api/setup')).json();
    if (restarting && !state.restart) return location.replace(state.complete ? '/' : '/setup');
    render();
  } catch {
    if (!restarting) $('summary').textContent = 'ติดต่อโปรแกรมไม่ได้ ตรวจว่าหน้าต่างดำยังเปิดอยู่';
  }
  timer = setTimeout(refresh, state?.job || restarting ? 1000 : 4000);
}

$('all').addEventListener('click', () => post('install', { items: state.items.map(i => i.key) }));
$('stop').addEventListener('click', () => post('cancel'));
$('restart').addEventListener('click', async () => { restarting = await post('restart'); render(); });
$('enter').addEventListener('click', async () => { await post('seen'); location.href = '/'; });
refresh();
