// Bones over the model: test poses, and moving the joints by hand.

const X = 0, Y = 1, Z = 2;
const mul = (a, b) => { const o = Array(9).fill(0); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) o[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c]; return o; };
const apply = (m, v) => [0, 3, 6].map(r => m[r] * v[0] + m[r + 1] * v[1] + m[r + 2] * v[2]);
const add = (a, b) => a.map((x, i) => x + b[i]), minus = (a, b) => a.map((x, i) => x - b[i]);
const ONE = [1, 0, 0, 0, 1, 0, 0, 0, 1];
function turn(axis, degrees) {
  const a = degrees * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), [u, v] = [(axis + 1) % 3, (axis + 2) % 3], m = [...ONE];
  m[u * 3 + u] = m[v * 3 + v] = c; m[u * 3 + v] = -s; m[v * 3 + u] = s;
  return m;
}
/** The smallest turn that takes direction a to the x axis (sign: which end). */
function toSide(a, sign) {
  const l = Math.hypot(...a) || 1, [x, y, z] = a.map(q => q / l * sign), k = 1 / (1 + Math.max(x, -.999));
  return [x, y, z, -y, 1 - y * y * k, -y * z * k, -z, -y * z * k, 1 - z * z * k];
}

const FINGERS = ['Index', 'Middle', 'Ring', 'Little'];
const fist = (side, a) => Object.fromEntries(FINGERS.flatMap(f => ['Proximal', 'Intermediate', 'Distal'].map(p => [side + f + p, [[Z, side === 'Left' ? -a : a]]])));
// Turns are counted from the T-pose, in the axes of the figure: x to its left, y up, z to the front. p: seconds.
const POSES = {
  t: () => ({}),
  walk: p => {
    const w = Math.sin(p * 5), up = q => Math.max(0, Math.cos(p * 5 + q));
    return {
      Hips: [[Y, w * 5]], Chest: [[Y, -w * 9]],
      LeftUpperLeg: [[X, -w * 30 - 4]], RightUpperLeg: [[X, w * 30 - 4]], LeftLowerLeg: [[X, 8 + 45 * up(0)]], RightLowerLeg: [[X, 8 + 45 * up(Math.PI)]],
      LeftUpperArm: [[X, w * 30], [Z, -72]], RightUpperArm: [[X, -w * 30], [Z, 72]], LeftLowerArm: [[Y, -25 + w * 12]], RightLowerArm: [[Y, 25 + w * 12]],
    };
  },
  squat: () => ({
    Spine: [[X, 22]], Head: [[X, -15]], LeftUpperLeg: [[Y, 18], [X, -92]], RightUpperLeg: [[Y, -18], [X, -92]], LeftLowerLeg: [[X, 105]], RightLowerLeg: [[X, 105]],
    LeftFoot: [[X, -30]], RightFoot: [[X, -30]], LeftUpperArm: [[Y, -80]], RightUpperArm: [[Y, 80]],
  }),
  wave: p => ({
    Head: [[Z, 6]], LeftShoulder: [[Z, 12]], LeftUpperArm: [[Z, 28]], LeftLowerArm: [[Z, 62 + 16 * Math.sin(p * 7)]],
    RightUpperArm: [[Z, 68]], RightLowerArm: [[Y, 70]], ...fist('Right', 50),
  }),
};
const MOVING = ['walk', 'wave'];

export class Rig {
  constructor(data, skin) {
    Object.assign(this, data, skin);  // bones, parents, joints, index, weight
    this.pose = 'rest';
    this.rest = structuredClone(data.joints);
  }

  /** Position and turn of every bone at a time in seconds: [[turn, position]]. */
  place(seconds) {
    const { bones, parents, joints } = this, resting = this.pose === 'rest', wanted = resting ? {} : POSES[this.pose](seconds), bend = [], out = [];
    const align = {};  // from the pose the model was made in to the T-pose
    if (!resting) for (const [side, sign] of [['Left', 1], ['Right', -1]]) {
      align[side + 'UpperArm'] = toSide(minus(joints[side + 'LowerArm'], joints[side + 'UpperArm']), sign);
      align[side + 'LowerArm'] = toSide(minus(joints[side + 'Hand'], joints[side + 'LowerArm']), sign);
    }
    bones.forEach((name, i) => {
      const parent = parents[i], own = (wanted[name] || []).reduce((m, [axis, angle]) => mul(m, turn(axis, angle)), ONE);
      bend[i] = parent < 0 ? own : mul(bend[parent], own);
      const hand = /^(Left|Right)(Hand|Thumb|Index|Middle|Ring|Little)/.exec(name);
      const m = mul(bend[i], align[hand ? hand[1] + 'LowerArm' : name] || ONE);
      out[i] = [m, parent < 0 ? joints[name] : add(out[parent][1], apply(out[parent][0], minus(joints[name], joints[bones[parent]])))];
    });
    // keep the lower foot on the floor
    const feet = bones.map((n, i) => [n, i]).filter(([n]) => /(Foot|Toes)$/.test(n)), low = Math.min(...feet.map(([n]) => joints[n][1])), now = Math.min(...feet.map(([, i]) => out[i][1][1]));
    return out.map(([m, p]) => [m, add(p, [0, low - now, 0])]);
  }

  /** The matrices for the shader, one after another and stored by columns. */
  matrices(placed) {
    const out = new Float32Array(placed.length * 16);
    placed.forEach(([m, p], i) => {
      const t = minus(p, apply(m, this.joints[this.bones[i]]));
      out.set([m[0], m[3], m[6], 0, m[1], m[4], m[7], 0, m[2], m[5], m[8], 0, ...t, 1], i * 16);
    });
    return out;
  }

  get moving() { return MOVING.includes(this.pose); }

  move(name, by, both) {
    const shift = (n, d) => { this.joints[n] = add(this.joints[n], d); if (n.endsWith('Hand') && this.joints[n + 'End']) this.joints[n + 'End'] = add(this.joints[n + 'End'], d); };
    shift(name, by);
    const other = name.startsWith('Left') ? 'Right' + name.slice(4) : name.startsWith('Right') ? 'Left' + name.slice(5) : null;
    if (both && other && this.joints[other]) shift(other, [-by[0], by[1], by[2]]);
  }

  /** Joints that are no longer where they were loaded. */
  get moved() { return Object.fromEntries(Object.entries(this.joints).filter(([n, p]) => p.some((x, i) => x !== this.rest[n][i]))); }
  undo() { this.joints = structuredClone(this.rest); }
}

const LABEL = { Hips: 'สะโพก', Spine: 'เอว', Chest: 'อก', Neck: 'คอ', Head: 'หัว', Shoulder: 'ไหปลาร้า', UpperArm: 'ไหล่', LowerArm: 'ศอก', Hand: 'ข้อมือ', UpperLeg: 'ต้นขา', LowerLeg: 'เข่า', Foot: 'ข้อเท้า', Toes: 'ปลายเท้า', Thumb: 'นิ้วโป้ง', Index: 'นิ้วชี้', Middle: 'นิ้วกลาง', Ring: 'นิ้วนาง', Little: 'นิ้วก้อย' };
export function label(bone) {
  const [, side, part] = /^(Left|Right)?(.*?)(Proximal|Intermediate|Distal)?$/.exec(bone);
  return LABEL[part] + ({ Proximal: ' ข้อ 1', Intermediate: ' ข้อ 2', Distal: ' ข้อ 3' }[/(Proximal|Intermediate|Distal)$/.exec(bone)?.[0]] || '') + ({ Left: 'ซ้าย', Right: 'ขวา' }[side] || '');
}

const NS = 'http://www.w3.org/2000/svg';

/** Bones drawn over the canvas; in edit mode the joints can be dragged. */
export class Bones {
  constructor(svg, viewer) {
    Object.assign(this, { svg, viewer, shown: true, editing: false, both: true, onMove: () => {} });
    viewer.onRender = () => this.draw();
  }

  build(rig) {
    this.rig = rig;
    this.lines = rig.bones.map(() => document.createElementNS(NS, 'line'));
    this.dots = rig.bones.map((name, i) => {
      const dot = document.createElementNS(NS, 'circle'), title = document.createElementNS(NS, 'title');
      title.textContent = label(name);
      dot.append(title);
      dot.setAttribute('r', /Proximal|Intermediate|Distal/.test(name) ? 3.5 : 6);
      dot.setAttribute('aria-label', label(name));
      dot.setAttribute('role', 'button');
      const drag = e => {
        const from = this.last;
        this.last = [e.clientX, e.clientY];
        this.shift(i, this.last[0] - from[0], this.last[1] - from[1]);
      };
      dot.addEventListener('pointerdown', e => { if (e.button) return; e.preventDefault(); dot.focus(); this.last = [e.clientX, e.clientY]; dot.setPointerCapture(e.pointerId); dot.addEventListener('pointermove', drag); });
      for (const end of ['pointerup', 'pointercancel']) dot.addEventListener(end, () => dot.removeEventListener('pointermove', drag));
      dot.addEventListener('keydown', e => {
        const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
        if (step) { e.preventDefault(); this.shift(i, ...step.map(x => x * (e.shiftKey ? 10 : 2))); }
      });
      return dot;
    });
    this.svg.replaceChildren(...this.lines, ...this.dots);
  }

  shift(i, dx, dy) {
    this.rig.move(this.rig.bones[i], this.viewer.across(this.rig.joints[this.rig.bones[i]], dx, dy), this.both);
    this.viewer.draw();
    this.onMove();
  }

  draw() {
    const { rig, placed } = this.viewer, on = !!rig && (this.shown || this.editing);
    this.svg.toggleAttribute('hidden', !on);
    this.svg.classList.toggle('editing', this.editing);
    if (!on) return;
    if (this.rig !== rig) this.build(rig);
    const at = placed.map(([, p]) => this.viewer.project(p));
    rig.bones.forEach((_, i) => {
      const parent = rig.parents[i];
      if (parent >= 0) for (const [k, v] of [['x1', at[parent][0]], ['y1', at[parent][1]], ['x2', at[i][0]], ['y2', at[i][1]]]) this.lines[i].setAttribute(k, v);
      this.dots[i].setAttribute('cx', at[i][0]);
      this.dots[i].setAttribute('cy', at[i][1]);
      if (this.editing) this.dots[i].setAttribute('tabindex', 0); else this.dots[i].removeAttribute('tabindex');
    });
  }
}
