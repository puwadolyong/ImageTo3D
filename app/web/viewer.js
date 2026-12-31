// Small WebGL2 model viewer. No libraries, so the program works offline.

// a vertex follows up to four bones
const SKIN = `layout(location=4) in uvec4 joint; layout(location=5) in vec4 weight; uniform bool posed; uniform mat4 bones[56];
mat4 skin() { return posed ? bones[joint.x] * weight.x + bones[joint.y] * weight.y + bones[joint.z] * weight.z + bones[joint.w] * weight.w : mat4(1.0); }`;

const MESH_VS = `#version 300 es
layout(location=0) in vec3 pos; layout(location=1) in vec3 nrm; layout(location=2) in vec4 tan; layout(location=3) in vec2 uv;
SKIN
uniform mat4 viewProj; uniform vec3 centre; uniform float scale;
out vec3 vPos; out vec3 vNrm; out vec4 vTan; out vec2 vUv;
void main() { mat4 m = skin(); mat3 r = mat3(m); vPos = ((m * vec4(pos, 1.0)).xyz - centre) * scale; vNrm = r * nrm; vTan = vec4(r * tan.xyz, tan.w); vUv = uv; gl_Position = viewProj * vec4(vPos, 1.0); }`;

const MESH_FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec3 vNrm; in vec4 vTan; in vec2 vUv;
uniform sampler2D nmap; uniform bool useMap; uniform sampler2D cmap; uniform bool useColour; uniform sampler2D smap; uniform bool useShine; uniform vec2 look; uniform vec3 eye; uniform vec3 right; uniform vec3 up;
out vec4 colour;

// a photo studio around the camera, softer in rougher surfaces; d is in the axes of the camera
float lamp(vec3 d, vec3 at, float size, float soft) {
  float wide = size + soft;
  return (1.0 - smoothstep(size - soft, wide, acos(clamp(dot(d, normalize(at)), -1.0, 1.0)))) * size * size / (wide * wide);
}
vec3 studio(vec3 d, float rough) {
  float soft = 0.03 + rough * rough * 1.1;
  vec3 room = mix(vec3(0.07, 0.07, 0.08), vec3(0.50, 0.53, 0.57), smoothstep(-0.35 - rough, 0.35 + rough, d.y));
  return room + vec3(5.0, 4.8, 4.5) * lamp(d, vec3(-0.75, 0.75, 0.6), 0.34, soft) + vec3(3.4, 3.7, 4.1) * lamp(d, vec3(0.95, 0.35, -0.1), 0.30, soft)
    + vec3(1.5) * lamp(d, vec3(0.1, 1.0, -0.35), 0.36, soft);
}
void main() {
  vec3 n = vNrm;
  if (useMap) {
    vec3 m = texture(nmap, vUv).xyz * 2.0 - 1.0;
    n = m.x * vTan.xyz + m.y * cross(vNrm, vTan.xyz) * vTan.w + m.z * vNrm;
  }
  n = normalize(n);
  vec3 v = normalize(eye - vPos);
  vec3 key = normalize(v + right * -0.7 + up * 0.8), rim = normalize(-v * 0.5 + right * 0.9 + up * 0.5);
  float d = max(dot(n, key), 0.0), spec = pow(max(dot(n, normalize(key + v)), 0.0), 28.0);
  vec3 ambient = mix(vec3(0.10, 0.10, 0.11), vec3(0.27, 0.29, 0.31), n.y * 0.5 + 0.5);
  // the output curve below is undone here, so a fully lit surface shows the texture's own colour
  vec3 base = useColour ? pow(texture(cmap, vUv).rgb, vec3(1.5)) * 1.1 : vec3(0.74, 0.72, 0.68);
  vec3 c = base * (ambient + 0.82 * d) + (useColour ? 0.02 : 0.07) * spec + (useColour ? base * 0.35 : vec3(0.20, 0.23, 0.18)) * max(dot(n, rim), 0.0);
  if (useShine) {
    vec3 s = texture(smap, vUv).rgb;
    float rough = clamp(s.g * look.x, 0.05, 1.0), metal = s.b * look.y, facing = clamp(dot(n, v), 0.0, 1.0);
    vec4 r = rough * vec4(-1.0, -0.0275, -0.572, 0.022) + vec4(1.0, 0.0425, 1.04, -0.04);
    vec2 k = vec2(-1.04, 1.04) * (min(r.x * r.x, exp2(-9.28 * facing)) * r.x + r.y) + r.zw;
    vec3 d2 = reflect(-v, n), at = vec3(dot(d2, right), dot(d2, up), dot(d2, cross(right, up)));
    c = base * (1.0 - metal) * (ambient + 0.82 * d + 0.35 * max(dot(n, rim), 0.0)) + (mix(vec3(0.04), base, metal) * k.x + k.y) * studio(at, rough) * 1.25;
  }
  colour = vec4(pow(c, vec3(1.0 / 1.5)), 1.0);
}`;

const LINE_VS = `#version 300 es
layout(location=0) in vec3 pos; SKIN uniform mat4 viewProj; uniform vec3 centre; uniform float scale; uniform float pull; out vec2 ground;
void main() { vec3 p = ((skin() * vec4(pos, 1.0)).xyz - centre) * scale; ground = p.xz; gl_Position = viewProj * vec4(p, 1.0); gl_Position.z -= pull * gl_Position.w; }`;

const LINE_FS = `#version 300 es
precision highp float; in vec2 ground; uniform vec4 tint; uniform float fade; out vec4 colour;
void main() { colour = vec4(tint.rgb, tint.a * (fade > 0.0 ? clamp(1.0 - length(ground) / fade, 0.0, 1.0) : 1.0)); }`;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };
const multiply = (a, b) => {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
};

/** Read the container written by meshing.write_view. */
export function parseView(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
  const out = {};
  for (const [name, a] of Object.entries(head)) {
    out[name] = new (a.type === 'u32' ? Uint32Array : Float32Array)(buffer, 4 + size + a.offset, a.length);
  }
  return out;
}

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext('webgl2', { antialias: true });
    if (!gl) throw new Error('เบราว์เซอร์นี้แสดง 3D ไม่ได้ (ไม่มี WebGL2)');
    this.mesh = this.program(MESH_VS, MESH_FS);
    this.line = this.program(LINE_VS, LINE_FS);
    gl.vertexAttribI4ui(4, 0, 0, 0, 0); // bone numbers are whole numbers, also for a model without bones: otherwise nothing is drawn
    this.model = this.rig = null;
    this.placed = [];
    this.onRender = () => {};
    this.wire = false;
    this.detail = true;
    this.colour = this.shine = true;
    this.looks = [1, 1]; // shares of the roughness and of the metal of the material
    this.camera = { yaw: 35, pitch: 10, distance: 2.7, target: [0, 0, 0] };
    const grid = [];
    for (let i = -15; i <= 15; i++) grid.push(i / 5, 0, -3, i / 5, 0, 3, -3, 0, i / 5, 3, 0, i / 5);
    this.grid = { vao: this.vao([[0, new Float32Array(grid), 3]]), count: grid.length / 3 };
    this.still = matchMedia('(prefers-reduced-motion: reduce)');
    this.controls();
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  program(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, text.replace('SKIN', SKIN));
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
      const { name } = gl.getActiveUniform(p, i);
      at[name] = gl.getUniformLocation(p, name);
    }
    return { p, at };
  }

  vao(attributes, index) {
    const gl = this.gl, vao = gl.createVertexArray();
    vao.buffers = [];
    gl.bindVertexArray(vao);
    const upload = (target, data) => { const b = gl.createBuffer(); vao.buffers.push(b); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); };
    for (const [slot, data, size] of attributes) {
      if (!data) continue;
      upload(gl.ARRAY_BUFFER, data);
      gl.enableVertexAttribArray(slot);
      if (data instanceof Uint32Array) gl.vertexAttribIPointer(slot, size, gl.UNSIGNED_INT, 0, 0);
      else gl.vertexAttribPointer(slot, size, gl.FLOAT, false, 0, 0);
    }
    if (index) upload(gl.ELEMENT_ARRAY_BUFFER, index);
    gl.bindVertexArray(null);
    return vao;
  }

  clear() {
    const gl = this.gl;
    if (this.model) {
      for (const v of [this.model.faces, this.model.lines]) { v.buffers.forEach(b => gl.deleteBuffer(b)); gl.deleteVertexArray(v); }
      for (const t of [this.model.texture, this.model.colour, this.model.material]) if (t) gl.deleteTexture(t);
    }
    this.model = this.rig = null;
    this.draw();
  }

  texture(picture) {
    if (!picture) return null;
    const gl = this.gl, texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, picture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    return texture;
  }

  /** data: parsed view file; normalMap, colour and material (green roughness, blue metal): ImageBitmap or null; rig: Rig or null */
  show(data, normalMap, colour, material = null, rig = null) {
    this.clear();
    const gl = this.gl, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < data.pos.length; i++) { const k = i % 3, x = data.pos[i]; if (x < lo[k]) lo[k] = x; if (x > hi[k]) hi[k] = x; }
    const radius = Math.hypot(...sub(hi, lo)) / 2 || 1;
    const model = {
      centre: lo.map((x, i) => (x + hi[i]) / 2), scale: 1 / radius, floor: (lo[1] - hi[1]) / 2 / radius,
      faces: this.vao([[0, data.pos, 3], [1, data.nrm, 3], [2, data.tan, 4], [3, data.uv, 2], ...(rig ? [[4, rig.index, 4], [5, rig.weight, 4]] : [])], data.tri), faceCount: data.tri.length,
      lines: this.vao([[0, data.linePos, 3], ...(rig ? this.follow(data, rig) : [])], data.line), lineCount: data.line.length, texture: this.texture(normalMap), colour: this.texture(colour), material: this.texture(material),
    };
    this.model = model;
    this.rig = rig;
    this.draw();
  }

  /** Bones of the points of the wireframe, taken from the mesh point at the same place. */
  follow(data, rig) {
    const key = (a, i) => a[i * 3] + ',' + a[i * 3 + 1] + ',' + a[i * 3 + 2], at = new Map(), n = data.linePos.length / 3;
    for (let i = 0; i < data.pos.length / 3; i++) at.set(key(data.pos, i), i);
    const index = new Uint32Array(n * 4), weight = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      const from = at.get(key(data.linePos, i));
      if (from === undefined) continue;
      index.set(rig.index.subarray(from * 4, from * 4 + 4), i * 4);
      weight.set(rig.weight.subarray(from * 4, from * 4 + 4), i * 4);
    }
    return [[4, index, 4], [5, weight, 4]];
  }

  /** A place in the model on the canvas, in CSS pixels. */
  project(p) {
    const { centre, scale } = this.model, q = [...p.map((x, i) => (x - centre[i]) * scale), 1], m = this.viewProj;
    const [x, y, , w] = [0, 1, 2, 3].map(r => q.reduce((s, a, k) => s + a * m[k * 4 + r], 0));
    return [(x / w + 1) / 2 * this.canvas.clientWidth, (1 - y / w) / 2 * this.canvas.clientHeight];
  }

  /** What a move of dx, dy CSS pixels on the canvas is at a place in the model, in model units. */
  across(p, dx, dy) {
    const { centre, scale } = this.model, { back, right, up } = this.basis(), c = this.canvas, w = c.clientWidth, h = c.clientHeight, { target, distance } = this.camera;
    const depth = distance - dot(sub(p.map((x, i) => (x - centre[i]) * scale), target), back), k = depth * 2 / h / this.zoomed(w, h) / scale;
    return right.map((x, i) => (x * dx - up[i] * dy) * k);
  }

  /** Keep the model in frame in narrow windows too. */
  zoomed(w, h) { return 2.6 * Math.min(1, w / h); }

  look(yaw) {
    Object.assign(this.camera, { yaw, pitch: yaw === 35 ? 10 : 0, distance: 2.7, target: [0, 0, 0] });
    this.draw();
  }

  controls() {
    const c = this.canvas, pointers = new Map();
    const move = (dx, dy, pan) => {
      const cam = this.camera;
      if (pan) {
        const k = cam.distance / c.clientHeight * 0.75, { right, up } = this.basis();
        cam.target = cam.target.map((x, i) => x - right[i] * dx * k + up[i] * dy * k);
      } else {
        cam.yaw -= dx * 0.4;
        cam.pitch = Math.max(-85, Math.min(85, cam.pitch + dy * 0.4));
      }
      this.draw();
    };
    const zoom = f => { this.camera.distance = Math.max(0.5, Math.min(12, this.camera.distance * f)); this.draw(); };
    c.addEventListener('contextmenu', e => e.preventDefault());
    c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]); });
    for (const end of ['pointerup', 'pointercancel']) c.addEventListener(end, e => pointers.delete(e.pointerId));
    c.addEventListener('pointermove', e => {
      const last = pointers.get(e.pointerId);
      if (!last) return;
      const now = [e.clientX, e.clientY];
      if (pointers.size === 2) {
        const other = [...pointers].find(([id]) => id !== e.pointerId)[1], gap = p => Math.hypot(p[0] - other[0], p[1] - other[1]);
        zoom(gap(last) / Math.max(gap(now), 1));
      } else {
        move(now[0] - last[0], now[1] - last[1], e.shiftKey || (e.buttons & 6) > 0);
      }
      pointers.set(e.pointerId, now);
    });
    c.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.001)); }, { passive: false });
    c.addEventListener('keydown', e => {
      const step = { ArrowLeft: [30, 0], ArrowRight: [-30, 0], ArrowUp: [0, 30], ArrowDown: [0, -30] }[e.key];
      if (step) move(...step, e.shiftKey);
      else if (e.key === '+' || e.key === '=') zoom(0.9);
      else if (e.key === '-') zoom(1.1);
      else return;
      e.preventDefault();
    });
  }

  basis() {
    const { yaw, pitch } = this.camera, y = yaw * Math.PI / 180, p = pitch * Math.PI / 180;
    const back = [Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p)], right = unit(cross([0, 1, 0], back));
    return { back, right, up: cross(back, right) };
  }

  draw() {
    if (!this.frame) this.frame = requestAnimationFrame(() => { this.frame = 0; this.render(); });
  }

  render() {
    const gl = this.gl, c = this.canvas, ratio = Math.min(devicePixelRatio || 1, 2), w = Math.round(c.clientWidth * ratio), h = Math.round(c.clientHeight * ratio);
    if (!w || !h) return;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.078, 0.086, 0.094, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    const { back, right, up } = this.basis(), { target, distance } = this.camera, eye = target.map((x, i) => x + back[i] * distance);
    const view = new Float32Array([right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, -dot(right, eye), -dot(up, eye), -dot(back, eye), 1]);
    const f = this.zoomed(w, h), near = 0.05, far = 30;
    const viewProj = this.viewProj = multiply(new Float32Array([f * h / w, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0]), view);
    const m = this.model, rig = this.rig;
    let bones = null;
    if (rig) {
      this.placed = rig.place(performance.now() / 1000);
      if (rig.pose !== 'rest') bones = rig.matrices(this.placed);
    }
    if (m) {
      const { p, at } = this.mesh, map = this.detail && !!m.texture;
      gl.useProgram(p);
      gl.uniformMatrix4fv(at.viewProj, false, viewProj);
      gl.uniform3fv(at.centre, m.centre);
      gl.uniform1f(at.scale, m.scale);
      gl.uniform3fv(at.eye, eye);
      gl.uniform3fv(at.right, right);
      gl.uniform3fv(at.up, up);
      gl.uniform1i(at.posed, !!bones);
      if (bones) gl.uniformMatrix4fv(at['bones[0]'], false, bones);
      gl.uniform1i(at.useMap, map);
      gl.uniform1i(at.nmap, 0);
      gl.uniform1i(at.useColour, this.colour && !!m.colour);
      gl.uniform1i(at.cmap, 1);
      gl.uniform1i(at.useShine, this.shine && this.colour && !!m.material);
      gl.uniform1i(at.smap, 2);
      gl.uniform2fv(at.look, this.looks);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, m.material);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, m.colour);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, m.texture);
      gl.bindVertexArray(m.faces);
      gl.drawElements(gl.TRIANGLES, m.faceCount, gl.UNSIGNED_INT, 0);
    }
    const { p, at } = this.line;
    gl.useProgram(p);
    gl.uniformMatrix4fv(at.viewProj, false, viewProj);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    if (m && this.wire) {
      gl.uniform1i(at.posed, !!bones);
      if (bones) gl.uniformMatrix4fv(at['bones[0]'], false, bones);
      gl.uniform3fv(at.centre, m.centre);
      gl.uniform1f(at.scale, m.scale);
      gl.uniform1f(at.pull, 0.0006);
      gl.uniform1f(at.fade, 0);
      gl.uniform4f(at.tint, 0.05, 0.07, 0.06, 0.6);
      gl.bindVertexArray(m.lines);
      gl.drawElements(gl.LINES, m.lineCount, gl.UNSIGNED_INT, 0);
    }
    gl.uniform1i(at.posed, false);
    gl.uniform3f(at.centre, 0, m ? -m.floor : 0.6, 0);
    gl.uniform1f(at.scale, 1);
    gl.uniform1f(at.pull, 0);
    gl.uniform1f(at.fade, 2.4);
    gl.uniform4f(at.tint, 0.62, 0.66, 0.65, 0.3);
    gl.bindVertexArray(this.grid.vao);
    gl.drawArrays(gl.LINES, 0, this.grid.count);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
    this.onRender();
    if (rig?.moving && !this.still.matches) this.draw();
  }
}
