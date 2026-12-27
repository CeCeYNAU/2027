"use strict";
const el = id => document.getElementById(id);
const info = JSON.parse(el("payload").textContent);
const canvas = el("mesh");
const gl = canvas.getContext("webgl2", {antialias: true, alpha: true, preserveDrawingBuffer: true});
const statusOf = (message, error = false) => {
  el("status").textContent = message;
  el("status").dataset.error = String(error);
};
const fail = e => statusOf("无法显示模型。" + e.message, true);
const assert = (condition, message) => { if (!condition) throw new Error(message); };
let shader, mesh, active = 0, x = 0, y = 0, zoom = 1, white = false, down = null;
let library = null;
function libraryNote() {
  if (library) return "已连接 " + library.size + " 件标本，按需在本机读取和校验。";
  if (location.protocol !== "file:") return "本机标本库共 " + Object.keys(info.catalog).length + " 件。";
  if (el("open-library").hidden) return "可拖入单个 GLB。在 VS Code 运行任务 04 可搜索本机标本库。";
  return "查看整库请选择 artifacts 下的 models3d 文件夹。文件只在本机读取。";
}
function compile(type, id) {
  const source = gl.createShader(type);
  gl.shaderSource(source, el(id).textContent);
  gl.compileShader(source);
  assert(gl.getShaderParameter(source, gl.COMPILE_STATUS), gl.getShaderInfoLog(source));
  gl.attachShader(shader, source);
  gl.deleteShader(source);
}
function draw() {
  if (!mesh) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w; canvas.height = h;
  }
  const s = zoom * Math.min(w,h) * 1.52 / mesh.span;
  gl.viewport(0, 0, w, h);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.bindVertexArray(mesh.vao);
  gl.bindTexture(gl.TEXTURE_2D, mesh.texture);
  const loc = name => gl.getUniformLocation(shader, name);
  gl.uniform3fv(loc("center"), mesh.center);
  gl.uniform3f(loc("camera"), x, y, 1 / mesh.span);
  gl.uniform2f(loc("fit"), s/w, s/h);
  gl.uniform4fv(loc("textureTransform"), mesh.map);
  gl.uniform1i(loc("white"), Number(white));
  gl.drawElements(gl.TRIANGLES, mesh.indices.count, mesh.indices.componentType, mesh.position);
}
function reset() { x = -.27; y = .15; zoom = 1; draw(); }
function adjust(factor) { zoom = Math.max(.2, Math.min(10, zoom * factor)); draw(); }
function dispose() {
  if (!mesh) return;
  gl.deleteVertexArray(mesh.vao);
  gl.deleteBuffer(mesh.vertices);
  gl.deleteBuffer(mesh.faces);
  gl.deleteTexture(mesh.texture);
  mesh = null;
}
async function render(raw, id, serial) {
  const data = new DataView(raw);
  const num = offset => data.getUint32(offset, true);
  assert(num(0) === 0x46546c67 && num(4) === 2 && num(8) === raw.byteLength, "请使用 GLB 2.0。");
  const n = num(12);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(raw,20,n)));
  const offset = 28 + n;
  assert(num(offset - 4) === 0x004e4942 && doc.meshes.length === 1 &&
    doc.meshes[0].primitives.length === 1 && !doc.buffers[0].uri, "请选择标本库中的单一内嵌网格。");
  const prim = doc.meshes[0].primitives[0];
  const vertex = doc.accessors[prim.attributes.POSITION];
  const idx = doc.accessors[prim.indices];
  const attr = ["POSITION", "NORMAL", "TEXCOORD_0"].map(key => doc.accessors[prim.attributes[key]]);
  assert(attr.every((a,i) => (!a && i === 1) || (a && a.componentType === gl.FLOAT && a.bufferView === vertex.bufferView)) &&
    [gl.UNSIGNED_SHORT,gl.UNSIGNED_INT].includes(idx.componentType), "网格的顶点布局与数据集不同。");
  const view = index => doc.bufferViews[index];
  const bytes = index => new Uint8Array(raw, offset + (view(index).byteOffset || 0), view(index).byteLength);
  const mat = doc.materials[prim.material].pbrMetallicRoughness.baseColorTexture;
  const transform = mat.extensions?.KHR_texture_transform || {};
  const tex = doc.images[doc.textures[mat.index].source];
  const stream = bytes(tex.bufferView);
  const bmp = await createImageBitmap(new Blob([stream], {type: stream[0] === 255 ? "image/jpeg" : "image/png"}));
  if (active !== serial) { bmp.close(); return; }
  dispose();
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const upload = (target, block) => {
    const b = gl.createBuffer();
    gl.bindBuffer(target,b);
    gl.bufferData(target,bytes(block),gl.STATIC_DRAW);
    return b;
  };
  const vertices = upload(gl.ARRAY_BUFFER, vertex.bufferView);
  attr.forEach((a, i) => {
    if (!a) {
      gl.disableVertexAttribArray(i);
      gl.vertexAttrib3f(i,0,0,0);
      return;
    }
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, i === 2 ? 2 : 3, gl.FLOAT, false, view(a.bufferView).byteStride||0,a.byteOffset||0);
  });
  const faces = upload(gl.ELEMENT_ARRAY_BUFFER,idx.bufferView);
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bmp);
  bmp.close();
  gl.generateMipmap(gl.TEXTURE_2D);
  mesh = {vertices, faces, texture, vao, indices:idx, position:idx.byteOffset || 0,
    map:[...(transform.offset || [0,0]), ...(transform.scale || [1,1])],
    center:vertex.max.map((v,i) => (v+vertex.min[i])/2),
    span:Math.max(...vertex.max.map((v,i) => v-vertex.min[i]))};
  reset();
  assert(gl.getError() === gl.NO_ERROR, "显卡绘制失败。");
  const item = info.catalog[id];
  const names = item ? item.name_cn.split("、") : [];
  el("name").textContent = (names[0] || (item ? "未定名标本" : "本地模型"));
  el("other").textContent = names.slice(1).join(" · ");
  el("latin").textContent = item?.scientific || "";
  el("identity").textContent = item ? "标本编号  " + id : "本地三维文件";
  el("tag").textContent = item ? "馆藏编号   /   " + id.padStart(3, "0") : "本地文件";
  el("vertices").textContent = vertex.count.toLocaleString("zh-CN");
  el("triangles").textContent = (idx.count / 3).toLocaleString("zh-CN");
  el("photos").textContent = item ? item.n_photos + " 张" : "—";
  statusOf(item?.duplicate_of ? "与 " + item.duplicate_of + " 号标本共用相同模型。" : libraryNote());
  canvas.dataset.ready = id || "local";
}
async function load(id, file) {
  const serial = ++active;
  statusOf("正在读取标本…");
  try {
    let raw;
    if (id && library) file = library.get(id);
    if (file) {
      assert(file.size < 100 * 1024 * 1024, "请选择小于 100 MiB 的 GLB 文件。");
      raw = await file.arrayBuffer();
      if (id) {
        const digest = await crypto.subtle.digest("SHA-256", raw);
        const hash = Array.from(new Uint8Array(digest), v => v.toString(16).padStart(2, "0")).join("");
        assert(hash === info.catalog[id].sha256, "文件与标本清单不一致，请选择修正后的 models3d 目录。");
      }
    } else if (id === info.sample) {
      raw = Uint8Array.from(atob(info.glb), c => c.charCodeAt(0)).buffer;
    } else {
      assert(location.protocol === "http:", "请先选择离线标本库。");
      const response = await fetch("/model/" + id);
      assert(response.ok, "该标本不在离线目录中。");
      raw = await response.arrayBuffer();
    }
    if (active === serial) await render(raw, id, serial);
  } catch (e) {
    if (active === serial) {
      el("list").value = "";
      fail(e);
    }
  }
}
function openLibrary(files) {
  const matched = new Map();
  for (const file of files) {
    const path = file.webkitRelativePath.split("/").slice(1).join("/");
    const id = path.split("/")[0];
    if (info.catalog[id]?.relative === path) matched.set(id, file);
  }
  if (!matched.size) {
    statusOf("未找到对应标本。请选择包含数字编号子目录的 models3d 文件夹。", true);
    return;
  }
  library = matched;
  el("browse").hidden = false;
  el("filter").value = "";
  filters();
  const id = library.has(info.sample) ? info.sample : el("list").options[1].value;
  el("list").value = id;
  load(id);
}
function filters() {
  const search = el("filter").value.trim().toLowerCase();
  const list = el("list");
  list.replaceChildren();
  for (const [id, item] of Object.entries(info.catalog)) {
    if (library && !library.has(id)) continue;
    const title = id + " · " + (item.name_cn.split("、")[0] || item.scientific || "未定名");
    if ((id+" "+item.name_cn+" "+item.scientific).toLowerCase().includes(search)) {
      list.add(new Option(title,id));
    }
  }
  const any = list.length > 0;
  list.add(new Option(any ? "选择标本（"+list.length+"）" : "未找到标本",""),0);
  list.selectedIndex = 0;
}
function init() {
  assert(gl, "请使用支持 WebGL 2 的浏览器并启用图形加速。");
  shader = gl.createProgram();
  compile(gl.VERTEX_SHADER,"vs");
  compile(gl.FRAGMENT_SHADER,"fs");
  gl.linkProgram(shader);
  assert(gl.getProgramParameter(shader,gl.LINK_STATUS),gl.getProgramInfoLog(shader));
  gl.useProgram(shader);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0,0,0,0);
  canvas.onpointerdown = e => { down = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove = e => {
    if (!down) return;
    x += (e.clientX-down[0])*.008;
    y += (e.clientY-down[1])*.008;
    down = [e.clientX,e.clientY]; draw();
  };
  canvas.onlostpointercapture = () => { down = null; };
  canvas.onwheel = e => { e.preventDefault(); adjust(Math.exp(-e.deltaY*.001)); };
  canvas.onkeydown = e => {
    if (!e.key.startsWith("Arrow")) return;
    e.preventDefault();
    x += e.key === "ArrowRight" ? .15 : e.key === "ArrowLeft" ? -.15 : 0;
    y += e.key === "ArrowDown" ? .15 : e.key === "ArrowUp" ? -.15 : 0;
    draw();
  };
  canvas.ondragover = e => e.preventDefault();
  canvas.ondrop = e => { e.preventDefault(); if (e.dataTransfer.files.length) load("", e.dataTransfer.files[0]); };
  el("more").onclick = () => adjust(1.2);
  el("less").onclick = () => adjust(1/1.2);
  el("reset").onclick = reset;
  el("show").onclick = e => {
    white = !white;
    e.target.textContent = white ? "查看纹理" : "查看白模";
    e.target.setAttribute("aria-pressed", String(white));
    draw();
  };
  el("filter").oninput = filters;
  el("list").onchange = e => { if (e.target.value) load(e.target.value); };
  if (location.protocol === "http:") {
    el("browse").hidden = false;
    filters();
    el("list").value = info.sample;
  } else if ("webkitdirectory" in el("library") && window.crypto?.subtle) {
    el("open-library").hidden = false;
    el("open-library").onclick = () => el("library").click();
    el("library").onchange = e => {
      if (e.target.files.length) openLibrary(e.target.files);
      e.target.value = "";
    };
  }
  el("local").onchange = e => { if (e.target.files.length) load("", e.target.files[0]); };
  window.addEventListener("resize", draw);
  load(info.sample);
}
try { init(); } catch (e) { fail(e); }
