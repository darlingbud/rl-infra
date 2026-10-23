// Dependency-free perspective rendering of the registered GLB schematic model.
// World link transforms drive independent root nodes; visual offsets stay local.
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
function rotate(q, v) {
  const u = q.slice(0, 3), uv = cross(u, v), uuv = cross(u, uv);
  return v.map((x, i) => x + 2 * (q[3] * uv[i] + uuv[i]));
}

export function parseGlb(buffer, asset) {
  const header = new DataView(buffer);
  if (header.getUint32(0, true) !== 0x46546c67 || header.getUint32(4, true) !== 2 || header.getUint32(8, true) !== buffer.byteLength) throw new Error('GLB 文件无效');
  const jsonLength = header.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength)));
  const binaryStart = 20 + jsonLength + 8;
  const data = accessor => {
    const a = doc.accessors[accessor], view = doc.bufferViews[a.bufferView];
    const start = binaryStart + (view.byteOffset || 0) + (a.byteOffset || 0);
    if (a.componentType === 5126) return new Float32Array(buffer, start, a.count * 3);
    if (a.componentType === 5123) return new Uint16Array(buffer, start, a.count);
    throw new Error('本地模型的 accessor 类型不受支持');
  };
  return asset.link_names.map(name => {
    const node = doc.nodes.find(n => n.name === asset.link_nodes[name]);
    if (!node) throw new Error(`模型缺少连杆 ${name}`);
    return node.children.flatMap(id => {
      const visual = doc.nodes[id];
      return doc.meshes[visual.mesh].primitives.map(primitive => {
        const vertices = data(primitive.attributes.POSITION), indices = data(primitive.indices);
        const scale = visual.scale || [1, 1, 1], offset = visual.translation || [0, 0, 0];
        const points = Array.from({length: vertices.length / 3}, (_, i) => scale.map((s, j) => vertices[i*3+j]*s+offset[j]));
        return {points, indices, color: doc.materials[primitive.material].pbrMetallicRoughness.baseColorFactor};
      });
    });
  });
}

export class RobotRenderer {
  constructor(canvas) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.model = null;
    this.yaw = -1.05; this.elevation = .38; this.distance = 1.45;
    this.target = [0, 0, .20]; this.drag = null;
    canvas.addEventListener('pointerdown', e => {this.drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove', e => {
      if (!this.drag) return;
      this.yaw += (e.clientX - this.drag[0]) * .008;
      this.elevation = Math.max(.08, Math.min(1.35, this.elevation + (e.clientY - this.drag[1]) * .006));
      this.drag = [e.clientX, e.clientY];
    });
    canvas.addEventListener('pointerup', () => {this.drag = null;});
    canvas.addEventListener('pointercancel', () => {this.drag = null;});
    canvas.addEventListener('wheel', e => {e.preventDefault(); this.distance = Math.max(.75, Math.min(4, this.distance*Math.exp(e.deltaY*.001)));}, {passive: false});
  }
  resetCamera() {this.yaw = -1.05; this.elevation = .38; this.distance = 1.45;}
  project(p) {
    const [x,y,z] = sub(p, this.target), cy = Math.cos(this.yaw), sy = Math.sin(this.yaw);
    const ce = Math.cos(this.elevation), se = Math.sin(this.elevation);
    const right = x*cy+y*sy, depth = -x*sy+y*cy;
    const vertical = z*ce-depth*se, toward = depth*ce+z*se;
    const factor = this.focal / Math.max(.1, this.distance-toward);
    return [this.width/2+right*factor, this.height*.52-vertical*factor, toward];
  }
  line(a, b, color, width=1) {
    const p=this.project(a), q=this.project(b), c=this.ctx;
    c.strokeStyle=color; c.lineWidth=width; c.beginPath(); c.moveTo(p[0],p[1]); c.lineTo(q[0],q[1]); c.stroke();
  }
  draw(pose, reference) {
    const c = this.ctx, rect = this.canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    this.width=rect.width; this.height=rect.height; this.focal=Math.min(rect.width, rect.height)*1.38;
    if (this.canvas.width !== Math.round(rect.width*dpr) || this.canvas.height !== Math.round(rect.height*dpr)) {
      this.canvas.width=Math.round(rect.width*dpr); this.canvas.height=Math.round(rect.height*dpr);
    }
    c.setTransform(dpr,0,0,dpr,0,0); c.clearRect(0,0,rect.width,rect.height);
    if (pose) {this.target[0] += (pose.positions[0][0]-this.target[0])*.06; this.target[1] += (pose.positions[0][1]-this.target[1])*.06;}
    const gridCenter=this.target.map(v => Math.round(v/.2)*.2);
    for (let i=-12;i<=12;i++) {
      const v=i*.1;
      this.line([gridCenter[0]-1.2,gridCenter[1]+v,0],[gridCenter[0]+1.2,gridCenter[1]+v,0], i%5===0?'#2b41484d':'#23383e44');
      this.line([gridCenter[0]+v,gridCenter[1]-1.2,0],[gridCenter[0]+v,gridCenter[1]+1.2,0], i%5===0?'#2b41484d':'#23383e44');
    }
    if (!this.model || !pose) return;
    const triangles=[];
    const collect=(state, ghost=false)=> {
      if (!state) return;
      this.model.forEach((visuals, link) => {
        for (const visual of visuals) {
          const points=visual.points.map(v=>add(rotate(state.quaternions[link],v),state.positions[link]));
          for (let i=0;i<visual.indices.length;i+=3) {
            const p=[points[visual.indices[i]],points[visual.indices[i+1]],points[visual.indices[i+2]]];
            const screen=p.map(v=>this.project(v));
            const normal=cross(sub(p[1],p[0]),sub(p[2],p[0])), norm=Math.hypot(...normal)||1;
            const light=.47+.53*Math.abs((normal[0]*-.3+normal[1]*-.4+normal[2]*.86)/norm);
            triangles.push({screen, depth:screen.reduce((s,v)=>s+v[2],0)/3, ghost, color:visual.color,light});
          }
        }
      });
    };
    collect(reference,true); collect(pose);
    triangles.sort((a,b)=>a.depth-b.depth);
    for (const tri of triangles) {
      c.beginPath(); tri.screen.forEach((v,i)=>i?c.lineTo(v[0],v[1]):c.moveTo(v[0],v[1])); c.closePath();
      if (tri.ghost) {c.strokeStyle='#79e4bd3b'; c.lineWidth=.65; c.stroke();}
      else {const rgb=tri.color.slice(0,3).map(v=>Math.round(v*tri.light*255)); c.fillStyle=`rgb(${rgb.join(',')})`; c.fill(); c.strokeStyle='#ffffff0b'; c.lineWidth=.4;c.stroke();}
    }
    c.font='9px ui-monospace,monospace';
    for (const [p,label,color] of [[[.18,0,0],'X','#c48775'],[[0,.18,0],'Y','#75b0a3'],[[0,0,.18],'Z','#7c9ec2']]) {
      this.line([0,0,0],p,color,1.5);const v=this.project(p);c.fillStyle=color;c.fillText(label,v[0]+4,v[1]-3);
    }
  }
}
