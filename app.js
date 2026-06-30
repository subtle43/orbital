'use strict';
/* =========================================================================
   ORBITAL — a 3D space launch simulator with real Newtonian physics.

   Model: restricted three-body problem in full 3D. Earth is fixed at the
   origin; the Moon travels its real circular orbit in the ecliptic (z=0)
   plane. The spacecraft moves in genuine 3D space and feels gravity from
   BOTH bodies at once, so inclined orbits, plane changes, lunar capture,
   free-returns and slingshots all emerge from the integration.

   Integrator : 4th-order Runge-Kutta with adaptive sub-stepping.
   Propulsion : thrust + mass flow give the Tsiolkovsky rocket equation.
   Atmosphere : exponential density model -> real aerodynamic drag on Earth.
   Rendering  : Three.js / WebGL (real lit spheres, 6-DOF attitude, camera
                that orbits the ship).
   ========================================================================= */

// ----------------------------- Constants (SI) ----------------------------
const G   = 6.674e-11;
const G0  = 9.80665;

const EARTH = { name:'Earth', mass:5.972e24, radius:6.371e6 };
const MOON  = { name:'Moon',  mass:7.342e22, radius:1.737e6 };
const MU_E  = G * EARTH.mass;
const MU_M  = G * MOON.mass;

const MOON_DIST   = 3.844e8;
const MOON_PERIOD = 27.321661 * 86400;
const MOON_OMEGA  = 2 * Math.PI / MOON_PERIOD;
const MOON_SOI    = MOON_DIST * Math.pow(MOON.mass / EARTH.mass, 0.4);

const ATM_RHO0 = 1.225;
const ATM_H    = 8500;
const ATM_TOP  = 140000;
const SHIP_CDA = 4.0;

const TURN_RATE = 1.0;            // rad/s, attitude slew rate
const WARPS = [1, 2, 5, 10, 50, 100, 1000, 10000, 100000];

const SCALE = 1e-6;               // metres -> scene units (1 unit = 1000 km)

// ------------------------------ Vehicle ----------------------------------
const PAYLOAD_MASS = 4000;
// Stages bottom -> top. ~16 km/s total delta-v: comfortably covers the full
// pad -> LEO -> trans-lunar injection -> lunar-orbit insertion mission (~13.3
// km/s) with ~2.7 km/s to spare. Kerolox booster (Isp 300) + hydrolox upper
// stages (Isp 400/440), the way real Moon rockets are built.
function makeStages(){
  return [
    { name:'Booster',  dry:20000, fuelMax:400000, thrust:9.5e6, isp:300 },
    { name:'2nd Stage',dry:6000,  fuelMax:130000, thrust:2.0e6, isp:400 },
    { name:'TLI Stage',dry:4000,  fuelMax:50000,  thrust:3.4e5, isp:440 },
  ];
}

// ------------------------------ State ------------------------------------
let STAGES = makeStages();
const S = {
  t:0, moonAngle0:0, paused:false, menuOpen:true, warpIdx:0, frame:0,
  orbit:null, pred:null, trail:[],
  cam:{ az:0.9, el:0.5, dist:6e5, follow:true, target:[0,0,0] },
  ship:{
    pos:[0,0,0], vel:[0,0,0],
    fwd:[1,0,0], up:[0,0,1],          // attitude basis (fwd = thrust/nose)
    throttle:0, cur:0, fuel:[], hold:'off',
    landed:false, landedBody:'', crashed:false,
  },
  keys:{ thrUp:false, thrDown:false, pitch:0, yaw:0, roll:0 },
};

// --------------------------- Vector maths (3D) ---------------------------
const len   = v => Math.hypot(v[0],v[1],v[2]);
const add   = (a,b)=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
const sub   = (a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const scl   = (a,s)=>[a[0]*s,a[1]*s,a[2]*s];
const dot   = (a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a,b)=>[a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dist  = (a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
const clamp = (x,a,b)=> x<a?a : x>b?b : x;
function norm(v){ const l=len(v); return l>1e-12 ? [v[0]/l,v[1]/l,v[2]/l] : [0,0,0]; }
// Rodrigues rotation of v about unit axis k by angle a
function rot(v,k,a){
  const c=Math.cos(a), s=Math.sin(a), d=dot(k,v);
  const cx=cross(k,v);
  return [
    v[0]*c + cx[0]*s + k[0]*d*(1-c),
    v[1]*c + cx[1]*s + k[1]*d*(1-c),
    v[2]*c + cx[2]*s + k[2]*d*(1-c),
  ];
}

// ----------------------------- Physics core ------------------------------
function moonState(t){
  const th = S.moonAngle0 + MOON_OMEGA*t;
  const c=Math.cos(th), s=Math.sin(th);
  return {
    pos:[MOON_DIST*c, MOON_DIST*s, 0],
    vel:[-MOON_DIST*MOON_OMEGA*s, MOON_DIST*MOON_OMEGA*c, 0],
    angle:th,
  };
}

function gravAccel(pos, t){
  const rE=len(pos), rE3=rE*rE*rE;
  let ax=-MU_E*pos[0]/rE3, ay=-MU_E*pos[1]/rE3, az=-MU_E*pos[2]/rE3;
  const m=moonState(t);
  const dx=pos[0]-m.pos[0], dy=pos[1]-m.pos[1], dz=pos[2]-m.pos[2];
  const rM=Math.hypot(dx,dy,dz), rM3=rM*rM*rM;
  ax+=-MU_M*dx/rM3; ay+=-MU_M*dy/rM3; az+=-MU_M*dz/rM3;
  return [ax,ay,az];
}

function dragAccel(pos, vel, mass){
  const h=len(pos)-EARTH.radius;
  if(h<0 || h>ATM_TOP) return [0,0,0];
  const rho=ATM_RHO0*Math.exp(-h/ATM_H);
  const sp=len(vel); if(sp<1e-6) return [0,0,0];
  const a=0.5*rho*sp*sp*SHIP_CDA/mass;
  return [-a*vel[0]/sp, -a*vel[1]/sp, -a*vel[2]/sp];
}

// derivative of [x,y,z, vx,vy,vz]
function deriv(y, t, ctx){
  const pos=[y[0],y[1],y[2]], vel=[y[3],y[4],y[5]];
  const a=gravAccel(pos,t);
  if(ctx.thrust){ a[0]+=ctx.thrust[0]; a[1]+=ctx.thrust[1]; a[2]+=ctx.thrust[2]; }
  if(ctx.drag){ const d=dragAccel(pos,vel,ctx.mass); a[0]+=d[0]; a[1]+=d[1]; a[2]+=d[2]; }
  return [vel[0],vel[1],vel[2], a[0],a[1],a[2]];
}

function rk4(y, t, dt, ctx){
  const ax=(p,k,h)=>[p[0]+k[0]*h,p[1]+k[1]*h,p[2]+k[2]*h,p[3]+k[3]*h,p[4]+k[4]*h,p[5]+k[5]*h];
  const k1=deriv(y,t,ctx);
  const k2=deriv(ax(y,k1,dt/2),t+dt/2,ctx);
  const k3=deriv(ax(y,k2,dt/2),t+dt/2,ctx);
  const k4=deriv(ax(y,k3,dt),t+dt,ctx);
  const o=new Array(6);
  for(let i=0;i<6;i++) o[i]=y[i]+dt/6*(k1[i]+2*k2[i]+2*k3[i]+k4[i]);
  return o;
}

// --------------------------- Vehicle helpers -----------------------------
function shipMass(){
  let m=PAYLOAD_MASS;
  for(let i=S.ship.cur;i<STAGES.length;i++) m+=STAGES[i].dry + S.ship.fuel[i];
  return m;
}
function curStage(){ return S.ship.cur<STAGES.length ? STAGES[S.ship.cur] : null; }
function burnRate(stg){ return stg.thrust/(stg.isp*G0); }

// ------------------------- Orbital elements (3D) -------------------------
function currentOrbit(){
  const st=S.ship, m=moonState(S.t);
  const inMoon = dist(st.pos,m.pos) < MOON_SOI;
  const body=inMoon?MOON:EARTH, bpos=inMoon?m.pos:[0,0,0], bvel=inMoon?m.vel:[0,0,0];
  const mu=inMoon?MU_M:MU_E, br=body.radius;

  const r_=sub(st.pos,bpos), v_=sub(st.vel,bvel);
  const r=len(r_), v=len(v_);
  const energy=v*v/2 - mu/r;
  const a=-mu/(2*energy);
  const h_=cross(r_,v_), h=len(h_);
  const evec=scl(sub(scl(r_,(v*v-mu/r)), scl(v_,dot(r_,v_))), 1/mu);
  const e=len(evec);
  const inc=h>1e-9 ? Math.acos(clamp(h_[2]/h,-1,1)) : 0;
  const bound=energy<0;
  const ra=a*(1+e), rp=a*(1-e);
  const period=bound?2*Math.PI*Math.sqrt(a*a*a/mu):Infinity;
  const rhat=norm(r_);
  const vradial=dot(v_,rhat);

  let tApo=Infinity;
  if(bound && e<1){
    const cosNu=clamp((a*(1-e*e)/r-1)/(e||1e-9),-1,1);
    let nu=Math.acos(cosNu);
    if(vradial<0) nu=2*Math.PI-nu;
    const E=2*Math.atan2(Math.sqrt(1-e)*Math.sin(nu/2), Math.sqrt(1+e)*Math.cos(nu/2));
    let M=E-e*Math.sin(E); if(M<0) M+=2*Math.PI;
    let dM=Math.PI-M; if(dM<0) dM+=2*Math.PI;
    tApo=dM/(2*Math.PI)*period;
  }

  return { body,bpos,bvel,mu,br, r_,v_,r,v, energy,a,e,bound,ra,rp,
           apoAlt:ra-br, periAlt:rp-br, period, alt:r-br, vradial, tApo, inc,
           prograde:norm(v_), normal:norm(h_), radial:rhat, moon:m };
}

// --------------------------- Attitude (6-DOF) ----------------------------
function orthonormalize(){
  const st=S.ship;
  st.fwd=norm(st.fwd);
  st.up=norm(sub(st.up, scl(st.fwd, dot(st.fwd,st.up))));
  if(len(st.up)<1e-6) st.up = Math.abs(st.fwd[2])<0.9 ? norm(cross(st.fwd,[0,0,1])) : norm(cross(st.fwd,[1,0,0]));
}
function desiredDir(mode){
  const o=S.orbit; if(!o) return null;
  switch(mode){
    case 'prograde':  return o.prograde;
    case 'retrograde':return scl(o.prograde,-1);
    case 'radialout': return o.radial;
    case 'radialin':  return scl(o.radial,-1);
    case 'normal':    return o.normal;
    case 'antinormal':return scl(o.normal,-1);
    case 'target':    return norm(sub(o.moon.pos, S.ship.pos));
    default:          return null;
  }
}
function updateAttitude(dt){
  const st=S.ship, K=S.keys;
  if(K.pitch||K.yaw||K.roll){
    const right=norm(cross(st.fwd,st.up));
    if(K.pitch){ const a=K.pitch*TURN_RATE*dt; st.fwd=rot(st.fwd,right,a); st.up=rot(st.up,right,a); }
    if(K.yaw){   const a=K.yaw*TURN_RATE*dt;   st.fwd=rot(st.fwd,st.up,a); }
    if(K.roll){  const a=K.roll*TURN_RATE*dt;  st.up=rot(st.up,st.fwd,a); }
    orthonormalize();
    st.hold='off';
    return;
  }
  if(st.hold==='off') return;
  const T=desiredDir(st.hold); if(!T) return;
  const d=clamp(dot(st.fwd,T),-1,1);
  const ang=Math.acos(d);
  if(ang<1e-4) return;
  let axis=cross(st.fwd,T);
  if(len(axis)<1e-8) axis=norm(cross(st.fwd,st.up));
  axis=norm(axis);
  const step=Math.min(ang, TURN_RATE*dt);
  st.fwd=rot(st.fwd,axis,step);
  st.up=rot(st.up,axis,step);
  orthonormalize();
}

// ------------------------------ Throttle ---------------------------------
function updateThrottleInput(dt){
  const st=S.ship;
  if(st.crashed){ st.throttle=0; return; }
  if(S.keys.thrUp)   st.throttle=clamp(st.throttle+0.6*dt,0,1);
  if(S.keys.thrDown) st.throttle=clamp(st.throttle-0.6*dt,0,1);
}

// --------------------------- One physics step ----------------------------
function physicsStep(dt, thrustVec, burning){
  const st=S.ship;
  st.landed=false;
  const mass=shipMass();
  const y=rk4([st.pos[0],st.pos[1],st.pos[2],st.vel[0],st.vel[1],st.vel[2]],
              S.t, dt, { thrust:thrustVec, drag:true, mass });
  st.pos=[y[0],y[1],y[2]]; st.vel=[y[3],y[4],y[5]];
  S.t+=dt;
  if(burning){
    const stg=STAGES[st.cur];
    st.fuel[st.cur]=Math.max(0, st.fuel[st.cur]-burnRate(stg)*st.throttle*dt);
  }
  contact(EARTH,[0,0,0],[0,0,0]);
  const m=moonState(S.t);
  contact(MOON, m.pos, m.vel);
}

function contact(body, bpos, bvel){
  const st=S.ship;
  const rel=sub(st.pos,bpos), d=len(rel);
  if(d>=body.radius) return;
  const rhat=scl(rel,1/d);
  const sp=len(sub(st.vel,bvel));
  st.pos=add(bpos, scl(rhat, body.radius));
  if(sp>12 && !st.crashed){
    st.crashed=true; st.throttle=0; st.vel=[bvel[0],bvel[1],bvel[2]];
    setMsg('CRASHED into '+body.name+' at '+sp.toFixed(0)+' m/s — Backspace to restart', 8);
  } else {
    st.landed=true; st.landedBody=body.name; st.vel=[bvel[0],bvel[1],bvel[2]];
  }
}

// --------------------------- Advance one frame ---------------------------
function advance(realDt){
  const st=S.ship;
  let warp=WARPS[S.warpIdx];
  if(st.throttle>0 && warp>50) warp=50;
  const simSeconds=realDt*warp;
  const preferred=st.throttle>0?0.15:2.0;
  const substeps=Math.min(800, Math.max(1, Math.ceil(simSeconds/preferred)));
  const dt=simSeconds/substeps;

  // attitude updates in real time (engine off during high warp anyway)
  updateAttitude(realDt);

  const stg=curStage();
  let thrust=[0,0,0], burning=false;
  if(stg && st.throttle>0 && st.fuel[st.cur]>0){
    const Fa=st.throttle*stg.thrust/shipMass();
    thrust=scl(st.fwd, Fa); burning=true;
  }

  for(let i=0;i<substeps;i++){
    physicsStep(dt, thrust, burning);
    if(st.crashed) break;
  }
}

// --------------------------- Trajectory predict --------------------------
function predict(){
  const st=S.ship, o=S.orbit;
  let horizon = o && o.bound ? Math.min(o.period*1.4, 6*86400) : 5*86400;
  if(!isFinite(horizon)||horizon<600) horizon=2*3600;
  const steps=1000, dt=horizon/steps, mass=shipMass();
  let y=[st.pos[0],st.pos[1],st.pos[2],st.vel[0],st.vel[1],st.vel[2]], tt=S.t;
  const pts=[[y[0],y[1],y[2]]];
  let hit=null;
  for(let i=0;i<steps;i++){
    y=rk4(y,tt,dt,{thrust:[0,0,0],drag:true,mass}); tt+=dt;
    if(i%2===0) pts.push([y[0],y[1],y[2]]);
    const rE=Math.hypot(y[0],y[1],y[2]);
    if(rE<EARTH.radius){ hit={body:'Earth',pos:[y[0],y[1],y[2]]}; break; }
    const mm=moonState(tt);
    if(Math.hypot(y[0]-mm.pos[0],y[1]-mm.pos[1],y[2]-mm.pos[2])<MOON.radius){ hit={body:'Moon',pos:[y[0],y[1],y[2]]}; break; }
  }
  return { pts, hit };
}

// =============================== 3D scene ================================
const canvas=document.getElementById('view');
const renderer=new THREE.WebGLRenderer({canvas, antialias:true, logarithmicDepthBuffer:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1, 2));
const scene=new THREE.Scene();
scene.background=new THREE.Color(0x05070d);
const camera=new THREE.PerspectiveCamera(55, 1, 0.0005, 40000);

// lights — the Sun
const sun=new THREE.DirectionalLight(0xffffff, 1.25);
sun.position.set(1, 0.35, 0.6).normalize().multiplyScalar(1000);
scene.add(sun);
scene.add(new THREE.AmbientLight(0x223046, 1.0));

function toScene(p){ return new THREE.Vector3(p[0]*SCALE, p[1]*SCALE, p[2]*SCALE); }

// Earth
const earthMesh=new THREE.Mesh(
  new THREE.SphereGeometry(EARTH.radius*SCALE, 64, 48),
  new THREE.MeshPhongMaterial({color:0x2a6cd6, shininess:14, specular:0x244a78,
                               emissive:0x06182e, emissiveIntensity:0.5}));
scene.add(earthMesh);
const earthAtm=new THREE.Mesh(
  new THREE.SphereGeometry((EARTH.radius+ATM_TOP*2.2)*SCALE, 48, 32),
  new THREE.MeshBasicMaterial({color:0x5aa8ff, transparent:true, opacity:0.16,
                               side:THREE.BackSide, blending:THREE.AdditiveBlending}));
scene.add(earthAtm);

// Moon
const moonMesh=new THREE.Mesh(
  new THREE.SphereGeometry(MOON.radius*SCALE, 48, 32),
  new THREE.MeshPhongMaterial({color:0xb9b9c2, shininess:3, specular:0x111111,
                               emissive:0x0a0a0c, emissiveIntensity:0.5}));
scene.add(moonMesh);
// Moon SOI wire
const soiMesh=new THREE.Mesh(
  new THREE.SphereGeometry(MOON_SOI*SCALE, 24, 16),
  new THREE.MeshBasicMaterial({color:0x6a7aa0, wireframe:true, transparent:true, opacity:0.10}));
scene.add(soiMesh);

// Moon orbit ring
(function(){
  const pts=[]; const seg=180;
  for(let i=0;i<=seg;i++){ const a=i/seg*2*Math.PI; pts.push(new THREE.Vector3(Math.cos(a)*MOON_DIST*SCALE, Math.sin(a)*MOON_DIST*SCALE, 0)); }
  const g=new THREE.BufferGeometry().setFromPoints(pts);
  scene.add(new THREE.Line(g, new THREE.LineBasicMaterial({color:0x4a5a78, transparent:true, opacity:0.35})));
})();

// stars
(function(){
  const n=3500, pos=new Float32Array(n*3);
  for(let i=0;i<n;i++){
    const u=Math.random()*2-1, th=Math.random()*2*Math.PI, r=8000, s=Math.sqrt(1-u*u);
    pos[i*3]=r*s*Math.cos(th); pos[i*3+1]=r*s*Math.sin(th); pos[i*3+2]=r*u;
  }
  const g=new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos,3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({color:0xcfe3f2, size:1.4, sizeAttenuation:false})));
})();

// ship (group: body cone + flame), oriented from attitude basis
const shipGroup=new THREE.Group();
const shipBody=new THREE.Mesh(
  new THREE.ConeGeometry(0.32, 1.1, 16),
  new THREE.MeshPhongMaterial({color:0xe8eef5, shininess:60, emissive:0x223040, emissiveIntensity:0.6}));
shipBody.rotation.z=-Math.PI/2;       // point cone along +X (local fwd)
shipGroup.add(shipBody);
const flame=new THREE.Mesh(
  new THREE.ConeGeometry(0.2, 1.0, 12),
  new THREE.MeshBasicMaterial({color:0xffb13a, transparent:true, opacity:0.9, blending:THREE.AdditiveBlending}));
flame.rotation.z=Math.PI/2; flame.position.x=-0.9;
shipGroup.add(flame);
scene.add(shipGroup);

// marker sprites (prograde, target)
function dotTexture(hex){
  const c=document.createElement('canvas'); c.width=c.height=64; const x=c.getContext('2d');
  x.strokeStyle=hex; x.lineWidth=6; x.beginPath(); x.arc(32,32,20,0,2*Math.PI); x.stroke();
  x.fillStyle=hex; x.beginPath(); x.arc(32,32,5,0,2*Math.PI); x.fill();
  const t=new THREE.CanvasTexture(c); return t;
}
function makeMarker(hex){
  const m=new THREE.Sprite(new THREE.SpriteMaterial({map:dotTexture(hex), sizeAttenuation:false, depthTest:false, transparent:true}));
  m.scale.set(0.03,0.03,1); scene.add(m); return m;
}
const mProgrue=makeMarker('#5affa0');
const mTarget =makeMarker('#ffcf5a');

// trail + prediction lines
const MAXTRAIL=3000, MAXPRED=520;
const trailGeo=new THREE.BufferGeometry();
trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAXTRAIL*3),3));
const trailLine=new THREE.Line(trailGeo, new THREE.LineBasicMaterial({color:0xcfe3f2, transparent:true, opacity:0.35}));
trailLine.frustumCulled=false; scene.add(trailLine);

const predGeo=new THREE.BufferGeometry();
predGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(MAXPRED*3),3));
const predLine=new THREE.Line(predGeo, new THREE.LineBasicMaterial({color:0x5ad1ff, transparent:true, opacity:0.7}));
predLine.frustumCulled=false; scene.add(predLine);

const hitMarker=new THREE.Mesh(new THREE.SphereGeometry(1,12,8),
  new THREE.MeshBasicMaterial({color:0xff6b6b}));
hitMarker.visible=false; scene.add(hitMarker);

function resize(){
  const w=window.innerWidth, h=window.innerHeight;
  renderer.setSize(w,h,false);
  camera.aspect=w/h; camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

// ------------------------------ Render -----------------------------------
const _m4=new THREE.Matrix4(), _vx=new THREE.Vector3(), _vy=new THREE.Vector3(), _vz=new THREE.Vector3();
function render(){
  const st=S.ship, o=S.orbit, m=moonState(S.t);
  const shipScene=toScene(st.pos);

  earthMesh.rotation.z = S.t*7.292e-5;      // Earth's sidereal spin (cosmetic)
  earthAtm.position.copy(earthMesh.position);
  moonMesh.position.copy(toScene(m.pos));
  soiMesh.position.copy(moonMesh.position);

  // ship orientation from basis (fwd,up,right)
  const right=norm(cross(st.fwd,st.up));
  _vx.set(st.fwd[0],st.fwd[1],st.fwd[2]);
  _vy.set(st.up[0],st.up[1],st.up[2]);
  _vz.set(right[0],right[1],right[2]);
  _m4.makeBasis(_vx,_vy,_vz);
  shipGroup.quaternion.setFromRotationMatrix(_m4);
  shipGroup.position.copy(shipScene);
  const shipSize=clamp(S.cam.dist*SCALE*0.035, 0.0009, 1.6);
  shipGroup.scale.setScalar(shipSize);
  const burning = curStage() && st.throttle>0 && st.fuel[st.cur]>0;
  flame.visible=!!burning;
  if(burning){ flame.scale.set(1, 0.6+st.throttle*1.8+Math.random()*0.3, 1); }

  // camera (orbit around target)
  const cam=S.cam;
  if(cam.follow) cam.target=[st.pos[0],st.pos[1],st.pos[2]];
  const tgt=toScene(cam.target);
  const dU=cam.dist*SCALE;
  const ce=Math.cos(cam.el), se=Math.sin(cam.el);
  camera.position.set(
    tgt.x + dU*ce*Math.cos(cam.az),
    tgt.y + dU*ce*Math.sin(cam.az),
    tgt.z + dU*se);
  camera.up.set(0,0,1);
  camera.lookAt(tgt);
  camera.near=Math.max(0.00005, dU*0.02); camera.far=Math.max(20000, dU*40);
  camera.updateProjectionMatrix();

  // markers
  const markDist=dU*0.18;
  if(o && o.v>0.1){
    mProgrue.visible=true;
    mProgrue.position.copy(shipScene).add(toScene(scl(o.prograde, markDist/SCALE)));
    mTarget.visible=true;
    const td=norm(sub(m.pos, st.pos));
    mTarget.position.copy(shipScene).add(toScene(scl(td, markDist/SCALE)));
  } else { mProgrue.visible=false; mTarget.visible=false; }

  // trail
  const tp=trailGeo.attributes.position.array;
  const tn=Math.min(S.trail.length, MAXTRAIL);
  for(let i=0;i<tn;i++){ const p=S.trail[i]; tp[i*3]=p[0]*SCALE; tp[i*3+1]=p[1]*SCALE; tp[i*3+2]=p[2]*SCALE; }
  trailGeo.setDrawRange(0,tn); trailGeo.attributes.position.needsUpdate=true;

  // prediction (suppressed while sitting on the ground — the path is degenerate there)
  const showPred = S.pred && !st.landed && !st.crashed;
  predLine.visible = showPred;
  if(showPred){
    const pp=predGeo.attributes.position.array;
    const pn=Math.min(S.pred.pts.length, MAXPRED);
    for(let i=0;i<pn;i++){ const p=S.pred.pts[i]; pp[i*3]=p[0]*SCALE; pp[i*3+1]=p[1]*SCALE; pp[i*3+2]=p[2]*SCALE; }
    predGeo.setDrawRange(0,pn); predGeo.attributes.position.needsUpdate=true;
    if(S.pred.hit){
      hitMarker.visible=true;
      hitMarker.position.copy(toScene(S.pred.hit.pos));
      hitMarker.scale.setScalar(clamp(dU*0.012, 0.01, 6));   // small camera-relative dot
      hitMarker.material.color.set(S.pred.hit.body==='Moon'?0xffcf5a:0xff6b6b);
    } else hitMarker.visible=false;
  } else {
    hitMarker.visible=false;
  }

  renderer.render(scene,camera);
}

// ================================ HUD ====================================
const $ = id=>document.getElementById(id);
function fmtKm(m){ const km=m/1000, a=Math.abs(km), d=a>=1000?0:a>=10?1:2;
  return km.toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:0})+' km'; }
function fmtSpeed(v){ return Math.abs(v)>=1000 ? (v/1000).toFixed(3)+' km/s' : v.toFixed(1)+' m/s'; }
function fmtTime(s){
  if(!isFinite(s)) return '—';
  s=Math.max(0,Math.round(s));
  const d=Math.floor(s/86400); s-=d*86400;
  const h=Math.floor(s/3600); s-=h*3600;
  const mn=Math.floor(s/60), sec=s-mn*60, pad=n=>String(n).padStart(2,'0');
  return d>0 ? `${d}d ${pad(h)}:${pad(mn)}:${pad(sec)}` : `${pad(h)}:${pad(mn)}:${pad(sec)}`;
}
function updateHUD(){
  const st=S.ship, o=S.orbit; if(!o) return;
  const g=len(gravAccel(st.pos,S.t)), stg=curStage();
  $('alt').textContent=fmtKm(o.alt);
  $('spd').textContent=fmtSpeed(o.v);
  $('vspd').textContent=fmtSpeed(o.vradial);
  $('mass').textContent=(shipMass()/1000).toFixed(1)+' t';
  if(stg){
    $('stage').textContent=stg.name+' ('+(st.cur+1)+'/'+STAGES.length+')';
    $('fuel').textContent=(100*st.fuel[st.cur]/stg.fuelMax).toFixed(0)+'%';
    const Fa=(st.throttle*stg.thrust)/shipMass();
    $('thr').textContent=Fa.toFixed(1)+' m/s²';
    $('twr').textContent=g>1e-6?(Fa/g).toFixed(2):'∞';
  } else { $('stage').textContent='No engine'; $('fuel').textContent='—'; $('thr').textContent='0 m/s²'; $('twr').textContent='—'; }
  $('body').textContent=o.body.name;
  $('apo').textContent=o.bound?fmtKm(o.apoAlt):'— escape';
  $('peri').textContent=fmtKm(o.periAlt);
  $('ecc').textContent=o.e.toFixed(4);
  $('inc').textContent=(o.inc*180/Math.PI).toFixed(1)+'°';
  $('per').textContent=o.bound?fmtTime(o.period):'—';
  $('tapo').textContent=o.bound?fmtTime(o.tApo):'—';
  const dM=dist(st.pos,o.moon.pos);
  $('moondist').textContent=fmtKm(dM-MOON.radius);
  $('moonrel').textContent=fmtSpeed(len(sub(st.vel,o.moon.vel)));
  $('met').textContent='T+ '+fmtTime(S.t);
  $('warp').textContent=(st.throttle>0 && WARPS[S.warpIdx]>50?'50':WARPS[S.warpIdx])+'x';
  $('hold').textContent=({off:'OFF',prograde:'PROGRADE',retrograde:'RETROGRADE',radialout:'RADIAL-OUT',
    radialin:'RADIAL-IN',normal:'NORMAL',antinormal:'ANTI-NORM',target:'→ MOON'})[st.hold];
  $('pausedTag').style.display=S.paused?'inline':'none';
  $('stateTag').textContent=st.crashed?'💥 CRASHED':st.landed?'🛬 LANDED ('+st.landedBody+')':'';
  $('stateTag').style.color=st.crashed?'#ff6b6b':'#5affa0';
  $('throttleFill').style.width=(st.throttle*100)+'%';
  $('throttlePct').textContent=Math.round(st.throttle*100)+'%';
}

let msgTimer=null;
function setMsg(text, secs){
  const el=$('msg'); el.textContent=text; el.classList.add('show');
  clearTimeout(msgTimer); msgTimer=setTimeout(()=>el.classList.remove('show'),(secs||3)*1000);
}

// ============================= Scenarios =================================
function loadScenario(name){
  STAGES=makeStages();
  const st=S.ship;
  st.fuel=STAGES.map(s=>s.fuelMax);
  st.throttle=0; st.hold='off'; st.landed=false; st.crashed=false; st.landedBody='';
  S.t=0; S.moonAngle0=0; S.trail=[]; S.pred=null; S.warpIdx=0;

  if(name==='pad'){
    st.pos=[EARTH.radius,0,0]; st.vel=[0,0,0];
    st.fwd=[1,0,0]; st.up=[0,0,1]; st.cur=0; st.landed=true;
    S.cam.follow=true; S.cam.dist=8e5; S.cam.az=0.4; S.cam.el=0.18;
    setMsg('On the launch pad. Throttle up (Shift), then yaw/pitch to fly a gravity turn.', 7);
  }
  else if(name==='leo'){
    const r=EARTH.radius+3e5, vc=Math.sqrt(MU_E/r);
    st.pos=[r,0,0]; st.vel=[0,vc,0]; st.fwd=[0,1,0]; st.up=[1,0,0];
    st.cur=2; st.fuel[0]=0; st.fuel[1]=0;
    S.cam.follow=true; S.cam.dist=4e6; S.cam.az=0.9; S.cam.el=0.5;
    setMsg('300 km circular orbit. Hold prograde (1) and burn toward the Moon.', 7);
  }
  else if(name==='tli'){
    const r=EARTH.radius+3e5, a=(r+MOON_DIST)/2, vp=Math.sqrt(MU_E*(2/r-1/a));
    st.pos=[-r,0,0]; st.vel=[0,-vp,0]; st.fwd=[0,-1,0]; st.up=[-1,0,0];
    st.cur=2; st.fuel[0]=0; st.fuel[1]=0;
    const Tt=Math.PI*Math.sqrt(a*a*a/MU_E);
    S.moonAngle0=-MOON_OMEGA*Tt;
    S.cam.follow=true; S.cam.dist=6e7; S.cam.az=1.2; S.cam.el=0.7;
    setMsg('Coasting toward the Moon. Time-warp (.) then brake retrograde to capture.', 8);
  }
  else if(name==='llo'){
    S.moonAngle0=0; const m=moonState(0);
    const rl=MOON.radius+1e5, vc=Math.sqrt(MU_M/rl);
    // polar lunar orbit (in the x-z plane) to show off true 3D motion
    st.pos=[m.pos[0]+rl, m.pos[1], 0]; st.vel=[m.vel[0], m.vel[1], vc];
    st.fwd=[0,0,1]; st.up=[1,0,0]; st.cur=2; st.fuel[0]=0; st.fuel[1]=0;
    S.cam.follow=true; S.cam.dist=1.1e6; S.cam.az=0.6; S.cam.el=0.35;
    setMsg('Polar lunar orbit at 100 km — and the Moon itself orbits Earth beneath you.', 8);
  }
  S.orbit=currentOrbit(); S.pred=predict();
}

// ============================== Input ====================================
function setHold(mode){
  S.ship.hold=mode;
  setMsg(({off:'SAS off',prograde:'Prograde hold',retrograde:'Retrograde hold',radialout:'Radial-out hold',
    radialin:'Radial-in hold',normal:'Normal hold',antinormal:'Anti-normal hold',target:'Pointing at the Moon'})[mode],1.6);
}
function stage(){
  if(S.ship.cur<STAGES.length){ S.ship.cur++; const n=curStage();
    setMsg('Stage separation — '+(n?'now: '+n.name:'capsule only, no engine'),2.5); }
}
function setWarp(d){ S.warpIdx=clamp(S.warpIdx+d,0,WARPS.length-1); setMsg('Time warp '+WARPS[S.warpIdx]+'x',1.2); }
function fitSystem(){ const m=moonState(S.t); S.cam.follow=false; S.cam.target=[m.pos[0]/2,m.pos[1]/2,0]; S.cam.dist=MOON_DIST*1.3; }
function zoomShip(){ S.cam.follow=true; S.cam.dist=6e5; }
function openMenu(open){ S.menuOpen=open; $('menu').classList.toggle('hidden',!open); }

window.addEventListener('keydown', e=>{
  const k=e.key;
  if(k==='Shift'){ S.keys.thrUp=true; }
  else if(k==='Control'){ S.keys.thrDown=true; }
  else if(k==='w'||k==='W'){ S.keys.pitch=1; }
  else if(k==='s'||k==='S'){ S.keys.pitch=-1; }
  else if(k==='a'||k==='A'){ S.keys.yaw=1; }
  else if(k==='d'||k==='D'){ S.keys.yaw=-1; }
  else if(k==='q'||k==='Q'){ S.keys.roll=1; }
  else if(k==='e'||k==='E'){ S.keys.roll=-1; }
  else if(k===' '){ e.preventDefault(); stage(); }
  else if(k==='z'||k==='Z'){ if(!S.ship.crashed) S.ship.throttle=1; }
  else if(k==='x'||k==='X'){ S.ship.throttle=0; }
  else if(k==='1'){ setHold('prograde'); }
  else if(k==='2'){ setHold('retrograde'); }
  else if(k==='3'){ setHold('radialout'); }
  else if(k==='4'){ setHold('radialin'); }
  else if(k==='5'){ setHold('normal'); }
  else if(k==='6'){ setHold('antinormal'); }
  else if(k==='7'){ setHold('target'); }
  else if(k==='0'){ setHold('off'); }
  else if(k===','){ setWarp(-1); }
  else if(k==='.'){ setWarp(1); }
  else if(k==='p'||k==='P'){ S.paused=!S.paused; }
  else if(k==='c'||k==='C'){ S.cam.follow=!S.cam.follow; }
  else if(k==='f'||k==='F'){ fitSystem(); }
  else if(k==='g'||k==='G'){ zoomShip(); }
  else if(k==='Backspace'){ e.preventDefault(); loadScenario(S.lastScenario||'pad'); }
  else if(k==='Escape'){ openMenu(!S.menuOpen); }
});
window.addEventListener('keyup', e=>{
  const k=e.key;
  if(k==='Shift') S.keys.thrUp=false;
  else if(k==='Control') S.keys.thrDown=false;
  else if((k==='w'||k==='W')&&S.keys.pitch===1) S.keys.pitch=0;
  else if((k==='s'||k==='S')&&S.keys.pitch===-1) S.keys.pitch=0;
  else if((k==='a'||k==='A')&&S.keys.yaw===1) S.keys.yaw=0;
  else if((k==='d'||k==='D')&&S.keys.yaw===-1) S.keys.yaw=0;
  else if((k==='q'||k==='Q')&&S.keys.roll===1) S.keys.roll=0;
  else if((k==='e'||k==='E')&&S.keys.roll===-1) S.keys.roll=0;
});
function releaseKeys(){ S.keys.thrUp=S.keys.thrDown=false; S.keys.pitch=S.keys.yaw=S.keys.roll=0; }
window.addEventListener('blur', releaseKeys);
document.addEventListener('visibilitychange', ()=>{ if(document.hidden) releaseKeys(); });

// camera mouse control (drag = orbit, wheel = zoom)
let mouse={down:false,lx:0,ly:0};
canvas.addEventListener('mousedown', e=>{ mouse.down=true; mouse.lx=e.clientX; mouse.ly=e.clientY; canvas.classList.add('dragging'); });
window.addEventListener('mouseup', ()=>{ mouse.down=false; canvas.classList.remove('dragging'); });
canvas.addEventListener('mousemove', e=>{
  if(!mouse.down) return;
  const dx=e.clientX-mouse.lx, dy=e.clientY-mouse.ly;
  S.cam.az -= dx*0.005;
  S.cam.el = clamp(S.cam.el + dy*0.005, -1.5, 1.5);
  mouse.lx=e.clientX; mouse.ly=e.clientY;
});
canvas.addEventListener('wheel', e=>{
  e.preventDefault();
  S.cam.dist = clamp(S.cam.dist*(e.deltaY>0?1.12:1/1.12), 5e4, 1.2e9);
}, {passive:false});

document.querySelectorAll('.scenarios button').forEach(b=>{
  b.addEventListener('click', ()=>{ S.lastScenario=b.dataset.s; loadScenario(b.dataset.s); openMenu(false); });
});
$('closeMenu').addEventListener('click', ()=>openMenu(false));
$('helpToggle').addEventListener('click', ()=>{
  const body=$('helpBody'), hidden=body.style.display==='none';
  body.style.display=hidden?'block':'none';
  $('helpToggle').textContent=hidden?'[hide]':'[show]';
});

// ============================== Main loop ================================
let last=performance.now();
function frame(now){
  let dt=(now-last)/1000; last=now; dt=Math.min(dt,0.05);
  S.orbit=currentOrbit();
  if(!S.paused && !S.menuOpen){
    updateThrottleInput(dt);
    advance(dt);
    S.orbit=currentOrbit();
    const tr=S.trail;
    if(tr.length===0 || dist(tr[tr.length-1],S.ship.pos) > 6e3){
      tr.push([S.ship.pos[0],S.ship.pos[1],S.ship.pos[2]]);
      if(tr.length>MAXTRAIL) tr.shift();
    }
  }
  if(S.frame%6===0 && !S.paused && !S.menuOpen) S.pred=predict();
  S.frame++;
  render();
  updateHUD();
  requestAnimationFrame(frame);
}

// ================================ Init ===================================
resize();
S.lastScenario='pad';
loadScenario('pad');
openMenu(true);
requestAnimationFrame(frame);
