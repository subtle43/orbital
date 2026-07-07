"""
ORBITAL - 3D space launch simulator (native Panda3D front-end).

Run:  python main.py     (inside the project's virtual environment)

Physics lives in physics.py (engine-agnostic). This module is rendering,
camera, input and HUD only, written directly against Panda3D. Panda3D is
Z-up, which matches the engine's convention (z = polar axis), so positions
map straight through with no axis swizzle.
"""
import os
import sys
import math
import random
import time as systime

from panda3d.core import (
    loadPrcFileData, Filename, WindowProperties,
    GeomVertexFormat, GeomVertexData, GeomVertexWriter,
    GeomTriangles, GeomLines, GeomPoints, Geom, GeomNode,
    NodePath, Texture, SamplerState, Shader, CardMaker,
    AmbientLight, DirectionalLight, LineSegs, MouseButton,
    TextNode, TransparencyAttrib, ColorBlendAttrib, CullFaceAttrib,
    Vec3, Vec4, Point3,
)

loadPrcFileData("", "window-title ORBITAL - 3D Space Launch Simulator")
loadPrcFileData("", "framebuffer-multisample 1")
loadPrcFileData("", "multisamples 4")
loadPrcFileData("", "notify-level-display error")
loadPrcFileData("", "textures-power-2 none")

from direct.showbase.ShowBase import ShowBase
from direct.gui.OnscreenText import OnscreenText
from direct.gui.DirectGui import DirectButton, DirectFrame, DirectLabel

import physics as P

SCALE = 1e-6  # metres -> render units (1 unit = 1000 km)

# One sun direction shared by the light, the Earth shader and the sun sprite.
_sd = (1.0, 0.55, 0.8)
_sl = math.sqrt(_sd[0] ** 2 + _sd[1] ** 2 + _sd[2] ** 2)
SUN_DIR = (_sd[0] / _sl, _sd[1] / _sl, _sd[2] / _sl)

# Day/night Earth shader: blends the Blue Marble day map into NASA city lights
# across the terminator, adds ocean specular glints and a fresnel blue rim.
EARTH_VERT = """#version 120
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
attribute vec4 p3d_Vertex;
attribute vec3 p3d_Normal;
attribute vec2 p3d_MultiTexCoord0;
varying vec2 uv;
varying vec3 wn;
varying vec3 wp;
void main() {
  gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
  uv = p3d_MultiTexCoord0;
  wn = normalize(mat3(p3d_ModelMatrix) * p3d_Normal);
  wp = (p3d_ModelMatrix * p3d_Vertex).xyz;
}
"""
EARTH_FRAG = """#version 120
uniform sampler2D day_tex;
uniform sampler2D night_tex;
uniform sampler2D spec_tex;
uniform vec3 sun_dir;
uniform vec3 cam_pos;
varying vec2 uv;
varying vec3 wn;
varying vec3 wp;
void main() {
  vec3 n = normalize(wn);
  vec3 v = normalize(cam_pos - wp);
  vec3 s = normalize(sun_dir);
  float d = dot(n, s);
  float dayw = smoothstep(-0.04, 0.22, d);
  vec3 day = texture2D(day_tex, uv).rgb;
  vec3 night = texture2D(night_tex, uv).rgb;
  vec3 lit = day * (0.07 + 0.88 * max(d, 0.0));
  vec3 col = mix(night * 1.25 + day * 0.015, lit, dayw);
  float sm = texture2D(spec_tex, uv).r;
  vec3 h = normalize(s + v);
  float spec = pow(max(dot(n, h), 0.0), 56.0) * sm * dayw;
  col += vec3(0.9, 0.93, 1.0) * spec * 0.45;
  float fr = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  col += vec3(0.30, 0.50, 1.0) * fr * (0.16 + 0.6 * dayw);
  gl_FragColor = vec4(col, 1.0);
}
"""

CYAN = (0.35, 0.82, 1.0, 1)
TXT = (0.81, 0.89, 0.95, 1)
AMBER = (1.0, 0.81, 0.35, 1)
GREEN = (0.35, 1.0, 0.63, 1)
DIM = (0.5, 0.58, 0.66, 1)


def resource(rel):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, rel)


def to_render(p):
    return Point3(p[0] * SCALE, p[1] * SCALE, p[2] * SCALE)


def rdir(d):
    return Vec3(d[0], d[1], d[2])


# --------------------------------------------------------------------------
# Procedural geometry
# --------------------------------------------------------------------------
def make_uv_sphere(radius=1.0, lat=72, lon=144):
    fmt = GeomVertexFormat.getV3n3t2()
    vdata = GeomVertexData("sphere", fmt, Geom.UHStatic)
    vdata.setNumRows((lat + 1) * (lon + 1))
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    for i in range(lat + 1):
        v = i / lat
        theta = v * math.pi          # 0 at north pole -> pi at south pole
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(lon + 1):
            u = j / lon
            phi = u * 2 * math.pi
            x, y, z = st * math.cos(phi), st * math.sin(phi), ct
            vw.addData3(x * radius, y * radius, z * radius)
            nw.addData3(x, y, z)
            tw.addData2(u, 1.0 - v)  # north pole -> top of image
    tris = GeomTriangles(Geom.UHStatic)
    for i in range(lat):
        for j in range(lon):
            a = i * (lon + 1) + j
            b = a + (lon + 1)
            tris.addVertices(a, a + 1, b)
            tris.addVertices(a + 1, b + 1, b)
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("sphere")
    node.addGeom(geom)
    return NodePath(node)


def _cyl_cone(radius0, radius1, y0, y1, segs=24):
    """A tapered tube from radius0@y0 to radius1@y1 (cone if one radius is 0)."""
    fmt = GeomVertexFormat.getV3n3()
    vdata = GeomVertexData("part", fmt, Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    for j in range(segs + 1):
        a = j / segs * 2 * math.pi
        ca, sa = math.cos(a), math.sin(a)
        vw.addData3(radius0 * ca, y0, radius0 * sa)
        nw.addData3(ca, 0, sa)
        vw.addData3(radius1 * ca, y1, radius1 * sa)
        nw.addData3(ca, 0, sa)
    tris = GeomTriangles(Geom.UHStatic)
    for j in range(segs):
        a0, a1 = j * 2, j * 2 + 2
        tris.addVertices(a0, a0 + 1, a1)
        tris.addVertices(a1, a0 + 1, a1 + 1)
    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("part")
    node.addGeom(geom)
    np = NodePath(node)
    np.setTwoSided(True)
    return np


def make_points(verts, color, size=1.0):
    fmt = GeomVertexFormat.getV3()
    vdata = GeomVertexData("pts", fmt, Geom.UHStatic)
    vw = GeomVertexWriter(vdata, "vertex")
    for v in verts:
        vw.addData3(*v)
    pts = GeomPoints(Geom.UHStatic)
    pts.addNextVertices(len(verts))
    geom = Geom(vdata)
    geom.addPrimitive(pts)
    node = GeomNode("pts")
    node.addGeom(geom)
    np = NodePath(node)
    np.setColor(*color)
    np.setRenderModeThickness(size)
    np.setLightOff()
    np.setShaderOff()
    return np


# --------------------------------------------------------------------------
class Orbital(ShowBase):
    def __init__(self):
        ShowBase.__init__(self)
        self.disableMouse()
        self.setBackgroundColor(0.02, 0.027, 0.05)
        self.render.setAntialias(1)  # AntialiasAttrib.MAuto

        ico = resource("orbital.ico")
        if os.path.exists(ico) and hasattr(self.win, "requestProperties"):
            wp = WindowProperties()
            wp.setIconFilename(Filename.fromOsSpecific(ico))
            self.win.requestProperties(wp)

        self.sim = P.Sim()
        self.cam_az, self.cam_el, self.cam_dist = 0.4, 0.25, 8e5
        self.cam_follow = True
        self.cam_target = (P.EARTH.radius, 0.0, 0.0)
        self.LAUNCH_ALT = 14000.0       # m; pad + gantry shown below this altitude
        self.user_cam = False
        # camera smoothing + shake + mission-event state
        self.s_dist = None              # smoothed camera distance (m)
        self.s_target = None            # smoothed camera target (sim metres)
        self.prev_sim_t = 0.0
        self.events = set()
        self.max_q = 0.0
        self.big_until = 0.0
        self.held = {}
        self.last_mouse = None
        self.paused = True
        self.menu_open = True
        self.frame = 0
        self.last_msg = ""
        self.msg_until = 0.0
        self.last_t = systime.perf_counter()

        self._load_fonts()
        self._setup_audio()
        self._setup_lights()
        self._setup_bodies()
        self._setup_ship()
        self._setup_lines()
        self._setup_hud()
        self._setup_menu()
        self._setup_input()
        self._setup_postfx()

        self.start_scenario("pad")
        self.show_menu(True)
        self.taskMgr.add(self.update, "update")

    # ---- audio ----
    def _setup_audio(self):
        def sfx(rel):
            p = resource(rel)
            try:
                return self.loader.loadSfx(Filename.fromOsSpecific(p).getFullpath()) \
                    if os.path.exists(p) else None
            except Exception:
                return None
        self.snd_rumble = sfx("assets/sounds/rumble.wav")
        self.snd_click = sfx("assets/sounds/click.wav")
        self.snd_stage = sfx("assets/sounds/stage.wav")
        self.snd_chime = sfx("assets/sounds/chime.wav")
        if self.snd_rumble:
            self.snd_rumble.setLoop(True)

    def click(self):
        if self.snd_click:
            self.snd_click.play()

    # ---- fonts / post-processing ----
    def _load_fonts(self):
        self.font_mono = self._load_font("assets/fonts/ShareTechMono.ttf")
        self.font_disp = self._load_font("assets/fonts/Audiowide.ttf")

    def _load_font(self, rel):
        p = resource(rel)
        if not os.path.exists(p):
            return None
        f = self.loader.loadFont(Filename.fromOsSpecific(p).getFullpath())
        try:
            f.setPixelsPerUnit(72)
            f.setMinfilter(SamplerState.FT_linear_mipmap_linear)
            f.setMagfilter(SamplerState.FT_linear)
        except Exception:
            pass
        return f

    def _setup_postfx(self):
        # Anti-aliasing (set via prc multisamples) is enough; full-screen bloom
        # washed out the sunlit planet, so it is intentionally not used.
        pass

    # ---- scene ----
    def _setup_lights(self):
        self.render.setShaderAuto()
        sun = DirectionalLight("sun")
        sun.setColor((1.05, 1.01, 0.94, 1))   # neutral daylight
        self.sun_np = self.render.attachNewNode(sun)
        self.sun_np.setPos(Vec3(*SUN_DIR))    # light shines from the sun direction
        self.sun_np.lookAt(0, 0, 0)
        self.render.setLight(self.sun_np)
        amb = AmbientLight("amb")
        amb.setColor((0.12, 0.14, 0.19, 1))   # dim cool fill for the night side
        self.render.setLight(self.render.attachNewNode(amb))

    def _tex(self, rel):
        p = resource(rel)
        if not os.path.exists(p):
            return None
        t = self.loader.loadTexture(Filename.fromOsSpecific(p))
        t.setMinfilter(SamplerState.FT_linear_mipmap_linear)
        t.setMagfilter(SamplerState.FT_linear)
        t.setAnisotropicDegree(16)
        return t

    def _setup_bodies(self):
        self.earth = make_uv_sphere(P.EARTH.radius * SCALE)
        et = self._tex("assets/earth_surface.jpg")
        nt = self._tex("assets/earth_night.jpg")
        st = self._tex("assets/earth_spec.jpg")
        if et and nt and st:
            # custom day/night shader (city lights, ocean glints, blue rim)
            shader = Shader.make(Shader.SL_GLSL, vertex=EARTH_VERT, fragment=EARTH_FRAG)
            self.earth.setShader(shader)
            self.earth.setShaderInput("day_tex", et)
            self.earth.setShaderInput("night_tex", nt)
            self.earth.setShaderInput("spec_tex", st)
            self.earth.setShaderInput("sun_dir", Vec3(*SUN_DIR))
            self.earth.setShaderInput("cam_pos", Vec3(0, 0, 0))
        elif et:
            self.earth.setTexture(et)
        else:
            self.earth.setColor(0.16, 0.42, 0.84, 1)
        self.earth.reparentTo(self.render)

        # atmosphere: a faint translucent blue shell just above the surface.
        # Default back-face culling means it is invisible from inside (no blue
        # wash at low altitude) but forms a soft blue halo seen from space.
        self.atm = make_uv_sphere((P.EARTH.radius + P.ATM_TOP * 6) * SCALE, 64, 128)
        self.atm.setColor(0.38, 0.56, 1.0, 0.12)
        self.atm.setTransparency(1)
        self.atm.setLightOff()
        self.atm.setShaderOff()
        self.atm.setDepthWrite(False)
        self.atm.setBin("transparent", 20)
        self.atm.reparentTo(self.render)

        self.moon = make_uv_sphere(P.MOON.radius * SCALE)
        mt = self._tex("assets/moon_surface.jpg")
        if mt:
            self.moon.setTexture(mt)
        else:
            self.moon.setColor(0.72, 0.72, 0.76, 1)
        self.moon.reparentTo(self.render)

    def _setup_ship(self):
        # built along +Y (Panda's forward) so NodePath.lookAt(target) aims the nose
        self.ship = self.render.attachNewNode("ship")
        white = (0.93, 0.95, 0.97, 1)
        grey = (0.72, 0.76, 0.81, 1)
        dark = (0.22, 0.26, 0.31, 1)
        red = (0.84, 0.29, 0.29, 1)

        body = _cyl_cone(0.12, 0.12, -0.5, 0.5)
        body.setColor(*white)
        body.reparentTo(self.ship)
        band = _cyl_cone(0.125, 0.125, 0.28, 0.34)
        band.setColor(*red)
        band.reparentTo(self.ship)
        nose = _cyl_cone(0.12, 0.0, 0.5, 0.86)
        nose.setColor(*grey)
        nose.reparentTo(self.ship)
        nozzle = _cyl_cone(0.05, 0.09, -0.5, -0.66)
        nozzle.setColor(*dark)
        nozzle.reparentTo(self.ship)
        for a in (0, 90, 180, 270):
            fin = self._fin()
            fin.setColor(*dark)
            fin.setH(a)
            fin.reparentTo(self.ship)

        # layered engine plume: additive orange outer cone + white-hot core +
        # a billboard glow at the nozzle. All scale/flicker with throttle.
        self.flame_root = self.ship.attachNewNode("flame")
        self.flame_root.setLightOff()
        self.flame_root.setShaderOff()
        add_blend = ColorBlendAttrib.make(
            ColorBlendAttrib.MAdd, ColorBlendAttrib.OOne, ColorBlendAttrib.OOne)
        outer = _cyl_cone(0.11, 0.0, -0.62, -1.45)
        outer.setColor(0.95, 0.42, 0.10, 1)
        outer.setAttrib(add_blend)
        outer.setDepthWrite(False)
        outer.reparentTo(self.flame_root)
        core = _cyl_cone(0.055, 0.0, -0.60, -1.05)
        core.setColor(1.0, 0.86, 0.55, 1)
        core.setAttrib(add_blend)
        core.setDepthWrite(False)
        core.reparentTo(self.flame_root)
        gt = self._tex("assets/fx/glow.png")
        self.eng_glow = None
        if gt:
            cm = CardMaker("eng_glow")
            cm.setFrame(-1, 1, -1, 1)
            self.eng_glow = self.flame_root.attachNewNode(cm.generate())
            self.eng_glow.setTexture(gt)
            self.eng_glow.setTransparency(TransparencyAttrib.MAlpha)
            self.eng_glow.setAttrib(ColorBlendAttrib.make(
                ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
            self.eng_glow.setColor(1.0, 0.62, 0.25, 1)
            self.eng_glow.setScale(0.5)
            self.eng_glow.setPos(0, -0.72, 0)
            self.eng_glow.setBillboardPointEye()
            self.eng_glow.setDepthWrite(False)
        self.flame_root.hide()

        # jettisoned-stage debris (cosmetic), spawned on staging
        self.debris = []

        # launch pad (shown only during ascent; built along +Y like the ship)
        self.pad = self.render.attachNewNode("pad")
        deck = make_uv_sphere(1.0, 20, 28)
        deck.setScale(0.6, 0.05, 0.6)
        deck.setColor(0.17, 0.18, 0.21, 1)
        deck.reparentTo(self.pad)
        tower = _cyl_cone(0.05, 0.05, 0.0, 1.2)
        tower.setColor(0.34, 0.36, 0.40, 1)
        tower.setPos(0.34, 0, 0)
        tower.reparentTo(self.pad)
        self.pad.hide()

    def _fin(self):
        # thin trapezoid fin in the Y-Z plane, sticking out +Z, near the base
        fmt = GeomVertexFormat.getV3n3()
        vdata = GeomVertexData("fin", fmt, Geom.UHStatic)
        vw = GeomVertexWriter(vdata, "vertex")
        nw = GeomVertexWriter(vdata, "normal")
        pts = [(0, -0.5, 0.1), (0, -0.5, 0.28), (0, -0.2, 0.12), (0, -0.2, 0.1)]
        for p in pts:
            vw.addData3(*p); nw.addData3(1, 0, 0)
        tris = GeomTriangles(Geom.UHStatic)
        tris.addVertices(0, 1, 2)
        tris.addVertices(0, 2, 3)
        geom = Geom(vdata); geom.addPrimitive(tris)
        node = GeomNode("fin"); node.addGeom(geom)
        np = NodePath(node); np.setTwoSided(True)
        return np

    def _setup_lines(self):
        self.lines_root = self.render.attachNewNode("lines")
        self.lines_root.setLightOff()
        self.lines_root.setShaderOff()
        # static moon orbit ring
        ls = LineSegs(); ls.setColor(0.34, 0.45, 0.62, 0.55); ls.setThickness(1.6)
        for k in range(241):
            a = k / 240 * 2 * math.pi
            x, y = math.cos(a) * P.MOON_DIST * SCALE, math.sin(a) * P.MOON_DIST * SCALE
            (ls.moveTo if k == 0 else ls.drawTo)(x, y, 0)
        self.lines_root.attachNewNode(ls.create())
        self.trail_np = None
        self.pred_np = None
        # milky-way band on a giant inward-facing sphere, tilted off the ecliptic
        mwt = self._tex("assets/fx/milkyway.jpg")
        if mwt:
            sky = make_uv_sphere(8600, 32, 64)
            sky.setTexture(mwt)
            sky.setTwoSided(True)
            sky.setLightOff()
            sky.setShaderOff()
            sky.setDepthWrite(False)
            sky.setBin("background", 0)
            sky.setP(28)
            sky.setR(17)
            sky.reparentTo(self.render)
            sky.setAttrib(ColorBlendAttrib.make(
                ColorBlendAttrib.MAdd, ColorBlendAttrib.OOne, ColorBlendAttrib.OOne))

        # layered starfield: many faint small + fewer bright large
        def shell(n):
            out = []
            for _ in range(n):
                z = random.uniform(-1, 1)
                th = random.uniform(0, 2 * math.pi)
                s = math.sqrt(max(0.0, 1 - z * z))
                r = 8800
                out.append((r * s * math.cos(th), r * s * math.sin(th), r * z))
            return out
        make_points(shell(2600), (0.62, 0.70, 0.82, 1), 1.0).reparentTo(self.render)
        make_points(shell(700), (0.85, 0.91, 0.98, 1), 2.0).reparentTo(self.render)
        make_points(shell(140), (1.0, 0.97, 0.9, 1), 3.0).reparentTo(self.render)

        # the sun: a bright billboard glow far along the sun direction
        gt = self._tex("assets/fx/glow.png")
        if gt:
            cm = CardMaker("sun")
            cm.setFrame(-1, 1, -1, 1)
            self.sun_sprite = self.render.attachNewNode(cm.generate())
            self.sun_sprite.setTexture(gt)
            self.sun_sprite.setTransparency(TransparencyAttrib.MAlpha)
            self.sun_sprite.setAttrib(ColorBlendAttrib.make(
                ColorBlendAttrib.MAdd, ColorBlendAttrib.OIncomingAlpha, ColorBlendAttrib.OOne))
            self.sun_sprite.setColor(1.0, 0.97, 0.88, 1)
            self.sun_sprite.setScale(340)
            self.sun_sprite.setPos(Vec3(*SUN_DIR) * 7600)
            self.sun_sprite.setBillboardPointEye()
            self.sun_sprite.setLightOff()
            self.sun_sprite.setShaderOff()
            self.sun_sprite.setDepthWrite(False)

    # ---- HUD ----
    def _setup_hud(self):
        mono = self.font_mono
        PANELC = (0.04, 0.07, 0.13, 0.66)
        ACC = (0.35, 0.82, 1.0, 0.85)

        def panel(parent, fs, pos):
            DirectFrame(parent=parent, frameColor=PANELC, frameSize=fs, pos=pos,
                        state="disabled")

        def accent(parent, x0, x1, z):
            DirectFrame(parent=parent, frameColor=ACC, frameSize=(x0, x1, z - 0.007, z),
                        state="disabled")

        def txt(parent, pos, align, color=TXT, scale=0.04):
            return OnscreenText(text="", parent=parent, pos=pos, scale=scale, fg=color,
                                align=align, mayChange=True, font=mono)

        # flight (top-left)
        panel(self.a2dTopLeft, (0.0, 0.48, -0.51, 0.0), (0.02, 0, -0.02))
        accent(self.a2dTopLeft, 0.02, 0.50, -0.02)
        self.hud_flight = txt(self.a2dTopLeft, (0.05, -0.09), TextNode.ALeft)

        # orbit (top-right)
        panel(self.a2dTopRight, (-0.50, 0.0, -0.51, 0.0), (-0.02, 0, -0.02))
        accent(self.a2dTopRight, -0.52, -0.02, -0.02)
        self.hud_orbit = txt(self.a2dTopRight, (-0.05, -0.09), TextNode.ARight)

        # top bar + time-warp control (top-centre)
        panel(self.a2dTopCenter, (-0.46, 0.46, -0.30, 0.0), (0, 0, -0.02))
        self.hud_top = txt(self.a2dTopCenter, (0, -0.08), TextNode.ACenter, CYAN, 0.04)
        OnscreenText(text="TIME WARP", parent=self.a2dTopCenter, pos=(0, -0.17),
                     scale=0.032, fg=DIM, align=TextNode.ACenter, font=mono)
        self.warp_val = OnscreenText(text="1x", parent=self.a2dTopCenter, pos=(0, -0.245),
                                     scale=0.05, fg=AMBER, align=TextNode.ACenter,
                                     mayChange=True, font=mono)
        bcol = ((0.10, 0.24, 0.38, 0.95), (0.18, 0.40, 0.58, 1),
                (0.15, 0.34, 0.52, 1), (0.10, 0.24, 0.38, 0.5))
        DirectButton(parent=self.a2dTopCenter, text="-", pos=(-0.15, 0, -0.235), scale=0.05,
                     frameColor=bcol, text_fg=TXT, text_font=mono, relief="flat",
                     command=self.set_warp, extraArgs=[-1])
        DirectButton(parent=self.a2dTopCenter, text="+", pos=(0.15, 0, -0.235), scale=0.05,
                     frameColor=bcol, text_fg=TXT, text_font=mono, relief="flat",
                     command=self.set_warp, extraArgs=[1])

        # transient message (centre)
        self.hud_msg = OnscreenText(text="", parent=self.a2dTopCenter, pos=(0, -0.40),
                                    scale=0.05, fg=AMBER, align=TextNode.ACenter,
                                    mayChange=True, font=mono)
        # big mission callouts (LIFTOFF / MAX-Q / ORBIT ACHIEVED ...)
        self.big_text = OnscreenText(text="", parent=self.aspect2d, pos=(0, 0.32),
                                     scale=0.085, fg=(0.55, 0.9, 1.0, 0),
                                     align=TextNode.ACenter, mayChange=True,
                                     font=self.font_disp,
                                     shadow=(0, 0, 0, 0.9))

        # throttle (bottom-left)
        panel(self.a2dBottomLeft, (0.0, 0.42, 0.0, 0.14), (0.02, 0, 0.02))
        self.thr_label = OnscreenText(text="THROTTLE", parent=self.a2dBottomLeft, pos=(0.05, 0.105),
                                      scale=0.034, fg=CYAN, align=TextNode.ALeft,
                                      mayChange=True, font=mono)
        self.thr_bg = DirectFrame(parent=self.a2dBottomLeft, frameColor=(0.13, 0.17, 0.24, 0.95),
                                  frameSize=(0, 0.36, 0, 0.026), pos=(0.05, 0, 0.05))
        self.thr_fill = DirectFrame(parent=self.a2dBottomLeft, frameColor=(0.35, 1, 0.63, 1),
                                    frameSize=(0, 0.001, 0, 0.026), pos=(0.05, 0, 0.05))

        # help (bottom-right)
        panel(self.a2dBottomRight, (-0.64, 0.0, 0.0, 0.21), (-0.02, 0, 0.02))
        self.hud_help = OnscreenText(
            parent=self.a2dBottomRight, pos=(-0.05, 0.18), scale=0.031, fg=DIM,
            align=TextNode.ARight, font=mono,
            text=("[Shift]/[Ctrl] throttle    [Z]/[X] full/cut\n"
                  "[W][S] pitch   [A][D] yaw   [Q][E] roll   [Space] stage\n"
                  "[1]pro [2]retro [3]rad-out [4]rad-in [5]norm [6]anti [7]Moon [0]off\n"
                  "[,]/[.] warp    [P] pause    [C] follow    [F] system    [G] ship\n"
                  "drag = orbit camera    wheel = zoom    [Esc] menu    [Bksp] restart"))

    def _setup_menu(self):
        mono, disp = self.font_mono, self.font_disp
        # translucent enough that the live 3D scene glows through behind it
        self.menu = DirectFrame(parent=self.aspect2d, frameColor=(0.01, 0.02, 0.045, 0.55),
                                frameSize=(-3, 3, -2, 2), state="normal", suppressMouse=True)
        card = DirectFrame(parent=self.menu, frameColor=(0.06, 0.10, 0.17, 0.97),
                           frameSize=(-0.66, 0.66, -0.74, 0.74))
        DirectFrame(parent=card, frameColor=(0.35, 0.82, 1.0, 0.85),
                    frameSize=(-0.66, 0.66, 0.71, 0.74))   # top accent bar
        DirectLabel(parent=card, text="ORBITAL", text_font=disp, scale=0.14, pos=(0, 0, 0.5),
                    text_fg=CYAN, frameColor=(0, 0, 0, 0))
        DirectLabel(parent=card, text="3D space launch simulator   .   real Newtonian physics",
                    text_font=mono, scale=0.038, pos=(0, 0, 0.39), text_fg=TXT, frameColor=(0, 0, 0, 0))
        scen = [("pad", "LAUNCH PAD", "Lift off from Earth and fly to orbit"),
                ("leo", "LOW EARTH ORBIT", "300 km circular, trans-lunar stage fuelled"),
                ("tli", "TRANS-LUNAR COAST", "Already coasting toward the Moon"),
                ("llo", "LOW LUNAR ORBIT", "Polar orbit, 100 km over the Moon")]
        bcol = ((0.09, 0.18, 0.30, 0.96), (0.17, 0.36, 0.52, 1),
                (0.14, 0.30, 0.46, 1), (0.09, 0.18, 0.30, 0.5))
        for i, (key, title, desc) in enumerate(scen):
            y = 0.24 - i * 0.165
            DirectButton(parent=card, text=title, text_font=disp, scale=0.05, pos=(0, 0, y),
                         frameSize=(-11.5, 11.5, -1.7, 1.0), frameColor=bcol, text_fg=TXT,
                         text_align=TextNode.ACenter, text_pos=(0, 0.18), relief="flat",
                         clickSound=self.snd_click,
                         command=self.start_scenario, extraArgs=[key])
            OnscreenText(text=desc, parent=card, pos=(0, y - 0.045), scale=0.03,
                         fg=DIM, align=TextNode.ACenter, font=mono)
        DirectButton(parent=card, text="RESUME", text_font=disp, scale=0.045, pos=(0, 0, -0.56),
                     frameSize=(-6, 6, -1.2, 1.4), frameColor=bcol, text_fg=TXT,
                     text_align=TextNode.ACenter, relief="flat", clickSound=self.snd_click,
                     command=self.resume)

    def show_menu(self, on):
        self.menu_open = on
        self.paused = on
        (self.menu.show if on else self.menu.hide)()

    def resume(self):
        self.show_menu(False)

    # ---- input ----
    def _setup_input(self):
        for k in ("shift", "control", "w", "s", "a", "d", "q", "e"):
            self.accept(k, self.held.__setitem__, [k, True])
            self.accept(k + "-up", self.held.__setitem__, [k, False])
        self.accept("space", self.do_stage)
        self.accept("z", lambda: setattr(self.sim, "throttle", 0.0 if self.sim.crashed else 1.0))
        self.accept("x", lambda: setattr(self.sim, "throttle", 0.0))
        holds = {"1": "prograde", "2": "retrograde", "3": "radialout", "4": "radialin",
                 "5": "normal", "6": "antinormal", "7": "target", "0": "off"}
        for k, mode in holds.items():
            self.accept(k, lambda m=mode: None if self.menu_open
                        else (self.sim.set_hold(m), self.click()))
        for k in (",", "comma"):
            self.accept(k, self.set_warp, [-1])
        for k in (".", "period"):
            self.accept(k, self.set_warp, [1])
        self.accept("p", self.toggle_pause)
        self.accept("c", self.toggle_follow)
        self.accept("f", self.fit_system)
        self.accept("g", self.zoom_ship)
        self.accept("backspace", lambda: self.start_scenario(self.sim.last_scenario))
        self.accept("escape", lambda: self.show_menu(not self.menu_open))
        self.accept("wheel_up", self.zoom, [1 / 1.12])
        self.accept("wheel_down", self.zoom, [1.12])

    def set_warp(self, d):
        if not self.menu_open:
            self.sim.set_warp(d)
            self.click()

    def toggle_pause(self):
        if not self.menu_open:
            self.paused = not self.paused

    def toggle_follow(self):
        self.user_cam = True
        self.cam_follow = not self.cam_follow

    def fit_system(self):
        mp, _, _ = P.moon_state(self.sim.t, self.sim.angle0)
        self.user_cam = True
        self.cam_follow = False
        self.cam_target = (mp[0] / 2, mp[1] / 2, 0.0)
        self.cam_dist = P.MOON_DIST * 1.3

    def zoom_ship(self):
        self.user_cam = True
        self.cam_follow = True
        self.cam_dist = 6e5

    def zoom(self, f):
        self.user_cam = True
        self.cam_dist = P.clamp(self.cam_dist * f, 5e4, 1.2e9)

    # ---- scenarios ----
    def start_scenario(self, name):
        self.sim.load_scenario(name)
        self.cam_follow = True
        self.cam_target = self.sim.pos
        self.user_cam = False
        # pad starts right on the rocket (8 km) and auto-zooms out as it climbs,
        # so the Earth visibly falls away beneath it (see _update_scene)
        self.cam_dist = {"pad": 8e3, "leo": 4e6, "tli": 6e7, "llo": 1.1e6}[name]
        self.cam_az = 0.8
        self.cam_el = 0.15 if name == "pad" else 0.35
        # reset feel/FX state
        self.s_dist = None
        self.s_target = None
        self.prev_sim_t = self.sim.t
        self.events = set()
        self.max_q = 0.0
        self.big_until = 0.0
        for d in self.debris:
            d["np"].removeNode()
        self.debris = []
        if self.snd_rumble:
            self.snd_rumble.stop()
        # pre-seed callouts that are already true at the starting state, so
        # "ORBIT ACHIEVED" doesn't fire the moment you spawn in orbit
        info0 = self.sim.orbit_info()
        if name != "pad":
            self.events.update({"liftoff", "maxq"})
        if (info0["body_name"] == "Earth" and info0["bound"]
                and info0["peri_alt"] > 70000):
            self.events.add("orbit")
        if info0["body_name"] == "Moon":
            self.events.update({"soi", "orbit"})
            if info0["bound"] and info0["ra"] < P.MOON_SOI and info0["peri_alt"] > 0:
                self.events.add("lunar")
        self.show_menu(False)

    def do_stage(self):
        if self.menu_open or self.sim.cur >= len(self.sim.stages):
            return
        # spawn a cosmetic jettisoned stage that drifts behind the rocket
        sim = self.sim
        np_ = self.render.attachNewNode("spent")
        body = _cyl_cone(0.12, 0.12, -0.5, -0.05)
        body.setColor(0.85, 0.87, 0.90, 1)
        body.reparentTo(np_)
        noz = _cyl_cone(0.05, 0.09, -0.5, -0.62)
        noz.setColor(0.22, 0.26, 0.31, 1)
        noz.reparentTo(np_)
        np_.setTransparency(TransparencyAttrib.MAlpha)
        self.debris.append({
            "np": np_, "life": 7.0,
            "pos": sim.pos,
            "vel": P.vsub(sim.vel, P.vscl(sim.fwd, 18.0)),   # falls behind
            "fwd": sim.fwd, "spin": random.uniform(-40, 40),
        })
        sim.do_stage()
        if self.snd_stage:
            self.snd_stage.play()

    def big_event(self, key, text):
        """Fire a one-shot mission callout with a chime."""
        if key in self.events:
            return
        self.events.add(key)
        self.big_text.setText(text)
        self.big_until = systime.perf_counter() + 4.0
        if self.snd_chime:
            self.snd_chime.play()

    def _check_events(self, info):
        sim = self.sim
        if sim.crashed:
            return
        alt, v = info["alt"], info["v"]
        if sim.last_scenario == "pad":
            if not sim.landed and sim.throttle > 0:
                self.big_event("liftoff", "LIFTOFF")
            # max-q: dynamic pressure peaking on the way up
            if alt < P.ATM_TOP:
                q = 0.5 * P.ATM_RHO0 * math.exp(-max(alt, 0) / P.ATM_H) * v * v
                if q > self.max_q:
                    self.max_q = q
                elif self.max_q > 12000 and q < self.max_q * 0.9:
                    self.big_event("maxq", "MAX-Q  —  PEAK AERO PRESSURE")
        stg = sim.cur_stage()
        if stg and sim.throttle > 0 and sim.fuel[sim.cur] <= 0:
            self.big_event("meco%d" % sim.cur,
                           stg["name"].upper() + " DEPLETED  —  [SPACE] TO STAGE")
        if (info["body_name"] == "Earth" and info["bound"]
                and info["peri_alt"] > 70000 and "orbit" not in self.events):
            self.big_event("orbit", "ORBIT ACHIEVED")
        if info["body_name"] == "Moon":
            self.big_event("soi", "ENTERING LUNAR SPHERE OF INFLUENCE")
            if info["bound"] and info["ra"] < P.MOON_SOI and info["peri_alt"] > 0:
                self.big_event("lunar", "LUNAR ORBIT ACHIEVED")

    # ---- main loop ----
    def update(self, task):
        now = systime.perf_counter()
        dt = min(now - self.last_t, 0.05)
        self.last_t = now
        self.frame += 1

        self._mouse_orbit()
        info = self.sim.orbit_info()

        if not self.paused and not self.menu_open:
            k = self.sim.keys
            k["thr_up"] = bool(self.held.get("shift"))
            k["thr_down"] = bool(self.held.get("control"))
            k["pitch"] = (1 if self.held.get("w") else 0) - (1 if self.held.get("s") else 0)
            k["yaw"] = (1 if self.held.get("a") else 0) - (1 if self.held.get("d") else 0)
            k["roll"] = (1 if self.held.get("q") else 0) - (1 if self.held.get("e") else 0)
            self.sim.advance(dt, info)
            info = self.sim.orbit_info()
            self._check_events(info)
            tr = self.sim.trail
            if not tr or P.vdist(tr[-1], self.sim.pos) > 6e3:
                tr.append(self.sim.pos)
                if len(tr) > 700:
                    tr.pop(0)

        # engine rumble follows the throttle
        if self.snd_rumble:
            burning = bool(self.sim.cur_stage() and self.sim.throttle > 0
                           and self.sim.fuel[self.sim.cur] > 0
                           and not self.paused and not self.menu_open)
            playing = self.snd_rumble.status() == self.snd_rumble.PLAYING
            if burning and not playing:
                self.snd_rumble.play()
            elif not burning and playing:
                self.snd_rumble.stop()
            if burning:
                self.snd_rumble.setVolume(0.25 + 0.75 * self.sim.throttle)
                self.snd_rumble.setPlayRate(0.85 + 0.35 * self.sim.throttle)

        self._update_scene(info, dt)
        self._update_hud(info)
        return task.cont

    def _mouse_orbit(self):
        mw = self.mouseWatcherNode
        if mw is not None and mw.hasMouse() and mw.isButtonDown(MouseButton.one()):
            mx, my = mw.getMouseX(), mw.getMouseY()
            if self.last_mouse is not None:
                dx, dy = mx - self.last_mouse[0], my - self.last_mouse[1]
                if dx or dy:
                    self.user_cam = True
                self.cam_az -= dx * 1.4
                self.cam_el = P.clamp(self.cam_el + dy * 1.4, -1.35, 1.35)
            self.last_mouse = (mx, my)
        else:
            self.last_mouse = None

    def _update_scene(self, info, dt=1 / 60):
        sim = self.sim
        mp, mv, _ = P.moon_state(sim.t, sim.angle0)
        self.earth.setH(math.degrees(sim.t * 7.292e-5))
        self.moon.setPos(to_render(mp))

        # camera — orbit the target around the LOCAL vertical so the horizon
        # stays level and dragging circles the ship, not the planet.
        body_c = mp if info["body_name"] == "Moon" else (0.0, 0.0, 0.0)
        # during launch, auto-zoom out with altitude so the Earth falls away
        # (until the player takes manual camera control)
        if sim.last_scenario == "pad" and not self.user_cam:
            self.cam_dist = P.clamp(8e3 + info["alt"] * 2.5, 8e3, 2.5e5)
        if self.cam_follow:
            self.cam_target = sim.pos

        # smooth the camera: exponential lerp of distance and target so zoom
        # levels and target switches glide instead of snapping
        kd = 1.0 - math.exp(-dt * 6.0)
        kt = 1.0 - math.exp(-dt * 14.0)
        self.s_dist = self.cam_dist if self.s_dist is None else \
            self.s_dist + (self.cam_dist - self.s_dist) * kd
        if self.s_target is None or P.vdist(self.s_target, self.cam_target) > self.s_dist * 4:
            self.s_target = self.cam_target
        else:
            self.s_target = P.vadd(self.s_target,
                                   P.vscl(P.vsub(self.cam_target, self.s_target), kt))
        cam_t, cam_d = self.s_target, self.s_dist

        up = P.vnorm(P.vsub(cam_t, body_c))
        if P.vlen(up) < 1e-6:
            up = (0.0, 0.0, 1.0)
        ref = (0.0, 0.0, 1.0) if abs(P.vdot(up, (0.0, 0.0, 1.0))) < 0.95 else (1.0, 0.0, 0.0)
        east = P.vnorm(P.vcross(ref, up))
        north = P.vcross(up, east)
        ce, se = math.cos(self.cam_el), math.sin(self.cam_el)
        off = P.vadd(P.vscl(P.vadd(P.vscl(east, math.cos(self.cam_az)),
                                   P.vscl(north, math.sin(self.cam_az))), ce),
                     P.vscl(up, se))
        campos = P.vadd(cam_t, P.vscl(off, cam_d))
        dU = cam_d * SCALE
        ssz = P.clamp(dU * 0.04, 0.001, 1.8)

        # the atmosphere halo is only meaningful seen from OUTSIDE; from inside
        # it renders as a screen-filling wash, so hide it when the camera is in it
        shell_r = P.EARTH.radius + P.ATM_TOP * 6
        (self.atm.show if P.vlen(campos) > shell_r * 1.05 else self.atm.hide)()

        burning = bool(sim.cur_stage() and sim.throttle > 0 and sim.fuel[sim.cur] > 0)

        # camera shake while burning through the atmosphere
        if burning and info["alt"] < 45000 and not self.paused and not self.menu_open:
            mag = dU * 0.006 * sim.throttle * math.exp(-max(info["alt"], 0) / 15000)
            campos = P.vadd(campos, (random.uniform(-1, 1) * mag / SCALE,
                                     random.uniform(-1, 1) * mag / SCALE,
                                     random.uniform(-1, 1) * mag / SCALE))

        # ship render position (planted on the surface when landed so it stands
        # upright on the pad rather than half-buried)
        rp = to_render(sim.pos)
        if sim.landed:
            rp = rp + Vec3(up[0], up[1], up[2]) * (0.62 * ssz)
        upv = Vec3(up[0], up[1], up[2])

        self.camera.setPos(to_render(campos))
        # aim at the rocket itself (not the surface point) so it stays framed
        look = (rp + upv * (0.15 * ssz)) if self.cam_follow else to_render(cam_t)
        self.camera.lookAt(look, upv)
        self.camLens.setNearFar(max(0.0005, dU * 0.02), max(20000, dU * 80))
        self.camLens.setFov(55)
        # feed the camera position to the Earth shader (specular + rim)
        self.earth.setShaderInput("cam_pos", self.camera.getPos(self.render))

        self.ship.setPos(rp)
        self.ship.lookAt(rp + rdir(sim.fwd))
        self.ship.setScale(ssz)
        if burning:
            self.flame_root.show()
            fl = 0.65 + sim.throttle * 1.15 + random.uniform(0, 0.18)
            self.flame_root.setSy(fl)
            if self.eng_glow:
                self.eng_glow.setScale((0.32 + 0.5 * sim.throttle
                                        + random.uniform(0, 0.08)) / max(fl, 1e-3))
        else:
            self.flame_root.hide()

        # jettisoned stages drift behind and fade out
        if self.debris:
            dt_sim = max(0.0, sim.t - self.prev_sim_t)
            alive = []
            for d in self.debris:
                d["pos"] = P.vadd(d["pos"], P.vscl(d["vel"], min(dt_sim, 4.0)))
                d["life"] -= dt
                if d["life"] > 0:
                    d["np"].setPos(to_render(d["pos"]))
                    d["np"].lookAt(to_render(P.vadd(d["pos"], d["fwd"])))
                    d["np"].setScale(ssz)
                    d["np"].setR(d["np"].getR() + d["spin"] * dt)
                    d["np"].setAlphaScale(P.clamp(d["life"] / 3.0, 0.0, 1.0))
                    alive.append(d)
                else:
                    d["np"].removeNode()
            self.debris = alive
        self.prev_sim_t = sim.t

        # launch pad (visible only while near it during ascent)
        if sim.last_scenario == "pad" and info["alt"] < self.LAUNCH_ALT:
            self.pad.show()
            lp = to_render((P.EARTH.radius, 0.0, 0.0))
            self.pad.setPos(lp)
            self.pad.lookAt(lp + Vec3(1, 0, 0))
            self.pad.setScale(ssz)
        else:
            self.pad.hide()

        # trail
        if self.trail_np:
            self.trail_np.removeNode()
            self.trail_np = None
        if len(sim.trail) >= 2:
            ls = LineSegs(); ls.setColor(0.81, 0.89, 0.95, 0.4); ls.setThickness(1.5)
            for i, p in enumerate(sim.trail):
                (ls.moveTo if i == 0 else ls.drawTo)(to_render(p))
            self.trail_np = self.lines_root.attachNewNode(ls.create())

        # prediction
        show_pred = not sim.landed and not sim.crashed and not self.menu_open
        if show_pred and self.frame % 8 == 0:
            pts, h = sim.predict(info)
            if self.pred_np:
                self.pred_np.removeNode(); self.pred_np = None
            if len(pts) >= 2:
                ls = LineSegs(); ls.setColor(0.35, 0.82, 1.0, 0.75); ls.setThickness(1.5)
                for i, p in enumerate(pts):
                    (ls.moveTo if i == 0 else ls.drawTo)(to_render(p))
                self.pred_np = self.lines_root.attachNewNode(ls.create())
        if not show_pred and self.pred_np:
            self.pred_np.removeNode(); self.pred_np = None

    def _update_hud(self, info):
        sim = self.sim
        g = P.vlen(P.grav_accel(sim.pos, sim.t, sim.angle0))
        stg = sim.cur_stage()
        if stg:
            fa = sim.throttle * stg["thrust"] / sim.ship_mass()
            fuel = f"{100*sim.fuel[sim.cur]/stg['fuel_max']:.0f}%"
            stage_s = f"{stg['name']} ({sim.cur+1}/{len(sim.stages)})"
            thr_s = f"{fa:.1f} m/s2"
            twr_s = f"{fa/g:.2f}" if g > 1e-6 else "inf"
        else:
            fuel, stage_s, thr_s, twr_s = "--", "No engine", "0 m/s2", "--"
        self.hud_flight.setText(
            "FLIGHT\n"
            f"Altitude   {fmt_km(info['alt'])}\n"
            f"Speed      {fmt_speed(info['v'])}\n"
            f"Vert spd   {fmt_speed(info['vradial'])}\n"
            f"Stage      {stage_s}\n"
            f"Fuel       {fuel}\n"
            f"Mass       {sim.ship_mass()/1000:.1f} t\n"
            f"Thrust acc {thr_s}\n"
            f"TWR        {twr_s}")
        dM = P.vdist(sim.pos, info["moon_pos"])
        apo = fmt_km(info["apo_alt"]) if info["bound"] else "-- escape"
        self.hud_orbit.setText(
            f"ORBIT - {info['body_name']}\n"
            f"Apoapsis   {apo}\n"
            f"Periapsis  {fmt_km(info['peri_alt'])}\n"
            f"Eccentr.   {info['e']:.4f}\n"
            f"Inclin.    {math.degrees(info['inc']):.1f} deg\n"
            f"Period     {fmt_time(info['period']) if info['bound'] else '--'}\n"
            f"To apoaps  {fmt_time(info['t_apo']) if info['bound'] else '--'}\n"
            f"Moon dist  {fmt_km(dM - P.MOON.radius)}\n"
            f"Moon rel v {fmt_speed(P.vlen(P.vsub(sim.vel, info['moon_vel'])))}")
        warp = 50 if (sim.throttle > 0 and P.WARPS[sim.warp_idx] > 50) else P.WARPS[sim.warp_idx]
        tag = ""
        if sim.crashed:
            tag = "   CRASHED"
        elif sim.landed:
            tag = f"   LANDED ({sim.landed_body})"
        if self.paused and not self.menu_open:
            tag += "   PAUSED"
        self.hud_top.setText(f"T+ {fmt_time(sim.t)}     HOLD {P.HOLD_NAMES[sim.hold]}{tag}")
        self.warp_val.setText(f"{warp}x")
        self.thr_fill["frameSize"] = (0, max(0.001, 0.34 * sim.throttle), 0, 0.03)
        self.thr_label.setText(f"THROTTLE  {round(sim.throttle*100)}%")
        if sim.message != self.last_msg:
            self.last_msg = sim.message
            self.msg_until = systime.perf_counter() + 4.0
        self.hud_msg.setText(sim.message if systime.perf_counter() < self.msg_until else "")

        # mission callout fade (hold, then fade out over the last 1.2 s)
        rem = self.big_until - systime.perf_counter()
        a = P.clamp(rem / 1.2, 0.0, 1.0)
        self.big_text.setFg((0.55, 0.9, 1.0, a))
        self.big_text.setShadow((0, 0, 0, 0.9 * a))


def fmt_km(m):
    km = m / 1000
    a = abs(km)
    d = 0 if a >= 1000 else 1 if a >= 10 else 2
    return f"{km:,.{d}f} km"


def fmt_speed(v):
    return f"{v/1000:.3f} km/s" if abs(v) >= 1000 else f"{v:.1f} m/s"


def fmt_time(s):
    if not math.isfinite(s):
        return "--"
    s = max(0, round(s))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    mn, sec = divmod(s, 60)
    return f"{d}d {h:02d}:{mn:02d}:{sec:02d}" if d else f"{h:02d}:{mn:02d}:{sec:02d}"


if __name__ == "__main__":
    Orbital().run()
