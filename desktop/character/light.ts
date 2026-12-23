/**
 * A3 · Shadows and scene light, added while she is drawn. Her pictures have even light, because a
 * painted shadow stays where it is while the head goes round below it.
 *
 * Every pixel of the head knows how deep it lies and where its surface points (`chart.ts`). The
 * surface turns with the head and the light stays in the room. First the hair in front, the face
 * and the whites of the eyes go into small pictures of their depth. Then each part is drawn: a
 * pixel looks along the way to the light, and where something stands in front, it lies in shadow.
 * Shadows on skin are warm and have the edge of a drawing. The hair gets a band of light that
 * stays where the light is.
 */
import {
  type ManagedWebGLRenderingContext, type SceneRenderer, Shader, type Skeleton,
} from '@esotericsoftware/spine-webgl';
import {type Chart, kind, type Kind} from './chart';

export interface Light {
  /** Direction towards the light: to the right of the viewer, up, and towards the viewer. */
  from: readonly [number, number, number];
  /** 0 leaves her as she is painted, 1 is the full light and shadow. */
  much: number;
  /** Colour of the whole scene. White changes nothing. */
  tint: readonly [number, number, number];
  /** What the sky adds along the edges of the hair. */
  sky: readonly [number, number, number];
}

export const EVEN: Light = {from: [-0.5, 0.62, 0.75], much: 1, tint: [1, 1, 1], sky: [0.45, 0.5, 0.8]};

const NUMBER: Record<Kind | 'plain', number> = {
  skin: 0, hair: 1, eye: 2, neck: 3, cloth: 4, nape: 5, shine: 6, earring: 7, plain: 9,
};
/** Share of the turn, as in `shape.py`. */
const FOLLOW: Partial<Record<Kind, number>> = {neck: 0.55, shine: 0.42, cloth: 0};
/** Side of the depth pictures in pixels, and of the square around the head that they show. */
const PIXELS = 512, ROOM = 1500;

const VERTEX = `#version 300 es
in vec4 a_position; in vec4 a_color; in vec4 a_color2; in vec2 a_texCoords;
uniform mat4 u_projTrans; uniform vec4 u_view; uniform vec3 u_x, u_y; uniform int u_deep;
out vec4 v_light; out vec4 v_dark; out vec2 v_uv; out vec2 v_seen; out vec2 v_at;
void main() {
  v_light = a_color; v_dark = a_color2; v_uv = a_texCoords;
  v_seen = (a_position.xy - u_view.xy) / u_view.zw;
  v_at = vec2(dot(u_x, vec3(a_texCoords, 1.)), dot(u_y, vec3(a_texCoords, 1.)));
  gl_Position = u_deep == 1 ? vec4(v_seen * 2. - 1., 0., 1.) : u_projTrans * a_position;
}`;
/** Depth and direction of a pixel. x goes to the right, y down from the eyes. */
const FORM = `#version 300 es
precision highp float; precision highp int;
in vec4 v_light; in vec4 v_dark; in vec2 v_uv; in vec2 v_seen; in vec2 v_at; out vec4 o;
uniform sampler2D u_texture; uniform int u_kind; uniform vec3 u_turn; uniform mat3x2 u_skin, u_hair;
vec2 place(mat3x2 where, vec2 aside, float edge) {
  return where * vec3(clamp((v_at - vec2(0., 171.5)) / 1440. + .5 + aside, edge, 1. - edge), 1.);
}
vec3 chart(mat3x2 where) { return texture(u_texture, place(where, vec2(0.), .002)).rgb; }
float depth() {
  float z = u_kind == 0 ? chart(u_skin).b * 800. - 300. : u_kind == 1 ? chart(u_hair).b * 800. - 300.
    : u_kind == 2 ? 230. - .35 * (abs(v_at.x) - 136.) : u_kind == 3 ? 60. - 70. * pow(min(abs(v_at.x) / 130., 1.3), 2.)
    : u_kind == 4 ? -20. : -66. - 36. * (1. - pow(min(abs(v_at.x) / 390., 1.), 2.));
  float down = v_at.y - 171.5, a = u_turn.x, b = u_turn.y;
  return (z * cos(b) + down * sin(b) * .35) * cos(a) - v_at.x * sin(a);
}`;
const DEPTH = `${FORM}
void main() { if (texture(u_texture, v_uv).a < .35) discard; o = vec4(depth() / 1000. + .5, 1., 0., 1.); }`;
const LIT = `${FORM}
uniform sampler2D u_front, u_face, u_white; uniform vec4 u_view; uniform float u_unit, u_much;
uniform vec3 u_from, u_tint, u_sky;
vec3 turned(vec3 n) {
  float a = u_turn.x, b = u_turn.y, c = u_turn.z;
  n.yz = vec2(n.y * cos(b) + n.z * sin(b), n.z * cos(b) - n.y * sin(b));
  n.xz = vec2(n.x * cos(a) + n.z * sin(a), n.z * cos(a) - n.x * sin(a));
  n.xy = vec2(n.x * cos(c) + n.y * sin(c), n.y * cos(c) - n.x * sin(c));
  return normalize(n);
}
vec3 direction(mat3x2 where) {
  vec2 n = chart(where).rg * 2. - 1.;
  return turned(vec3(n, sqrt(max(1. - dot(n, n), .0025))));
}
/** Without single locks: the average over a wide patch. */
vec3 crown() {
  vec2 n = vec2(0.);
  for (int i = 0; i < 4; i++) n += textureLod(u_texture, place(u_hair, vec2(i % 2 == 0 ? -.008 : .008, i < 2 ? -.008 : .008), .02), 3.5).rg * .5;
  n -= 1.;
  return turned(normalize(vec3(n, sqrt(max(1. - dot(n, n), .02)))));
}
/**
 * How much something in front hides the light, up to this far before the pixel. It looks for the
 * point towards the light at which that thing stands as high as the ray, first on a blurred
 * picture and then on a sharper one.
 */
float hidden(sampler2D front, float reach, float deep) {
  float s = 0., fine = float(textureSize(front, 0).x) * u_unit / u_view.z;
  vec2 way = u_from.xy / max(u_from.z, .35) * u_unit / u_view.zw;
  for (int k = 0; k < 3; k++) {
    float far = reach * (.15 + .35 * float(k)), over = -999.;
    vec4 q;
    for (int i = 0; i < 4; i++) {
      q = textureLod(front, v_seen + way * far, log2(max(14. * fine, 1.)));
      if (q.g < .004) break;
      over = (q.r / q.g - .5) * 1000. - deep;
      far = mix(far, clamp(over, 0., reach), .8);
    }
    if (over < 4.) continue;
    q = textureLod(front, v_seen + way * far, log2(max(1. + (3.5 + far * .09) * fine, 1.)));
    s = max(s, smoothstep(.3, .7, q.g) * smoothstep(4., 14., over) * (1. - smoothstep(reach, reach * 1.6, over)));
  }
  return s;
}
float strand(float at) { return fract(sin(floor(at) * 12.9898) * 43758.5453); }
void main() {
  vec4 art = texture(u_texture, v_uv);
  float a = art.a * v_light.a;
  vec3 plain = ((art.a - 1.) * v_dark.a + 1. - art.rgb) * v_dark.rgb + art.rgb * v_light.rgb;
  if (u_kind == 9) { o = vec4(plain * mix(vec3(1.), u_tint, u_much), a); return; }
  if (u_kind == 7) { // It is drawn over the hair, but her face hides the one on the far side.
    o = vec4(plain * mix(vec3(1.), u_tint, u_much), a) * (1. - smoothstep(.3, .7, texture(u_face, v_seen).g));
    return;
  }
  if (u_kind == 6) {
    // The shine that was painted. It only lies on hair, and it fades as the light goes away.
    float glow = smoothstep(.55, .95, dot(direction(u_hair), normalize(u_from + vec3(0., 0., 1.))));
    o = vec4(plain * mix(1., (.2 + .9 * glow) * smoothstep(.3, .9, texture(u_front, v_seen).g), u_much), 0.);
    return;
  }
  if (u_kind == 2) a *= smoothstep(.25, .6, texture(u_white, v_seen).g);
  if (a < .004) discard;
  vec3 paint = plain / max(art.a * v_light.a, .004), c = paint;
  float deep = depth(), dark;
  if (u_kind == 0) {
    vec3 n = direction(u_skin);
    float e = dot(n, normalize(u_from * vec3(1., .45, 1.)));
    dark = max((1. - smoothstep(-.02, .4, e)) * .85, hidden(u_front, 110., deep) * .92);
    c *= mix(vec3(1.), vec3(.8, .6, .64), dark);
    c += vec3(.05, -.02, -.02) * dark * (1. - dark) * 3. + vec3(1., .95, .9) * .035 * smoothstep(.75, 1., e) * (1. - dark);
  } else if (u_kind == 1) {
    vec3 n = direction(u_hair), big = crown(), half_ = normalize(u_from * vec3(.55, 1., 1.) + vec3(0., 0., 1.1));
    float d = dot(n, u_from), s = 1. - smoothstep(-.15, .8, d);
    c *= mix(vec3(1.18, 1.18, 1.22), vec3(.56, .52, .66), s);
    // Each strand catches the light a little higher or lower.
    float wide = 388. * sqrt(max(1. - pow(min(v_at.y + 158.5, 0.) / 370., 2.), .011)), q = v_at.x / wide * 64.;
    float jag = mix(strand(q), strand(q + 1.), smoothstep(.3, .7, fract(q))) - .5, lock = strand(q * .31 + 7.) - .5;
    float up = atan(big.y, big.z) - atan(half_.y, half_.z) + jag * .13 + lock * .12;
    float side = exp(-pow(big.x - half_.x * .8, 2.) / .45), band = smoothstep(.13, .05, abs(up)), soft = exp(-up * up / .09);
    c += (vec3(.15, .16, .36) * band * (.55 + .6 * strand(q + 3.)) + vec3(.05, .05, .11) * soft) * side * (1. - .5 * s);
    c += u_sky * pow(1. - clamp(n.z, 0., 1.), 2.5) * (.06 + .42 * smoothstep(.1, .9, d));
  } else if (u_kind == 2) {
    float lid = 1. - smoothstep(.3, .9, texture(u_white, v_seen + vec2(0., 14. * u_unit / u_view.w)).g);
    c *= mix(vec3(1.), vec3(.7, .62, .76), max(hidden(u_front, 60., deep) * .8, lid * .6));
  } else if (u_kind == 3) {
    float u = clamp(v_at.x / 125., -.97, .97), d = dot(turned(vec3(u, 0., sqrt(1. - u * u))), u_from);
    dark = max((1. - smoothstep(-.05, .5, d)) * .8, max(hidden(u_face, 230., deep), hidden(u_front, 230., deep)));
    c *= mix(vec3(1.), vec3(.76, .56, .61), dark);
  } else if (u_kind == 4) {
    dark = max((1. - smoothstep(-.1, .55, u_from.z)) * .8, max(hidden(u_face, 260., deep), hidden(u_front, 260., deep)) * .8);
    c *= mix(vec3(1.), vec3(.68, .62, .72), dark);
  } else {
    dark = max(max(hidden(u_face, 200., deep), hidden(u_front, 160., deep)), .6);
    c *= mix(vec3(.92), vec3(.34, .31, .42), dark);
  }
  o = vec4(mix(paint, c * u_tint, u_much) * a, a);
}`;

/** The depth pictures, in the order of their texture units from 1 on, and what each shows. */
const PICTURES: [uniform: string, slots: RegExp][] = [
  ['u_front', /^hair_front/], ['u_face', /^face$/], ['u_white', /^eyewhite_/],
];

interface Picture {
  texture: WebGLTexture;
  frame: WebGLFramebuffer;
}

export class Lighting {
  light = EVEN;
  private readonly deep: Shader;
  private readonly lit: Shader;
  private readonly pictures: Picture[];

  constructor(private readonly context: ManagedWebGLRenderingContext) {
    const gl = context.gl as WebGL2RenderingContext;
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('no pictures of depth on this graphics card');
    this.deep = new Shader(context, VERTEX, DEPTH);
    this.lit = new Shader(context, VERTEX, LIT);
    this.pictures = PICTURES.map(() => {
      const texture = gl.createTexture(), frame = gl.createFramebuffer();
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texStorage2D(gl.TEXTURE_2D, Math.log2(PIXELS) + 1, gl.RGBA16F, PIXELS, PIXELS);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      for (const way of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, way, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      return {texture, frame};
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  draw(renderer: SceneRenderer, skeleton: Skeleton, chart: Chart): void {
    const gl = this.context.gl as WebGL2RenderingContext, {canvas, camera, batcher, skeletonRenderer} = renderer;
    const {light} = this, turn = chart.turn(skeleton), middle = chart.middle(skeleton);
    const long = Math.hypot(...light.from) || 1, room = ROOM * chart.unit;
    const parts = this.parts(skeleton, chart);
    const pass = (shader: Shader, set: (name: string, ...values: number[]) => void, some: typeof parts) => {
      for (const {its, first, last, map} of some) {
        const much = its === 'plain' ? 0 : FOLLOW[its] ?? 1;
        set('u_turn', turn.yaw * much, turn.pitch * much, turn.roll * much);
        set('u_x', ...(map?.slice(0, 3) ?? [0, 0, 0]));
        set('u_y', ...(map?.slice(3) ?? [0, 0, 0]));
        gl.uniform1i(gl.getUniformLocation(shader.getProgram()!, 'u_kind'), NUMBER[its]);
        batcher.begin(shader);
        skeletonRenderer.draw(batcher, skeleton, first, last);
        batcher.end();
      }
    };
    const start = (shader: Shader, deep: boolean) => {
      shader.bind();
      const program = shader.getProgram()!, at = (name: string) => gl.getUniformLocation(program, name);
      const set = (name: string, ...values: number[]) => {
        const where = at(name);
        if (values.length === 4) gl.uniform4fv(where, values);
        else if (values.length === 3) gl.uniform3fv(where, values);
        else gl.uniform1fv(where, values);
      };
      gl.uniformMatrix4fv(at('u_projTrans'), false, camera.projectionView.values);
      gl.uniform1i(at('u_texture'), 0);
      gl.uniform1i(at('u_deep'), deep ? 1 : 0);
      set('u_view', middle.x - room / 2, middle.y - room / 2, room, room);
      for (const [name, [a, b, c, d, e, f]] of [['u_skin', chart.skin], ['u_hair', chart.hair]] as const) {
        gl.uniformMatrix3x2fv(at(name), false, [a, d, b, e, c, f]);
      }
      return {set, at};
    };
    renderer.end();

    const depth = start(this.deep, true);
    gl.viewport(0, 0, PIXELS, PIXELS);
    gl.clearColor(0, 0, 0, 0);
    this.pictures.forEach(({frame, texture}, i) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.clear(gl.COLOR_BUFFER_BIT);
      pass(this.deep, depth.set, parts.filter(({name}) => PICTURES[i]![1].test(name)));
      gl.activeTexture(gl.TEXTURE1 + i);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.activeTexture(gl.TEXTURE0);
    });
    this.deep.unbind();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);

    const {set, at} = start(this.lit, false);
    PICTURES.forEach(([name], i) => gl.uniform1i(at(name), 1 + i));
    set('u_unit', chart.unit);
    set('u_much', light.much);
    set('u_from', ...light.from.map((some) => some / long));
    set('u_tint', ...light.tint);
    set('u_sky', ...light.sky);
    pass(this.lit, set, parts);
    this.lit.unbind();
    renderer.begin();
  }

  /** In drawing order. Neighbours that only take the colour of the light go together. */
  private parts(skeleton: Skeleton, chart: Chart) {
    const found: {name: string; its: Kind | 'plain'; first: number; last: number; map?: ReturnType<Chart['map']>}[] = [];
    for (const slot of skeleton.drawOrder.appliedPose) {
      const {name, index} = slot.data, map = chart.map(slot.appliedPose.attachment);
      const its = map ? kind(name)! : 'plain', before = found.at(-1);
      if (its === 'plain' && before?.its === 'plain') before.last = index;
      else found.push({name, its, first: index, last: index, map});
    }
    return found;
  }

  dispose(): void {
    const {gl} = this.context;
    this.deep.dispose();
    this.lit.dispose();
    for (const {texture, frame} of this.pictures) {
      gl.deleteTexture(texture);
      gl.deleteFramebuffer(frame);
    }
  }
}
