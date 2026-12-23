/**
 * A3 · Shadows and scene light, added while she is drawn. Her pictures have even light, because a
 * painted shadow stays where it is while the hair above it moves.
 *
 * First the outlines go into a small picture: the fringe, the head and the whole figure. Then every
 * part is drawn as usual. A pixel of the face looks from its place towards the light. Where it finds
 * the fringe, it lies in the shadow. Neck, collar and back hair look for the head in the same way,
 * and the edge that finds nothing towards the light gets its shine.
 */
import {
  type ManagedWebGLRenderingContext, type SceneRenderer, Shader, type Skeleton,
} from '@esotericsoftware/spine-webgl';

export interface Light {
  /** Direction towards the light, as seen by the viewer. Up is positive. Its length does not matter. */
  x: number;
  y: number;
  /** 0 is no shadow, 1 the full one. */
  shade: number;
  /** Colour of the whole scene. White changes nothing. */
  tint: [number, number, number];
  /** Strength and colour of the shine along the edge that faces the light. */
  rim: number;
  glow: [number, number, number];
}

export const EVEN: Light = {x: -0.35, y: 1, shade: 0.75, tint: [1, 1, 1], rim: 0, glow: [1, 1, 1]};

const FACE = /^(face|eyewhite|iris|lash|mouth|brow|ear)(_|$)/;
const BELOW = /^(neck|topwear|neckwear|hair_back)(_|$)/;
const FRINGE = /^hair_front/;
const HEAD = /^(hair_front|face)/;
/** Shares of the height of the figure: how far a shadow falls on the face and below the head, how
 * soft it is, and how wide the shine is. */
const NEAR = 0.0065, FAR = 0.022, SOFT = 0.0022, EDGE = 0.0035;
/** What is left of red, green and blue in a full shadow. Skin gets warmer, never grey. */
const SKIN = [0.86, 0.66, 0.7], CLOTH = [0.7, 0.66, 0.76];

const VERTEX = `
attribute vec4 a_position; attribute vec4 a_color; attribute vec4 a_color2; attribute vec2 a_texCoords;
uniform mat4 u_projTrans; varying vec4 v_light; varying vec4 v_dark; varying vec2 v_at;
void main() { v_light = a_color; v_dark = a_color2; v_at = a_texCoords; gl_Position = u_projTrans * a_position; }`;
const OUTLINE = `
precision mediump float; uniform sampler2D u_texture; varying vec4 v_light; varying vec2 v_at;
void main() { gl_FragColor = vec4(texture2D(u_texture, v_at).a * v_light.a); }`;
const LIT = `
precision highp float;
uniform sampler2D u_texture; uniform sampler2D u_outlines;
uniform vec2 u_size; uniform vec2 u_reach; uniform vec2 u_edge; uniform float u_soft;
uniform vec3 u_from; uniform vec3 u_shade; uniform vec3 u_tint; uniform vec4 u_glow;
varying vec4 v_light; varying vec4 v_dark; varying vec2 v_at;
float covered(vec2 at) { return dot(texture2D(u_outlines, at / u_size).rgb, u_from); }
void main() {
  vec4 art = texture2D(u_texture, v_at);
  float a = art.a * v_light.a;
  vec3 rgb = ((art.a - 1.0) * v_dark.a + 1.0 - art.rgb) * v_dark.rgb + art.rgb * v_light.rgb;
  vec2 to = gl_FragCoord.xy + u_reach;
  float s = 0.0;
  for (int i = 0; i < 12; i++) {
    float turn = float(i) * 2.39996, far = sqrt((float(i) + 0.5) / 12.0) * u_soft;
    s += covered(to + far * vec2(cos(turn), sin(turn)));
  }
  rgb *= mix(vec3(1.0), u_shade, s / 12.0) * u_tint;
  float open = 1.0 - texture2D(u_outlines, (gl_FragCoord.xy + u_edge) / u_size).b;
  rgb += (vec3(a) - rgb) * u_glow.rgb * u_glow.a * open;
  gl_FragColor = vec4(rgb, a);
}`;

export class Lighting {
  light = EVEN;
  private readonly outline: Shader;
  private readonly lit: Shader;
  private readonly picture: WebGLTexture;
  private readonly frame: WebGLFramebuffer;
  private size = [0, 0];

  constructor(private readonly context: ManagedWebGLRenderingContext) {
    const {gl} = context;
    this.outline = new Shader(context, VERTEX, OUTLINE);
    this.lit = new Shader(context, VERTEX, LIT);
    this.picture = gl.createTexture();
    this.frame = gl.createFramebuffer();
  }

  /** Whether this skeleton has a head that can throw a shadow. */
  fits({slots}: Skeleton): boolean {
    return slots.some(({data}) => FRINGE.test(data.name)) && slots.some(({data}) => data.name === 'face');
  }

  /** `unit` counts pixels of the canvas per unit of the skeleton, and `figure` is her height. */
  draw(renderer: SceneRenderer, skeleton: Skeleton, unit: number, figure: number): void {
    const {gl} = this.context, {canvas, camera, batcher, skeletonRenderer} = renderer;
    const {x, y, shade, tint, rim, glow} = this.light, long = Math.hypot(x, y) || 1;
    const pass = (shader: Shader, first: number, last: number, more?: () => void) => {
      shader.bind();
      shader.setUniform4x4f(Shader.MVP_MATRIX, camera.projectionView.values);
      shader.setUniformi('u_texture', 0);
      more?.();
      batcher.begin(shader);
      skeletonRenderer.draw(batcher, skeleton, first, last);
      batcher.end();
      shader.unbind();
    };
    renderer.end();
    this.outlines(canvas.width, canvas.height);
    const groups = this.groups(skeleton);
    for (const [channel, test] of [[0, FRINGE], [1, HEAD], [2, /./]] as const) {
      gl.colorMask(channel === 0, channel === 1, channel === 2, false);
      for (const [first, last] of runs(skeleton, (name) => test.test(name))) pass(this.outline, first, last);
    }
    gl.colorMask(true, true, true, true);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);

    const far = (share: number) => (share * figure * unit) / long;
    for (const [kind, first, last] of groups) {
      pass(this.lit, first, last, () => {
        const reach = kind === 'face' ? NEAR : FAR, colour = kind === 'face' ? SKIN : CLOTH;
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.picture);
        gl.activeTexture(gl.TEXTURE0);
        this.lit.setUniformi('u_outlines', 1);
        this.lit.setUniform2f('u_size', canvas.width, canvas.height);
        this.lit.setUniform2f('u_reach', x * far(reach), y * far(reach));
        this.lit.setUniform2f('u_edge', x * far(EDGE), y * far(EDGE));
        this.lit.setUniformf('u_soft', SOFT * figure * unit * (kind === 'face' ? 1 : 2));
        this.lit.setUniform3f('u_from', kind === 'face' ? shade : 0, kind === 'below' ? shade : 0, 0);
        this.lit.setUniform3f('u_shade', colour[0]!, colour[1]!, colour[2]!);
        this.lit.setUniform3f('u_tint', ...tint);
        this.lit.setUniform4f('u_glow', ...glow, rim);
      });
    }
    renderer.begin();
  }

  /** Half the size is enough for soft shadows. */
  private outlines(width: number, height: number): void {
    const {gl} = this.context, w = Math.max(1, width >> 1), h = Math.max(1, height >> 1);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame);
    if (this.size[0] !== w || this.size[1] !== h) {
      gl.bindTexture(gl.TEXTURE_2D, this.picture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const side of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, side, gl.LINEAR);
      for (const way of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, way, gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.picture, 0);
      this.size = [w, h];
    }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  /** Neighbours in the drawing order that get their shadow from the same outline. */
  private groups(skeleton: Skeleton): ['face' | 'below' | '', number, number][] {
    const kind = (name: string) => (FACE.test(name) ? 'face' : BELOW.test(name) ? 'below' : '');
    const found: ['face' | 'below' | '', number, number][] = [];
    for (const {data} of skeleton.drawOrder.appliedPose) {
      const last = found.at(-1), its = kind(data.name);
      if (last?.[0] === its) last[2] = data.index;
      else found.push([its, data.index, data.index]);
    }
    return found;
  }

  dispose(): void {
    const {gl} = this.context;
    this.outline.dispose();
    this.lit.dispose();
    gl.deleteTexture(this.picture);
    gl.deleteFramebuffer(this.frame);
  }
}

/** Stretches of the drawing order whose slots all match, as the first and last slot of each. */
function runs(skeleton: Skeleton, test: (name: string) => boolean): [number, number][] {
  const found: [number, number][] = [];
  let open = false;
  for (const {data} of skeleton.drawOrder.appliedPose) {
    const fits = test(data.name);
    if (fits && open) found.at(-1)![1] = data.index;
    else if (fits) found.push([data.index, data.index]);
    open = fits;
  }
  return found;
}
