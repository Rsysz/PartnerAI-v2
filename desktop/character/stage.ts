/** A3 · Draws the character with WebGL. A new one replaces the old one only when it is complete. */
import {
  AtlasAttachmentLoader, Color, GLTexture, ManagedWebGLRenderingContext, SceneRenderer,
  SkeletonJson, TextureAtlas, TextureFilter,
} from '@esotericsoftware/spine-webgl';
import type {Bundle} from '../bridge';
import {fixture} from './fixture';
import {Lighting} from './light';
import {Rig, type Frame} from './rig';

/** The outline of the built-in figure, which has no pictures to measure. */
const FIGURE: Frame = {center: 9, bottom: -56, width: 176, height: 164, figure: 160, reach: 88, rise: 164};
const ICE = new Color(0.83, 0.94, 1, 1);
const TEAL = new Color(0.25, 0.92, 0.8, 1);
const DARK = new Color(0.05, 0.13, 0.22, 1);
const SOLID = 40;

interface Actor {
  rig: Rig;
  /** Pixels from the soles to the top of the head, at zoom 1. */
  tall: number;
  draw(renderer: SceneRenderer): void;
  dispose(): void;
}

export class Stage {
  actor: Actor | null = null;
  private readonly context: ManagedWebGLRenderingContext;
  private readonly renderer: SceneRenderer;
  /** Where the light comes from. The scene may change it at any time. */
  readonly lighting: Lighting;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.context = new ManagedWebGLRenderingContext(canvas, {alpha: true, premultipliedAlpha: true});
    this.renderer = new SceneRenderer(canvas, this.context);
    this.lighting = new Lighting(this.context);
  }

  /**
   * Throws and keeps the old character when the new one is not usable. Measuring her takes most
   * of the time, so whoever loads the same one again may pass her `frame`.
   */
  async load(bundle: Bundle | null, frame?: Frame): Promise<Rig> {
    const next = bundle ? await this.published(bundle, frame) : builtIn();
    try {
      next.rig.update(0);
      this.size(next, 1);
      next.draw(this.renderer); // a broken mesh shows up here
    } catch (error) {
      next.dispose();
      throw error;
    }
    this.actor?.dispose();
    this.actor = next;
    return next.rig;
  }

  /** The canvas is as wide as the window. `scale` counts device pixels per unit of zoom. */
  draw(delta: number, scale: number): void {
    const {actor, context: {gl}, canvas} = this;
    if (!actor) return;
    actor.rig.update(delta);
    this.size(actor, scale);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    actor.draw(this.renderer);
  }

  /** Whether she covers this point. Only valid in the frame that was just drawn. */
  solid(x: number, y: number): boolean {
    const {gl} = this.context, pixel = new Uint8Array(4);
    gl.readPixels(Math.round(x), this.canvas.height - Math.round(y), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return pixel[3]! > SOLID;
  }

  private size({rig: {frame}, tall}: Actor, scale: number): void {
    const {canvas, renderer: {camera}} = this;
    const unit = frame.figure / (tall * scale);
    camera.setViewport(canvas.width * unit, canvas.height * unit);
    camera.position.set(frame.center, frame.bottom + (canvas.height * unit) / 2, 0);
  }

  private async published({atlas: text, texture, skeleton, ...made}: Bundle, frame?: Frame): Promise<Actor> {
    const atlas = new TextureAtlas(text);
    const [page] = atlas.pages;
    if (!page || atlas.pages.length > 1) throw new Error('expected one atlas page');
    const url = URL.createObjectURL(new Blob([texture as Uint8Array<ArrayBuffer>], {type: 'image/png'}));
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      const texture = new GLTexture(this.context, image, page.pma);
      page.setTexture(texture);
      // The figure is usually drawn at about a third of its size. Without mipmaps thin lines
      // flicker and the edges of the parts look jagged. The atlas asks for a plain filter.
      texture.setFilters(TextureFilter.MipMapLinearLinear, TextureFilter.Linear);
    } finally {
      URL.revokeObjectURL(url);
    }
    try {
      const loader = new AtlasAttachmentLoader(atlas);
      const rig = new Rig(new SkeletonJson(loader).readSkeletonData(skeleton), {...made, frame});
      const {reach, figure} = rig.frame;
      if (!(reach > 0 && figure > 0 && Number.isFinite(reach + figure))) throw new Error('no outline');
      const {lighting} = this, lit = lighting.fits(rig.skeleton);
      return {
        rig,
        tall: 480,
        draw(renderer) {
          renderer.begin();
          if (lit) lighting.draw(renderer, rig.skeleton, renderer.canvas.width / renderer.camera.viewportWidth, figure);
          else renderer.drawSkeleton(rig.skeleton);
          renderer.end();
        },
        dispose: () => atlas.dispose(),
      };
    } catch (error) {
      atlas.dispose();
      throw error;
    }
  }
}

function builtIn(): Actor {
  const data = new SkeletonJson(new AtlasAttachmentLoader(new TextureAtlas(''))).readSkeletonData(fixture);
  const rig = new Rig(data, {frame: FIGURE});
  return {rig, tall: 240, draw: (renderer) => robot(renderer, rig), dispose() {}};
}

function robot(r: SceneRenderer, {skeleton}: Rig): void {
  const at = (name: string) => skeleton.findBone(name)!.appliedPose;
  const body = at('body'), head = at('head'), elbow = at('elbow'), hand = at('palm');
  const {worldX: x, worldY: y} = body;
  const {worldX: hx, worldY: hy} = head;
  r.begin();
  r.circle(true, 0, -41, 12, DARK);
  r.rectLine(true, x, y, elbow.worldX, elbow.worldY, 10, TEAL);
  r.rectLine(true, elbow.worldX, elbow.worldY, hand.worldX, hand.worldY, 8, ICE);
  r.circle(true, hand.worldX, hand.worldY, 9, TEAL);
  r.circle(true, x - 32, y - 4, 9, TEAL);
  r.circle(true, x, y, 26, ICE);
  r.circle(true, x, y - 4, 8, TEAL);
  r.circle(true, hx, hy, 33, ICE);
  r.rectLine(true, hx - 12 * head.a, hy - 12 * head.c, hx + 12 * head.a, hy + 12 * head.c, 24, DARK);
  for (const sign of [-1, 1]) r.circle(true, hx + sign * 9 * head.a, hy + sign * 9 * head.c, 3, TEAL);
  r.end();
}
