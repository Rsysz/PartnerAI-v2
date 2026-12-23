import {
  AtlasAttachmentLoader, Color, GLTexture, ManagedWebGLRenderingContext, SceneRenderer,
  SkeletonJson, TextureAtlas, TextureFilter,
} from '@esotericsoftware/spine-webgl';
import type {Bundle} from '../bridge';
import {Chart} from './chart';
import {fixture} from './fixture';
import {Lighting} from './light';
import {Rig, type Frame} from './rig';

const BUILT_IN_OUTLINE: Frame = {center: 9, bottom: -56, width: 176, height: 164, figure: 160, reach: 88, rise: 164};
const ICE = new Color(0.83, 0.94, 1, 1);
const TEAL = new Color(0.25, 0.92, 0.8, 1);
const DARK = new Color(0.05, 0.13, 0.22, 1);
const COVERS_FROM_ALPHA = 40;

interface Actor {
  rig: Rig;
  tall: number;
  draw(renderer: SceneRenderer): void;
  dispose(): void;
}

export class Stage {
  actor: Actor | null = null;
  private readonly context: ManagedWebGLRenderingContext;
  private readonly renderer: SceneRenderer;
  readonly lighting: Lighting;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.context = new ManagedWebGLRenderingContext(canvas, {alpha: true, premultipliedAlpha: true});
    this.renderer = new SceneRenderer(canvas, this.context);
    this.lighting = new Lighting(this.context);
  }

  async load(bundle: Bundle | null, frame?: Frame): Promise<Rig> {
    const next = bundle ? await this.published(bundle, frame) : builtIn();
    try {
      next.rig.update(0);
      this.fitCamera(next, 1);
      next.draw(this.renderer);
    } catch (error) {
      next.dispose();
      throw error;
    }
    this.actor?.dispose();
    this.actor = next;
    return next.rig;
  }

  draw(delta: number, scale: number): void {
    const {actor, context: {gl}, canvas} = this;
    if (!actor) return;
    actor.rig.update(delta);
    this.fitCamera(actor, scale);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    actor.draw(this.renderer);
  }

  coversPoint(x: number, y: number): boolean {
    const {gl} = this.context, pixel = new Uint8Array(4);
    gl.readPixels(Math.round(x), this.canvas.height - Math.round(y), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return pixel[3]! > COVERS_FROM_ALPHA;
  }

  private fitCamera({rig: {frame}, tall}: Actor, scale: number): void {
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
      texture.setFilters(TextureFilter.MipMapLinearLinear, TextureFilter.Linear);
    } finally {
      URL.revokeObjectURL(url);
    }
    try {
      const loader = new AtlasAttachmentLoader(atlas);
      const rig = new Rig(new SkeletonJson(loader).readSkeletonData(skeleton), {...made, frame});
      const {reach, figure} = rig.frame;
      if (!(reach > 0 && figure > 0 && Number.isFinite(reach + figure))) throw new Error('no outline');
      const {lighting} = this, chart = Chart.of(rig.skeleton.data);
      return {
        rig,
        tall: 480,
        draw(renderer) {
          renderer.begin();
          if (chart) lighting.draw(renderer, rig.skeleton, chart);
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
  const rig = new Rig(data, {frame: BUILT_IN_OUTLINE});
  return {rig, tall: 240, draw: (renderer) => drawBuiltIn(renderer, rig), dispose() {}};
}

function drawBuiltIn(r: SceneRenderer, {skeleton}: Rig): void {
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
