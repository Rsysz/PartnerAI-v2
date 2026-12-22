/** A4 · When she takes a walk, visits the window in front or comes back home. */
import {clamp, LEAP, MARGIN, perch, type Area, type Spot} from './place';

const MINUTE = 60_000;
const REACH = 240;
const SHORTEST = 60;

export interface Attention {
  busy: boolean;
  microphone: boolean;
  question: boolean;
}

export interface World extends Attention {
  enabled: boolean;
  home: Spot;
  foot: Spot;
  area: Area;
  tall: number;
  front: Area | null;
  focus: boolean;
  dragging: boolean;
  touching: boolean;
  hidden: boolean;
  walking: boolean;
  leaping: boolean;
}

type Move = {type: 'walk' | 'leap'; to: Spot} | {type: 'stop'};

interface Visit {
  box: Area;
  edge: {left: number; right: number};
  until: number;
}

/** Always compare with the landing, so small changes cannot add up unnoticed. */
function moved(box: Area, front: Area | null): boolean {
  return !front || Math.abs(box.x - front.x) + Math.abs(box.y - front.y)
    + Math.abs(box.width - front.width) + Math.abs(box.height - front.height) > 4;
}

export class Wander {
  private walkAt: number;
  private leapAt: number;
  private visit: Visit | null = null;
  private resume: number | null = 0;

  constructor(now: number, private readonly random: () => number) {
    this.walkAt = now + this.minutes(2, 6);
    this.leapAt = now + this.minutes(4, 12);
  }

  next(now: number, world: World): Move | null {
    const {home, foot, front, walking} = world;
    const stop = walking ? {type: 'stop'} as const : null;
    const held = world.dragging || world.focus || world.hidden || world.leaping;
    const busy = held || world.busy || world.microphone || world.question || world.touching;
    if (busy) this.resume = null;
    else this.resume ??= now + 20_000;

    if (this.visit && (world.dragging || world.focus)) this.leave(now);
    if (held) return stop;
    // Even while speaking she needs something under her feet.
    if (this.visit && moved(this.visit.box, front)) {
      this.leave(now);
      return {type: 'leap', to: home};
    }
    if (this.resume === null || now < this.resume) return stop;
    if (!world.enabled) {
      if (this.visit) this.leave(now);
      return foot.x === home.x && foot.y === home.y ? stop : {type: 'leap', to: home};
    }
    if (this.visit && now >= this.visit.until) {
      this.leave(now);
      return {type: 'leap', to: home};
    }
    if (walking) return null;
    if (!this.visit && now >= this.leapAt) {
      const leap = this.land(now, world);
      if (leap) return leap;
      this.leapAt = now + this.minutes(4, 12);
    }
    if (now < this.walkAt) return null;
    this.walkAt = now + this.minutes(2, 6);
    return this.walk(foot, home, world.area);
  }

  private land(now: number, {front, area, tall, foot, home}: World): Move | null {
    if (!front) return null;
    const edge = perch(front, area, tall);
    if (!edge) return null;
    const x = clamp(foot.x, edge.left, edge.right);
    if (Math.abs(x - home.x) > REACH) return null;
    this.visit = {box: front, edge, until: now + LEAP * 1000 + this.minutes(3, 8)};
    return {type: 'leap', to: {x, y: edge.y}};
  }

  private leave(now: number): void {
    this.visit = null;
    this.leapAt = now + this.minutes(4, 12);
  }

  private walk(foot: Spot, home: Spot, area: Area): Move | null {
    if (!this.visit && Math.abs(foot.x - home.x) >= SHORTEST && this.random() < 0.5) {
      return {type: 'walk', to: home};
    }
    const left = Math.max(home.x - REACH, this.visit?.edge.left ?? area.x + MARGIN);
    const right = Math.min(home.x + REACH, this.visit?.edge.right ?? area.x + area.width - MARGIN);
    const step = Math.round(80 + this.random() * 180) * (this.random() < 0.5 ? -1 : 1);
    for (const distance of [step, -step]) {
      const x = clamp(foot.x + distance, left, right);
      if (Math.abs(x - foot.x) >= SHORTEST) return {type: 'walk', to: {x, y: foot.y}};
    }
    return null;
  }

  private minutes(low: number, high: number): number {
    return (low + this.random() * (high - low)) * MINUTE;
  }
}
