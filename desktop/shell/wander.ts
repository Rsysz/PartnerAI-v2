import {clamp, LEAP_S, SCREEN_MARGIN, standableEdge, type Area, type Spot} from './place';

const MINUTE = 60_000;
const FARTHEST_FROM_HOME = 240;
const SHORTEST_WALK = 60;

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

function movedSinceLanding(box: Area, front: Area | null): boolean {
  return !front || Math.abs(box.x - front.x) + Math.abs(box.y - front.y)
    + Math.abs(box.width - front.width) + Math.abs(box.height - front.height) > 4;
}

export class Wander {
  private walkAt: number;
  private leapAt: number;
  private visit: Visit | null = null;
  private quietFrom: number | null = 0;

  constructor(now: number, private readonly random: () => number) {
    this.walkAt = now + this.minutes(2, 6);
    this.leapAt = now + this.minutes(4, 12);
  }

  next(now: number, world: World): Move | null {
    const {home, foot, front, walking} = world;
    const stop = walking ? {type: 'stop'} as const : null;
    const held = world.dragging || world.focus || world.hidden || world.leaping;
    const busy = held || world.busy || world.microphone || world.question || world.touching;
    if (busy) this.quietFrom = null;
    else this.quietFrom ??= now + 20_000;

    if (this.visit && (world.dragging || world.focus)) this.endVisit(now);
    if (held) return stop;
    if (this.visit && movedSinceLanding(this.visit.box, front)) {
      this.endVisit(now);
      return {type: 'leap', to: home};
    }
    if (this.quietFrom === null || now < this.quietFrom) return stop;
    if (!world.enabled) {
      if (this.visit) this.endVisit(now);
      return foot.x === home.x && foot.y === home.y ? stop : {type: 'leap', to: home};
    }
    if (this.visit && now >= this.visit.until) {
      this.endVisit(now);
      return {type: 'leap', to: home};
    }
    if (walking) return null;
    if (!this.visit && now >= this.leapAt) {
      const leap = this.leapOntoWindow(now, world);
      if (leap) return leap;
      this.leapAt = now + this.minutes(4, 12);
    }
    if (now < this.walkAt) return null;
    this.walkAt = now + this.minutes(2, 6);
    return this.strollFrom(foot, home, world.area);
  }

  private leapOntoWindow(now: number, {front, area, tall, foot, home}: World): Move | null {
    if (!front) return null;
    const edge = standableEdge(front, area, tall);
    if (!edge) return null;
    const x = clamp(foot.x, edge.left, edge.right);
    if (Math.abs(x - home.x) > FARTHEST_FROM_HOME) return null;
    this.visit = {box: front, edge, until: now + LEAP_S * 1000 + this.minutes(3, 8)};
    return {type: 'leap', to: {x, y: edge.y}};
  }

  private endVisit(now: number): void {
    this.visit = null;
    this.leapAt = now + this.minutes(4, 12);
  }

  private strollFrom(foot: Spot, home: Spot, area: Area): Move | null {
    if (!this.visit && Math.abs(foot.x - home.x) >= SHORTEST_WALK && this.random() < 0.5) {
      return {type: 'walk', to: home};
    }
    const left = Math.max(home.x - FARTHEST_FROM_HOME, this.visit?.edge.left ?? area.x + SCREEN_MARGIN);
    const right = Math.min(home.x + FARTHEST_FROM_HOME, this.visit?.edge.right ?? area.x + area.width - SCREEN_MARGIN);
    const step = Math.round(80 + this.random() * 180) * (this.random() < 0.5 ? -1 : 1);
    for (const distance of [step, -step]) {
      const x = clamp(foot.x + distance, left, right);
      if (Math.abs(x - foot.x) >= SHORTEST_WALK) return {type: 'walk', to: {x, y: foot.y}};
    }
    return null;
  }

  private minutes(low: number, high: number): number {
    return (low + this.random() * (high - low)) * MINUTE;
  }
}
