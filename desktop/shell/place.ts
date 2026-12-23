import {HEIGHTS_PER_S, START_OR_STOP_S} from '../character/walking';

export interface Spot {
  x: number;
  y: number;
}

export interface Area extends Spot {
  width: number;
  height: number;
}

export interface Size {
  width: number;
  height: number;
}

export const SCREEN_MARGIN = 50;
export const LEAP_S = 0.7;

export const boundsAt = (foot: Spot, size: Size): Area => ({
  x: Math.round(foot.x - size.width / 2),
  y: Math.round(foot.y - size.height),
  width: Math.ceil(size.width),
  height: Math.ceil(size.height),
});

export function onScreen(spot: Spot, area: Area, size: Size): Spot {
  const top = area.y + Math.min(size.height, area.height);
  return {
    x: clamp(spot.x, area.x + SCREEN_MARGIN, area.x + area.width - SCREEN_MARGIN),
    y: clamp(spot.y, top, area.y + area.height),
  };
}

export function standableEdge(box: Area, area: Area, tall: number) {
  const {y} = box;
  if (y < area.y + tall + 90 || y > area.y + area.height - 80) return null;
  const left = Math.max(box.x, area.x) + 60;
  const right = Math.min(box.x + box.width, area.x + area.width) - 60;
  return right - left >= 80 ? {left, right, y} : null;
}

export function halfBehindNearestEdge(rest: Spot, area: Area, areas: readonly Area[]): Spot | null {
  const edges = [area.x, area.x + area.width].filter((edge) => !areas.some((other) => {
    const beside = Math.min(Math.abs(other.x - edge), Math.abs(other.x + other.width - edge)) < 2;
    const level = other.y < area.y + area.height && other.y + other.height > area.y;
    const same = other.x === area.x && other.y === area.y;
    return !same && beside && level;
  }));
  const [nearest] = edges.sort((a, b) => Math.abs(a - rest.x) - Math.abs(b - rest.x));
  return nearest === undefined ? null : {x: nearest, y: rest.y};
}

export function pointOfLeap(from: Spot, to: Spot, part: number): Spot {
  const high = 40 + Math.abs(to.y - from.y) * 0.15;
  return {
    x: from.x + (to.x - from.x) * part,
    y: from.y + (to.y - from.y) * part - 4 * high * part * (1 - part),
  };
}

export function pointOfWalk(from: number, to: number, tall: number, milliseconds: number) {
  const speed = HEIGHTS_PER_S * tall;
  const seconds = Math.abs(to - from) / speed;
  const rise = Math.min(START_OR_STOP_S, Math.sqrt(seconds * START_OR_STOP_S));
  const stop = Math.max(rise, seconds);
  const time = milliseconds / 1000, left = stop + rise - time;
  const way = Math.sign(to - from);
  const ramp = (t: number) => way * speed * t * t / (2 * START_OR_STOP_S);
  if (left <= 0) return {x: to, stopping: true};
  if (time >= stop) return {x: to - ramp(left), stopping: true};
  const distance = time < rise ? ramp(time) : way * speed * (time - rise / 2);
  return {x: from + distance, stopping: false};
}

export function goalWhenStopping(from: number, to: number, tall: number, milliseconds: number): number {
  const time = milliseconds / 1000, way = to - from;
  const slowed = HEIGHTS_PER_S * tall * time * Math.min(1, time / START_OR_STOP_S);
  return from + Math.sign(way) * Math.min(Math.abs(way), slowed);
}

export const clamp = (value: number, low: number, high: number) =>
  Math.min(high, Math.max(low, value));
