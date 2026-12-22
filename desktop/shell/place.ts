/** A4 · Where the character stands. Only numbers, no window. The rules come from v1's life.js. */

/** The middle of the soles. A change of size then never moves the feet. */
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

const MARGIN = 50;
/** Seconds for one leap. */
export const LEAP = 0.7;

export const boundsAt = (foot: Spot, size: Size): Area => ({
  x: Math.round(foot.x - size.width / 2),
  y: Math.round(foot.y - size.height),
  width: Math.ceil(size.width),
  height: Math.ceil(size.height),
});

/** The nearest place on this screen where the whole height fits. */
export function onScreen(spot: Spot, area: Area, size: Size): Spot {
  const top = area.y + Math.min(size.height, area.height);
  return {
    x: clamp(spot.x, area.x + MARGIN, area.x + area.width - MARGIN),
    y: clamp(spot.y, top, area.y + area.height),
  };
}

/** Half behind the nearest edge while the user concentrates. Another screen blocks an edge. */
export function aside(rest: Spot, area: Area, areas: readonly Area[]): Spot | null {
  const edges = [area.x, area.x + area.width].filter((edge) => !areas.some((other) => {
    const beside = Math.min(Math.abs(other.x - edge), Math.abs(other.x + other.width - edge)) < 2;
    const level = other.y < area.y + area.height && other.y + other.height > area.y;
    const same = other.x === area.x && other.y === area.y;
    return !same && beside && level;
  }));
  const [nearest] = edges.sort((a, b) => Math.abs(a - rest.x) - Math.abs(b - rest.x));
  return nearest === undefined ? null : {x: nearest, y: rest.y};
}

/** On the way through a leap. `part` goes from 0 to 1. */
export function leaping(from: Spot, to: Spot, part: number): Spot {
  const high = 40 + Math.abs(to.y - from.y) * 0.15;
  return {
    x: from.x + (to.x - from.x) * part,
    y: from.y + (to.y - from.y) * part - 4 * high * part * (1 - part),
  };
}

const clamp = (value: number, low: number, high: number) =>
  Math.min(high, Math.max(low, value));
