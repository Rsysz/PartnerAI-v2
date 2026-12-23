import {expect, it} from 'vitest';
import {round} from '../character/light';

const head = (right: [number, number], left: [number, number]) => ({
  findBone: (name: string) => {
    const at = name === 'eye_r' ? right : name === 'eye_l' ? left : null;
    return at && {appliedPose: {worldX: at[0], worldY: at[1]}};
  },
}) as never;
const twice = (x: number, y: number) => ({x: 2 * x, y: 2 * y});

it('puts the ball above the eyes, also when the head leans', () => {
  const level = round(head([-10, 100], [10, 100]), twice);
  expect(level.x).toBeCloseTo(0);
  expect(level.y).toBeGreaterThan(200);
  const lying = round(head([0, 90], [0, 110]), twice);
  expect(lying.x).toBeLessThan(0);
  expect(lying.y).toBeCloseTo(200);
  expect(lying.size).toBeCloseTo(level.size);
});

it('shades nothing without eyes', () => {
  expect(1 / round({findBone: () => null} as never, twice).size).toBeLessThan(1e-6);
});
