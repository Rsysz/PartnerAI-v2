/** Python reads the same schemas and the same samples: see tests/test_contracts.py. */
import {readFileSync} from 'node:fs';
import {describe, expect, test} from 'vitest';
import given from '../../shared/samples/from-desktop.json';
import taken from '../../shared/samples/to-desktop.json';
import {target, types} from '../contracts.mjs';
import type {FromDesktop} from '../contracts';
import {format, parse} from '../input/protocol';

test('the generated types are current', async () => {
  expect(readFileSync(target, 'utf8')).toBe(await types()); // or run `npm run contracts`
});

describe('messages from Python', () => {
  test.each(taken.map((message) => [message.type, message] as const))('%s', (_, message) => {
    expect(parse(JSON.stringify(message))).toEqual(message);
    expect(() => parse(JSON.stringify({...message, schema_version: 2}))).toThrow('schema_version');
    expect(() => parse(JSON.stringify({...message, extra: 1}))).toThrow('additional properties');
  });

  test('a complaint names the rule and never the content', () => {
    const reply = {...taken[3], text: 7, secret: 'private words'};
    for (const line of [JSON.stringify(reply), '{"type":"private words"}', 'private words', '7']) {
      expect(() => parse(line)).toThrow(/^(?!.*private words)/);
    }
  });
});

describe('messages to Python', () => {
  test.each(given.map((message) => [message.type, message] as const))('%s', (_, message) => {
    expect(format(message as FromDesktop)).toBe(`${JSON.stringify(message)}\n`);
  });

  test('a mistake in the desktop never reaches the pipe', () => {
    const wrong = {schema_version: 1, type: 'UserInput', turn_id: '', text: 'hi'} as const;
    expect(() => format(wrong)).toThrow('UserInput/turn_id');
  });
});
