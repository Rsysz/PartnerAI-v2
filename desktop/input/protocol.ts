/** A1 · Every line between Python and the desktop is checked against the shared schemas. */
import addFormats from 'ajv-formats';
import Ajv from 'ajv/dist/2020';
import fromDesktop from '../../shared/from-desktop.schema.json';
import toDesktop from '../../shared/to-desktop.schema.json';
import type {FromDesktop, ToDesktop} from '../contracts';

const ajv = new Ajv({strict: false});
addFormats(ajv);

/** Names the field and the rule, never the content. */
function checker<M extends {type: string}>(name: string, schema: {$defs: object}) {
  ajv.addSchema(schema, name);
  return (value: unknown): M => {
    const type = (value as M | null)?.type;
    const valid = typeof type === 'string' && Object.hasOwn(schema.$defs, type)
      ? ajv.getSchema<M>(`${name}#/$defs/${type}`)
      : undefined;
    if (!valid) throw new Error('unknown message');
    if (valid(value)) return value;
    const wrong = valid.errors?.[0];
    throw new Error(`${type}${wrong?.instancePath ?? ''}: ${wrong?.message ?? 'invalid'}`);
  };
}

const incoming = checker<ToDesktop>('to-desktop', toDesktop);
const outgoing = checker<FromDesktop>('from-desktop', fromDesktop);

export function parse(line: string): ToDesktop {
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    throw new Error('not JSON');
  }
  return incoming(value);
}

export function format(message: FromDesktop): string {
  return JSON.stringify(outgoing(message)) + '\n';
}
