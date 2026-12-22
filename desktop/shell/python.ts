/** A4 · Runs `python -m partnerai.app` and turns its lines into messages. */
import {spawn, type ChildProcess} from 'node:child_process';
import {existsSync, openSync} from 'node:fs';
import {join} from 'node:path';
import {createInterface} from 'node:readline';
import {format, parse} from '../input/protocol';
import {BROKEN_SETTINGS, type Host} from './supervisor';

const MISSING = '找不到 Python 環境。請在 PartnerAI-v2 執行 uv sync --locked，再跟我說一句話';

export function python(root: string, data: string, log: (text: string) => void): Host {
  const program = join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  // Python logs by itself. This file only shows why it could not even start.
  const errors = openSync(join(data, 'logs', 'python.log'), 'w');
  return {
    now: Date.now,
    after(milliseconds, then) {
      const timer = setTimeout(then, milliseconds);
      return () => clearTimeout(timer);
    },
    start(on) {
      if (!existsSync(program)) {
        setImmediate(() => {
          on.message({schema_version: 1, type: 'Notice', level: 'problem', text: MISSING});
          on.exit(BROKEN_SETTINGS);
        });
        return {write() {}, hangUp() {}, kill() {}};
      }
      const child = spawn(program, ['-X', 'utf8', '-m', 'partnerai.app'], {
        cwd: root,
        env: {...process.env, PARTNERAI_DATA: data},
        windowsHide: true,
        stdio: ['pipe', 'pipe', errors],
      });
      ended(child, (code) => {
        log(`python ended with ${code}`);
        on.exit(code);
      });
      const {stdin, stdout} = child;
      if (!stdin || !stdout) throw new Error('no pipes'); // only the types allow it
      stdin.on('error', () => {}); // it is gone, and the exit tells the rest
      createInterface({input: stdout}).on('line', (line) => {
        try {
          on.message(parse(line));
        } catch (error) {
          log(`unreadable message from python: ${(error as Error).message}`);
        }
      });
      return {
        write(message) {
          stdin.write(format(message));
        },
        hangUp() {
          stdin.end();
        },
        kill() {
          child.kill();
        },
      };
    },
  };
}

/** Once, also when the program could not be started. The last lines have arrived by then. */
function ended(child: ChildProcess, then: (code: number | null) => void): void {
  let told = false;
  const tell = (code: number | null) => {
    if (!told) then(code);
    told = true;
  };
  child.on('error', () => tell(null));
  child.on('close', tell);
}
