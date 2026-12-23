import type {MenuItemConstructorOptions as Item} from 'electron';
import type {Source, TaskView} from '../contracts';
import type {Desk} from '../desk';

export interface Shell {
  name: string;
  visible: boolean;
  screens: Source[];
  now: number;
  openChat(): void;
  toggle(): void;
  walkAbout(): void;
  pickWindow(): void;
  setOnTop(on: boolean): void;
  quit(): void;
}

const ACTIVITY: Source = {source_id: 'activity', kind: 'activity', label: '正在用的程式和視窗標題'};
const GAME_PERMISSION = 'game.control';
const FOCUS_MINUTES = [25, 50, 90];
const NAME_OF_CLOTHES: Record<string, string> = {
  coat: '外套', accessories: '配件', skirt: '裙子', dress: '洋裝', shoes: '鞋子', barefoot: '光腳',
  santa: '整套聖誕裝', santa_coat: '聖誕外套', santa_skirt: '聖誕裙', antlers: '鹿角和耳環',
};
const NAME_OF_STATE: Record<TaskView['state'], string> = {
  queued: '排隊中',
  waiting: '等待中',
  running: '進行中',
  paused: '暫停',
  completed: '完成',
  failed: '沒做成',
  cancelled: '取消了',
  uncertain: '不確定做完沒',
};
const SEPARATOR: Item = {type: 'separator'};

export function menu(desk: Desk, shell: Shell): Item[] {
  const {saved} = desk;
  const check = (label: string, checked: boolean, click: () => void): Item =>
    ({label, type: 'checkbox', checked, click});
  return [
    {label: `和${shell.name}聊天…`, click: shell.openChat},
    check('語音聊天（Ctrl+Alt+K）', desk.listening, () => desk.listen()),
    SEPARATOR,
    focus(desk, shell.now),
    {label: '任務', submenu: tasks(desk)},
    {label: '她可以看什麼', submenu: sources(desk, shell)},
    {label: '換裝', submenu: clothes(desk)},
    {label: '走一走', click: shell.walkAbout},
    SEPARATOR,
    {
      label: '設定',
      submenu: [
        check('主動跟我說話', saved.speakFirst, () => desk.set({speakFirst: !saved.speakFirst})),
        check('到處走走', saved.wander, () => desk.set({wander: !saved.wander})),
        check('用聲音說話', saved.speakAloud, () => desk.set({speakAloud: !saved.speakAloud})),
        check('可以替我操作遊戲', saved.permissions.includes(GAME_PERMISSION), () =>
          desk.set({permissions: saved.permissions.includes(GAME_PERMISSION) ? [] : [GAME_PERMISSION]})),
        check('保持在最上層', saved.onTop, () => shell.setOnTop(!saved.onTop)),
      ],
    },
    SEPARATOR,
    {label: shell.visible ? '隱藏' : '叫她出來', click: shell.toggle},
    {label: '結束', click: shell.quit},
  ];
}

function focus(desk: Desk, now: number): Item {
  if (desk.focusUntil === null) {
    const click = (minutes: number) => () => desk.focus(minutes);
    const choices = FOCUS_MINUTES.map((minutes) => ({label: `${minutes} 分鐘`, click: click(minutes)}));
    return {label: '陪我專心', submenu: choices};
  }
  const left = Math.max(1, Math.ceil((desk.focusUntil - now) / 60_000));
  return {
    label: `專心中（剩 ${left} 分鐘）`,
    submenu: [{label: '提早結束', click: () => desk.focus(null)}],
  };
}

function tasks(desk: Desk): Item[] {
  if (!desk.tasks.length) return [{label: '沒有任務', enabled: false}];
  return desk.tasks.map((task) => {
    const where = task.executor === 'muse' ? '，在 MUSE 那邊' : '';
    const note = task.note ? `：${task.note}` : '';
    const label = `${task.title}（${NAME_OF_STATE[task.state]}${where}）${note}`;
    if (['completed', 'failed', 'cancelled', 'uncertain'].includes(task.state)) {
      return {label, enabled: false};
    }
    const [other, action] = task.state === 'paused'
      ? ['繼續', 'resume'] as const
      : ['暫停', 'pause'] as const;
    return {
      label,
      submenu: [
        {label: other, click: () => desk.control(task, action)},
        {label: '取消', click: () => desk.control(task, 'cancel')},
      ],
    };
  });
}

function sources(desk: Desk, shell: Shell): Item[] {
  const {sources: granted, saved} = desk;
  const choice = (source: Source): Item => ({
    label: source.label,
    type: 'checkbox',
    checked: granted.has(source.source_id),
    click: () => {
      if (granted.has(source.source_id)) granted.revoke(source.source_id);
      else granted.grant(source);
    },
  });
  const known = [ACTIVITY, ...shell.screens];
  const others = granted.list.filter((s) => !known.some((k) => k.source_id === s.source_id));
  return [
    {
      label: '全部暫停',
      type: 'checkbox',
      checked: !saved.observe,
      click: () => desk.set({observe: !saved.observe}),
    },
    SEPARATOR,
    ...known.map(choice),
    ...others.map(choice),
    {label: '加一個視窗…', click: shell.pickWindow},
  ];
}

function clothes(desk: Desk): Item[] {
  const {outfits = [], worn = []} = desk.abilities ?? {};
  if (!outfits.length) return [{label: '這個角色沒有可以換的', enabled: false}];
  return outfits.map((name) => ({
    label: NAME_OF_CLOTHES[name] ?? name,
    type: 'checkbox',
    checked: worn.includes(name),
    click: () => desk.wear(name, !worn.includes(name)),
  }));
}
