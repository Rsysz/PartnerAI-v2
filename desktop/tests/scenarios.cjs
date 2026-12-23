/** What tests/test_desktop.py lets the real program do. Each scenario is one run of it. */
const {deepEqual, equal, ok} = require('node:assert/strict');
const {existsSync, readdirSync, readFileSync, writeFileSync} = require('node:fs');
const {join} = require('node:path');
const {nativeImage, screen} = require('electron');

const COAT = '外套', ACCESSORIES = '配件';
/** Her height in pixels at zoom 1. */
const TALL = 480;

const clothes = (t) => t.checked('換裝').sort();
const problem = (t, start) => t.until(start, async () =>
  (await t.lines()).find(([who, text]) => who === 'problem' && text.startsWith(start)));

/** Words move her arm and change her clothes. So does the menu. */
exports.talk = async (t) => {
  const rest = await t.outline();
  deepEqual(await t.talk('嗨，wave'), [['me', '嗨，wave'], ['her', '收到「嗨，wave」']]);
  await t.until('her arm to go out', async () => (await t.outline()).left < rest.left - 25);

  const before = await t.picture();
  t.choose('換裝', COAT);
  await t.until('the coat', () => clothes(t).includes(COAT));
  ok(changed(before, await t.picture()) > 0.1, 'the coat is not visible');
  await t.talk('脫下外套');
  await t.until('no coat', () => !clothes(t).length);
  await t.talk('穿上外套，nod');
  await t.until('the coat again', () => clothes(t).includes(COAT));
  equal(t.sent.findLast(({type}) => type === 'cue').cue.animation, 'nod');
};

/** The share of her that looks different. */
function changed(before, after) {
  let covered = 0, different = 0;
  for (let y = 0; y < before.height; y += 2) {
    for (let x = 0; x < before.width; x += 2) {
      const a = before.at(x, y), b = after.at(x, y);
      if (a[3] < 128 && b[3] < 128) continue;
      covered++;
      if (Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]) > 90) different++;
    }
  }
  return different / covered;
}

/** Within a pixel, because Windows rounds on a scaled screen. */
const near = (seen, wanted) =>
  ok(seen.every((value, i) => Math.abs(value - wanted[i]) <= 1), `${seen} instead of ${wanted}`);

/** Only her body catches the mouse. She answers it, and is moved by it, without Python. */
exports.mouse = async (t) => {
  const {pet} = t, middle = Math.round(pet.getBounds().width / 2);
  /** From the soles (0) to the top of her head (1). */
  const at = (part, zoom = 1) => pet.getBounds().height - TALL * zoom * part;
  const touch = async (x, part) => {
    const before = t.heard.length;
    await t.click(x, at(part));
    return t.until('her answer', () =>
      t.heard.slice(before).find(({type}) => type === 'touched'))
      .then(({animation}) => animation);
  };
  await t.mouse('Moved', 3, at(0.5));
  await t.until('the mouse to pass beside her', () => pet.through === true);
  equal(await touch(middle, 0.9), 'tilt');
  equal(await touch(middle, 0.7), 'bounce');
  deepEqual(clothes(t), [COAT, ACCESSORIES].sort());
  const {left} = await t.outline(0.15, 0.2);
  equal(await touch(left + 8, 0.18), 'jump');

  // The wheel changes her size, but her feet stay.
  let old = pet.getBounds();
  await t.mouse('Moved', middle, at(0.6));
  await t.mouse('Wheel', middle, at(0.6), {deltaX: 0, deltaY: -100});
  await t.until('her to grow', () => pet.getBounds().height > old.height);
  const {x, y, width, height} = pet.getBounds();
  near([x + width / 2, y + height], [old.x + old.width / 2, old.y + old.height]);

  // Somebody carries her.
  old = pet.getBounds();
  const [grip, high] = [Math.round(old.width / 2), at(0.6, 1.1)];
  await t.mouse('Pressed', grip, high, {button: 'left', clickCount: 1});
  for (let step = 0; step <= 5; step++) {
    await t.mouse('Moved', grip - 6 - step, high, {button: 'left', buttons: 1});
    t.cursor.x -= 60;
    t.cursor.y -= 10;
  }
  await t.mouse('Released', grip - 12, high, {button: 'left', clickCount: 1});
  const place = pet.getBounds();
  near([place.x, place.y], [old.x - 360, old.y - 60]);

  // She steps aside while he concentrates, and comes back.
  t.choose('陪我專心', '25');
  await t.until('her to step aside', () => Math.abs(pet.getBounds().x - place.x) > 100);
  await t.wait(800);
  equal(pet.getBounds().y, place.y);
  t.choose('專心中', '提早結束');
  await t.until('her to come back', () => pet.getBounds().x === place.x);
  await t.wait(200);
  deepEqual(pet.getBounds(), place);

  const menu = await t.popup(() => t.click(grip, high, 'right'));
  ok(menu.items[0].label.startsWith('和'));
  t.tray.emit('click');
  equal(pet.isVisible(), false);
  t.tray.emit('click');
  equal(pet.isVisible(), true);

  // A second start only opens the chat of this one.
  await t.talk('嗨');
  t.chat.close();
  await t.until('no chat', () => !t.chat);
  equal(await t.again('--chat'), 0);
  await t.until('the chat', () => t.chat);
  await t.until('what was said', async () => (await t.lines()).length === 2);
  t.chat.close();
  await t.until('no chat', () => !t.chat);
  t.keys.get('Control+Alt+L')();
  await t.until('the chat by key', () => t.chat);
  writeFileSync(join(t.data, 'left.json'), JSON.stringify({place: pet.getBounds(), clothes: clothes(t)}));
};

/** The next start on the same data: as she was left, with the conversation in the chat. */
exports.next = async (t) => {
  const left = JSON.parse(readFileSync(join(t.data, 'left.json'), 'utf8'));
  deepEqual({place: t.pet.getBounds(), clothes: clothes(t)}, left);
  deepEqual(left.clothes, [COAT, ACCESSORIES].sort());
  deepEqual(await t.lines(), [['me', '嗨'], ['her', '收到「嗨」']]);
};

/** He gives her pictures in every way. She sees each one once, upright and small enough. */
exports.picture = async (t) => {
  /** `turned`: the camera was held upright, and only a mark in the file says so. */
  const give = (how, width, height, turned = false) => t.inside(t.chat, `(${async (how, width, height, turned) => {
    const canvas = Object.assign(document.createElement('canvas'), {width, height});
    canvas.getContext('2d').fillRect(0, 0, width / 2, height);
    let blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg'));
    if (turned) {
      const mark = [0xff, 0xe1, 0, 34, 0x45, 0x78, 0x69, 0x66, 0, 0, 0x4d, 0x4d, 0, 42, 0, 0, 0, 8,
        0, 1, 1, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0];
      blob = new Blob([blob.slice(0, 2), new Uint8Array(mark), blob.slice(2)], {type: 'image/jpeg'});
    }
    const data = new DataTransfer();
    data.items.add(new File([blob], 'picture.jpg', {type: 'image/jpeg'}));
    const about = {bubbles: true, cancelable: true};
    document.querySelector('textarea').dispatchEvent(how === 'paste'
      ? new ClipboardEvent('paste', {...about, clipboardData: data})
      : new DragEvent('drop', {...about, dataTransfer: data}));
  }})(...${JSON.stringify([how, width, height, turned])})`);
  const size = (where) => t.inside(t.chat, `(() => {
    const image = [...document.querySelectorAll('${where} img')].at(-1);
    return image?.complete && image.checkVisibility() ? [image.naturalWidth, image.naturalHeight] : [];
  })()`);
  const waiting = (...wanted) => t.until(`the preview of ${wanted}`, async () =>
    String(await size('#preview')) === String(wanted));

  await give('paste', 3200, 1000);
  await waiting(1600, 500);
  await t.inside(t.chat, "document.querySelector('#remove').click()");
  await waiting();
  await t.write('');
  deepEqual(await t.lines(), []);

  await give('drop', 400, 300, true);
  await waiting(300, 400);
  deepEqual(await t.talk(''), [['me', '看看這張圖'], ['her', '收到「看看這張圖」']]);
  deepEqual([await size('#preview'), await size('#log')], [[], [300, 400]]);

  const tools = t.chat.webContents.debugger, file = join(t.data, 'photo.png');
  writeFileSync(file, nativeImage.createFromBitmap(Buffer.alloc(80 * 60 * 4, 200), {width: 80, height: 60}).toPNG());
  tools.attach();
  tools.on('message', (_event, method, {backendNodeId}) => {
    if (method !== 'Page.fileChooserOpened') return;
    void tools.sendCommand('DOM.setFileInputFiles', {files: [file], backendNodeId});
  });
  await tools.sendCommand('Page.enable');
  await tools.sendCommand('Page.setInterceptFileChooserDialog', {enabled: true});
  await t.chat.webContents.executeJavaScript("document.querySelector('#choose').click()", true);
  await waiting(80, 60);
  await t.talk('這是什麼');
  await t.talk('謝謝');
};

/** The next day the words are left, and what she saw. */
exports.album = async (t) => {
  deepEqual(await t.lines(), [
    ['me', '看看這張圖（附了一張圖片：300 x 400）'], ['her', '收到「看看這張圖」'],
    ['me', '這是什麼（附了一張圖片：80 x 60）'], ['her', '收到「這是什麼」'],
    ['me', '謝謝'], ['her', '收到「謝謝」'],
  ]);
  equal(await t.inside(t.chat, "document.querySelectorAll('#log img').length"), 0);
};

/** She asks before a fact leaves the PC, and before anything without a permission happens. */
exports.question = async (t) => {
  const open = () => t.inside(t.pet, "document.querySelector('#ask').classList.contains('show')");
  await t.talk('記住，我不吃香菜');
  await t.until('the question', open);
  equal(await t.inside(t.pet, "document.querySelector('#ask .words').textContent"), '我不吃香菜');
  const press = async (button) => {
    await t.until('the buttons to work', () => t.inside(t.pet, `!document.querySelector('${button}').disabled`));
    const {x, y} = await t.inside(t.pet, `(() => {
      const {x, y, width, height} = document.querySelector('${button}').getBoundingClientRect();
      return {x: x + width / 2, y: y + height / 2};
    })()`);
    await t.click(Math.round(x), Math.round(y));
  };
  await press('#yes');
  await t.until('it to close', async () => !(await open()));
  equal(t.heard.findLast(({type}) => type === 'answer').approved, true);

  const tasks = () => t.entry('任務').submenu.items.map(({label}) => label);
  await t.talk('來玩一局 game.play');
  await problem(t, '還沒有「操作遊戲」的權限');
  deepEqual(tasks(), ['沒有任務']);
  t.choose('設定', '可以替我操作遊戲');
  await t.talk('再玩一局 game.play');
  await t.until('the end of the game', () => tasks().some((task) => task.includes('完成')), 60_000);
};

/** She strolls, stops when he speaks, and visits the window in front. Her home stays the same. */
exports.walk = async (t) => {
  const home = () => JSON.parse(readFileSync(join(t.data, 'desktop.json'), 'utf8')).foot;
  t.choose('設定', '主動跟我說話');
  const zero = await t.until('her place to be stored', home);
  const way = () => t.sent.findLast(({type}) => type === 'walk')?.way ?? 0;
  const arrived = (where) => t.until(`her at ${Object.values(where)}`, () => {
    const {x, y} = t.foot();
    return Math.abs(x - where.x) <= 1 && Math.abs(y - where.y) <= 1;
  });

  t.later(6);
  await t.until('her first step', way);
  const side = way();
  await t.wait(500);
  const from = t.foot().x, begin = performance.now();
  await t.wait(1000);
  const speed = side * (t.foot().x - from) / (performance.now() - begin) * 1000;
  ok(Math.abs(speed - 0.095 * TALL) < 5, `${speed} pixels in a second`);

  const interrupted = t.foot().x;
  await t.talk('嗨');
  equal(way(), 0);
  const stopped = t.foot();
  ok(side * (stopped.x - interrupted) < 0.095 * TALL, 'she went on while he spoke');
  await t.wait(400);
  deepEqual(t.foot(), stopped);
  deepEqual(home(), zero);

  const box = {x: Math.round(zero.x) - 200, y: Math.round(zero.y) - 130, width: 400, height: 120};
  t.python({type: 'FrontWindow', box: screen.dipToScreenRect(null, box)});
  await t.wait(300);
  t.later(12);
  await arrived({x: t.foot().x, y: box.y});
  deepEqual(home(), zero);
  t.python({type: 'FrontWindow', box: null});
  await arrived(zero);

  t.choose('設定', '到處走走');
  t.later(60);
  await t.wait(600);
  deepEqual([way(), home()], [0, zero]);
  await arrived(zero);
};

/** She is heard, he cuts in, and then they talk without the keyboard. */
exports.voice = async (t) => {
  const played = (state, from = 0) =>
    t.heard.slice(from).filter((message) => message.type === 'played' && message.state === state);
  const pieces = (from) => t.sent.slice(from).filter(({type}) => type === 'voice');
  const visible = (id) => t.inside(t.pet, `!document.querySelector('${id}').hidden`);
  const bubble = () => t.inside(t.pet, "document.querySelector('#bubble').textContent");

  // Nobody has clicked on her window yet, and still it may make a sound.
  const story = '今天發生了很多事情喔。我一件一件慢慢講給你聽。'.repeat(3);
  await t.write(story);
  await t.until('her first word', () => played('started').length);
  ok((await t.lines()).at(-1)[1].includes(story), 'the chat shows everything at once');
  const caption = await bubble();
  ok(caption && caption.length < story.length, 'the bubble shows what is heard');
  await t.until('the next piece', () => played('started').length > 1);
  equal(played('finished').length, 1);

  const {turn_id} = played('started')[0], from = t.heard.length;
  deepEqual((await t.talk('等一下')).at(-1), ['her', '收到「等一下」']);
  equal(played('failed').length, 0);
  ok(!played('started', from).some((message) => message.turn_id === turn_id), 'an old piece');
  await t.until('silence', () => played('finished', from).length === played('started', from).length);

  // A click is answered with a sound that was made in advance.
  await t.until('the lines to be stored', () => stored(t).length >= 18);
  const before = t.sent.length;
  await t.click(t.pet.getBounds().width / 2, t.pet.getBounds().height - TALL * 0.9);
  await t.until('her answer to the click', () => pieces(before).length, 1000);
  await t.until('her last word', () =>
    played('finished').some((message) => message.turn_id === pieces(before)[0].piece.turn_id));

  // The microphone opens only when he asks, closes while she speaks, and opens again.
  equal(await visible('#mic'), false);
  writeFileSync(join(t.data, 'heard.txt'), '你在做什麼');
  const count = (await t.lines()).length;
  t.keys.get('Control+Alt+K')();
  await t.until('the open microphone', () => visible('#mic'));
  await t.until('what he said', async () => (await t.lines())[count]);
  deepEqual((await t.lines())[count], ['me', '你在做什麼']);
  equal(await visible('#mic'), false);
  await t.until('her answer', async () => (await t.lines())[count + 1]?.[1] === '收到「你在做什麼」');
  await t.until('the microphone again', () => visible('#mic'));
  t.keys.get('Control+Alt+K')();
  await t.until('the closed microphone', async () => !(await visible('#mic')));
  const quiet = t.heard.length;
  await t.wait(2500);
  equal(t.heard.slice(quiet).filter(({type}) => type === 'heard').length, 0);

  t.choose('設定', '用聲音說話');
  const silent = t.sent.length;
  await t.talk('嗨');
  equal(pieces(silent).length, 0);
};

function stored(t) {
  const folder = join(t.data, 'voice/lines');
  return existsSync(folder) ? readdirSync(folder).filter((name) => name.endsWith('.wav')) : [];
}

/** Python dies. She stays on the screen, and the open sentence is still answered. */
exports.crash = async (t) => {
  const kill = () => t.children.at(-1).kill();
  const said = () => t.lines().then((lines) => lines.filter(([who]) => who === 'her').length);
  await t.talk('嗨');
  kill();
  await t.until('it to be noticed', async () => (await t.status()) === '正在啟動…');
  ok((await t.outline()).left > 0, 'she is gone');
  await t.until('Python again', async () => (await t.status()) === '');
  equal(t.children.length, 2);

  await t.write('慢慢說，這句講到一半會斷掉');
  await t.until('the first words', async () => (await said()) === 2);
  kill();
  await t.until('the third start', () => t.children.length === 3);
  await t.until('the whole answer', async () =>
    (await t.lines()).at(-1)[1] === '收到「慢慢說，這句講到一半會斷掉」');

  // Too often in five minutes: she says so and waits for him.
  kill();
  await t.until('the fourth start', () => t.children.length === 4);
  await t.until('Python again', async () => (await t.status()) === '');
  kill();
  await problem(t, '我這邊一直出錯');
  await t.wait(1500);
  equal(t.children.length, 4);
  deepEqual((await t.talk('還在嗎')).at(-1), ['her', '收到「還在嗎」']);
  equal(t.children.length, 5);
};

/** A new version appears while she is on the screen. A broken one never does. */
exports.publish = async (t) => {
  const {old, newer, broken} = JSON.parse(readFileSync(join(t.data, 'versions.json'), 'utf8'));
  const current = (version, previous) =>
    writeFileSync(join(t.data, 'library/current.json'), JSON.stringify({version, previous}));
  equal(t.version, old);
  t.choose('換裝', COAT);
  await t.until('the coat', () => clothes(t).includes(COAT));
  equal(await t.character('publish', newer), 0);
  await t.until('the new version', () => t.version === newer);
  deepEqual(clothes(t), [COAT]);

  current(broken, newer);
  await problem(t, '新版角色載入失敗');
  equal(t.version, newer);
  ok((await t.outline()).left > 0, 'she is gone');
  deepEqual((await t.talk('嗨，wave')).at(-1), ['her', '收到「嗨，wave」']);

  current(newer, old);
  equal(await t.character('rollback'), 0);
  await t.until('the old version', () => t.version === old);
};

/** She looks at one window that he chose, and forgets it when it closes. */
exports.look = async (t) => {
  const looks = () => t.heard.filter(({type}) => type === 'seen');
  await t.talk('嗨'); // while a model is loaded, she looks after 15 seconds instead of 10 minutes
  const other = t.other();
  let list;
  await t.until('the other window', async () => {
    list = await t.popup(() => t.choose('她可以看什麼', '加一個視窗'));
    return list.items.find(({label}) => label === 'PartnerAI test');
  });
  equal(looks().length, 0);
  list.items.find(({label}) => label === 'PartnerAI test').click();
  deepEqual(t.checked('她可以看什麼'), ['PartnerAI test']);
  const [{image, problem: trouble}] = await t.until('a picture', () => looks().length && looks());
  equal(trouble, null);
  const picture = nativeImage.createFromBuffer(Buffer.from(image, 'base64'));
  const {width, height} = picture.getSize();
  const [blue, green, red] = picture.crop({x: width >> 1, y: height >> 1, width: 1, height: 1}).toBitmap();
  for (const [seen, real] of [[red, 0x20], [green, 0x40], [blue, 0x60]]) ok(Math.abs(seen - real) < 12);

  other.kill();
  await t.until('her to forget it', () => !t.checked('她可以看什麼').length, 60_000);
  const count = looks().length;
  await t.wait(1000);
  equal(looks().length, count);
};
