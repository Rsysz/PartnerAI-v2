import {Sheet, INK} from './sheet.mjs';

// ───────────────────────── 01 System overview ─────────────────────────
function system() {
  const s = new Sheet({
    key: 'system', w: 1600, h: 1360,
    title: 'PartnerAI v2 | MUSE and the local agent',
    desc: 'MUSE and the local PC each have an agent, a PartnerAI endpoint, a skill and tools. The two endpoints exchange tasks, memory and presence through shared interfaces. Messages travel over a direct link that MUSE opens, or wait in a relay until the other side runs. The PC does not open connections to MUSE. A skill contract says which side runs each skill. Dashed lines are planned or not connected yet. A panel lists the five decisions of 22 December 2026.',
  });
  s.header('SYSTEM OVERVIEW', 1, 'MUSE & the local PartnerAI agent',
    'Both agents start with the same character profile, develop independently and share approved facts and experiences.');

  const L = 54, M = 584, R = 1114, W = 432;
  const r1 = 190, r2 = 350, r3 = 814, r4 = 974, H = 118;
  s.panel(32, 132, 476, 978, 'purple', 'MUSE  /  Meta’s personal agent');
  s.panel(562, 132, 476, 978, 'blue', 'Shared interfaces');
  s.panel(1092, 132, 476, 978, 'teal', 'Local PC  /  PartnerAI');

  const side = {title: 23, body: 18, example: 17, first: 57, step: 23, last: 25};
  s.card({id: 'M1', x: L, y: r1, w: W, h: H, title: 'MUSE agent', status: 'external', size: side,
    body: ['Runs when the user chats or a schedule fires.', 'Keeps its own personality and memory.'], example: '“Play a round on my PC.”'});
  s.card({id: 'S0', x: M, y: r1, w: W, h: H, title: 'Skill contract', size: side,
    body: ['Says which side runs a skill, its inputs,', 'permissions and approval rule.'], example: 'skill_id  ·  executor  ·  catalog version'});
  s.card({id: 'L1', x: R, y: r1, w: W, h: H, title: 'Local agent', size: side,
    body: ['Handles chat and autonomous perception.', 'Runs a local skill or asks MUSE.'], example: 'Qwen3.5-9B  ·  authorized windows'});

  // Endpoints: three rows that line up with X1, X2 and X3.
  const rows = [422, 538, 654], bh = 104;
  s.card({id: 'M3', x: L, y: r2, w: W, h: 422, title: 'PartnerAI Skill', status: 'partly', size: {title: 23, first: 57},
    body: ['The MUSE half. A schedule checks the relay.'],
    inner: g => {
      g.box(L + 14, rows[0], W - 28, bh, 'Task journal', ['Requests sent to the PC and tasks', 'running here, each with its last status.']);
      g.box(L + 14, rows[1], W - 28, bh, 'Shared records', ['Facts and experiences MUSE may use.', 'Its own memory files stay untouched.']);
      g.box(L + 14, rows[2], W - 28, bh, 'Sent log', ['What MUSE already told the user, so', 'the PC does not say it again.']);
    }});
  s.card({id: 'L3', x: R, y: r2, w: W, h: 422, title: 'Local endpoint', size: {title: 23, first: 57},
    body: ['The PC half. Sheet 02 shows the details.'],
    inner: g => {
      g.box(R + 14, rows[0], W - 28, bh, 'Task runner', ['Checks sender, skill and permission.', 'The same task never runs twice.'], {id: 'B7'});
      g.box(R + 14, rows[1], W - 28, bh, 'Local memory', ['Private history and mood stay here. Shares', 'to-dos and milestones, asks for the rest.'], {id: 'B4'});
      g.box(R + 14, rows[2], W - 28, bh, 'Interruption policy', ['Decides when the character may speak.', 'Skips what MUSE already said.'], {id: 'P4'});
    }});

  s.cap('WHAT THE TWO SIDES EXCHANGE', M + 2, r2 + 27, 'blue');
  s.text('Same messages on both sides. No central server.', M + 2, r2 + 52, {cls: 'note'});
  const mid = {top: 29, first: 53, step: 21, last: 21};
  s.card({id: 'X1', x: M, y: rows[0], w: W, h: bh, title: 'Task exchange', pills: ['T1', 'T2'], size: mid,
    body: ['Request, progress, approval, pause, cancel', 'and result. A failure gives its reason.'], example: 'requester + task_id  ·  status  ·  reason'});
  s.card({id: 'X2', x: M, y: rows[1], w: W, h: bh, title: 'Memory exchange', pills: ['T2'], size: mid,
    body: ['Either side can correct or withdraw a fact.', 'Each agent interprets experiences itself.'], example: '“Interview on Friday”  ·  “First rig done”'});
  s.card({id: 'X3', x: M, y: rows[2], w: W, h: bh, title: 'Presence & initiative', pills: ['T1', 'T2'], size: mid,
    body: ['Where the user is and who has already spoken,', 'so only one side starts a conversation.'], example: 'active  ·  full screen  ·  away'});

  s.card({id: 'S1', x: L, y: r3, w: W, h: H, title: 'Calendar skill', status: 'partly', pills: ['S0'], size: side,
    body: ['Owns the lookup and validates the date.', 'Returns only the requested details.'], example: 'calendar.lookup  ·  MUSE'});
  s.card({id: 'M2', x: L, y: r4, w: W, h: H, title: 'MUSE tools', status: 'external', size: side,
    body: ['Use the account connected to MUSE.', 'Sentinel allows, refuses or asks the user.'], example: 'google_calendar  ·  list events'});
  s.card({id: 'S2', x: R, y: r3, w: W, h: H, title: 'Gameplay skill', status: 'partly', pills: ['S0'], size: side,
    body: ['Tracks the match, rules and legal moves.', 'Confirms each move and saves progress.'], example: 'game.play  ·  Local PC'});
  s.card({id: 'L2', x: R, y: r4, w: W, h: H, title: 'Local services', size: side,
    body: ['Read granted inputs and run inference.', 'Check actions before game or OS access.'], example: 'P2  ·  B5  ·  B6  /  Spine playback via A3'});

  s.text('Text inside a message is data. It cannot start a tool.', M + W / 2, 791, {cls: 'note', anchor: 'middle'});
  s.cap('HOW IT TRAVELS', M + 2, r3 + 18, 'gray');
  s.text('Arrows start at the side that connects.', M + W, r3 + 18, {cls: 'note', anchor: 'end'});
  const thin = {title: 19, body: 16, example: 15, top: 27, first: 48, step: 20, last: 19};
  const t = [846, 931, 1016];
  s.card({id: 'T1', x: M, y: t[0], w: W, h: 76, title: 'Direct link', status: 'partly', size: thin,
    body: ['MUSE opens it while the PC is awake.'], example: 'WebSocket over Tailscale  ·  tested on loopback'});
  s.card({id: 'T2', x: M, y: t[1], w: W, h: 76, title: 'Relay', status: 'partly', size: thin,
    body: ['Keeps messages until the other side runs.'], example: 'Two GitHub branches  ·  tested with local git'});
  s.card({id: 'T3', x: M, y: t[2], w: W, h: 76, title: 'Wake-up', status: 'partly', size: thin,
    body: ['An always-on Mac wakes the PC for MUSE.'], example: 'gate/gate.py  ·  tested on loopback'});

  // Agents look up the executor.
  s.arrow([[486, 249], [584, 249]], {color: 'purple', dash: true});
  s.arrow([[1114, 249], [1016, 249]], {color: 'teal'});
  // Down each side: agent, endpoint, skill, tools.
  const down = (x, y1, y2, color, label, dash) => {
    s.arrow([[x, y1], [x, y2]], {color, dash});
    s.cap(label, x + 16, (y1 + y2) / 2 + 5, color);
  };
  down(270, r1 + H, r2, 'purple', 'Uses the PartnerAI Skill', true);
  down(270, 772, r3, 'purple', 'Runs on MUSE', false);
  down(270, r3 + H, r4, 'purple', 'Reads with permission', true);
  down(1330, r1 + H, r2, 'teal', 'Starts or sends a task', false);
  down(1330, 772, r3, 'teal', 'Runs on the PC', false);
  down(1330, r3 + H, r4, 'teal', 'Checks each action', false);
  // The three exchanges, both ways.
  rows.forEach(y => {
    const c = y + bh / 2;
    s.arrow([[486, c - 13], [584, c - 13]], {color: 'purple'});
    s.arrow([[584, c + 13], [486, c + 13]], {color: 'teal'});
    s.arrow([[1016, c - 13], [1114, c - 13]], {color: 'purple'});
    s.arrow([[1114, c + 13], [1016, c + 13]], {color: 'teal'});
  });
  // Transports: who opens the connection.
  t.forEach((y, i) => {
    const c = y + 38;
    s.arrow([[508, c], [584, c]], {color: 'purple', dash: true});
    if (i === 1) s.arrow([[1092, c], [1016, c]], {color: 'teal', dash: true});
    else s.arrow([[1016, c], [1092, c]], {color: 'purple', dash: true});
  });

  // Examples and decisions.
  s.rect(32, 1126, 900, 184, {rx: 18, fill: '#111d2d'});
  s.text('DELEGATION EXAMPLES', 56, 1156, {cls: 'en', fill: '#9ddcdc', size: 14.5});
  [['Game', 'MUSE asks', 'T3 wakes the PC, S2 plays each move', 'MUSE gets the score'],
    ['Calendar', 'The PC asks', 'T2 holds it until MUSE runs S1', 'The PC gets 14:00'],
    ['To-do', 'User tells the PC', 'X2 shares “Interview on Friday”', 'MUSE sends a phone reminder'],
    ['Small talk', 'A schedule fires', 'X3 says the user is at the PC', 'The PC character says it'],
  ].forEach(([lead, a, b, c], i) => {
    const y = 1185 + i * 27;
    s.text(lead, 56, y, {cls: 'label', size: 16.5});
    s.text(a, 150, y, {size: 16}); s.text('→', 286, y, {fill: INK.gray, size: 17});
    s.text(b, 322, y, {size: 16}); s.text('→', 614, y, {fill: INK.gray, size: 17});
    s.text(c, 650, y, {size: 16});
  });
  s.text('Outside v2 for now:  MUSE room  ·  official Spine 4.2 outfits  ·  chat photos and clips  ·  image and voice jobs from MUSE', 56, 1294, {cls: 'note', size: 15});
  s.rect(948, 1126, 620, 184, {rx: 18, fill: '#111d2d'});
  s.text('DECISIONS', 972, 1156, {cls: 'en', fill: '#9ddcdc', size: 14.5});
  [['Requests', 'A MUSE schedule checks the relay, more than twice a day'],
    ['Relay', 'Two branches of a private GitHub repository'],
    ['Corrections', 'Both sides: to-dos, rules, follow-ups and deletions'],
    ['Sharing', 'To-dos and milestones by rule, everything else asks first'],
    ['Approval', 'On the device in use, one answer for one exact action'],
  ].forEach(([lead, text], i) => {
    const y = 1185 + i * 27;
    s.text(lead, 972, y, {cls: 'label', size: 16.5});
    s.text(text, 1084, y, {size: 16});
  });

  const y = 1338;
  s.arrow([[36, y - 5], [85, y - 5]], {color: 'purple'}); s.text('From MUSE', 92, y, {cls: 'note', size: 15});
  s.arrow([[190, y - 5], [239, y - 5]], {color: 'teal'}); s.text('From the PC', 246, y, {cls: 'note', size: 15});
  s.arrow([[352, y - 5], [396, y - 5]], {head: false}); s.text('Exists today, at least in part', 404, y, {cls: 'note', size: 15});
  s.arrow([[640, y - 5], [684, y - 5]], {head: false, dash: true}); s.text('Planned or not connected yet', 692, y, {cls: 'note', size: 15});
  s.pill('T1', 974, y - 17); s.text('Possible route', 982, y, {cls: 'note', size: 15});
  s.pill('S0', 1148, y - 17); s.text('Follows the skill contract', 1156, y, {cls: 'note', size: 15});
  return s;
}

// ───────────────────────── 02 Local runtime ─────────────────────────
function local() {
  const s = new Sheet({
    key: 'local', w: 1800, h: 1160,
    title: 'PartnerAI v2 | Autonomous perception, live interaction and tasks on the PC',
    desc: 'The Electron desktop hosts the window shell, input, character controller and player. The Python process holds two groups. The initiative group plans observations, checks sources, interprets samples, applies the interruption policy and collects events and timers. The local agent group routes input, coordinates turns, produces replies, schedules models, keeps memory, checks tool permissions and runs skills such as gameplay. Task remarks and reminders reach the character through the interruption policy. Dashed lines are planned or not connected yet.',
  });
  s.header('LOCAL RUNTIME', 2, 'Autonomous perception, live interaction & tasks',
    'Direct input stays responsive during inference. Observations, reminders and task remarks share one interruption policy.');

  const P = 92, PW = 364, c1 = 582, c2 = 981, c3 = 1380, W = 366, H = 118;
  s.panel(32, 132, 444, 970, 'rose', 'P  Initiative  /  Python');
  s.panel(560, 132, 1208, 290, 'blue', 'A  Desktop  /  Electron', 'Clicks and Stop work without waiting for Python.');
  s.panel(560, 516, 1208, 586, 'teal', 'B  Local agent  /  Python');

  const p = [190, 382, 574, 764, 955];
  s.card({id: 'P1', x: P, y: p[0], w: PW, h: H, title: 'Observation planner', pills: ['B5'],
    body: ['The model picks the next source and time.', 'Fixed rules take over without a model.'], example: 'Build window in 30 seconds'});
  s.card({id: 'P2', x: P, y: p[1], w: PW, h: H, title: 'Source access',
    body: ['Rechecks the grant on every read.', 'Skips windows on the private list.'], example: 'Window ID  ·  build-7'});
  s.card({id: 'P3', x: P, y: p[2], w: PW, h: H, title: 'Scene interpretation', pills: ['B5'],
    body: ['Text it reads cannot start a tool.', 'Stays quiet or proposes an interaction.'], example: 'Qwen3.5-9B + vision projector'});
  s.card({id: 'P4', x: P, y: p[3], w: PW, h: 140, title: 'Interruption policy', pills: ['X3'],
    body: ['Proposals wait for focus and cooldown.', 'Reminders always ring on time.', 'User away: sends a phone notice.'], example: 'Says once that the build is done'});
  s.card({id: 'P5', x: P, y: p[4], w: PW, h: H, title: 'Events & timers',
    body: ['Notices a new or full-screen program.', 'Keeps reminders without a loaded model.'], example: '“Your tea is ready” in 3 minutes'});

  // Desktop. The shell is a wide strip above the other three.
  const wide = c3 + W - c1;
  s.card({id: 'A4', x: c1, y: 190, w: wide, h: 82, title: 'Window shell & supervisor',
    inner: g => {
      g.text('Places the pet window on a monitor and shows the tray menu.', c1 + 470, 190 + 34);
      g.text('Restarts Python after a crash and sends the open turn again.', c1 + 470, 190 + 60);
    }, example: 'Up to 3 restarts in 5 minutes'});
  s.card({id: 'A1', x: c1, y: 286, w: W, h: H, title: 'Desktop input', status: 'partly',
    body: ['Takes text and approvals. Later: voice.', 'Owns source grants. Cancels at once.'], example: 'Electron  ·  desktopCapturer'});
  s.card({id: 'A2', x: c2, y: 286, w: W, h: H, title: 'Character controller',
    body: ['Checks each cue against the loaded rig.', 'Clicks first, then replies, then idle.'], example: 'CharacterCue → wave'});
  s.card({id: 'A3', x: c3, y: 286, w: W, h: H, title: 'Player & audio', status: 'partly', pills: ['D1'],
    body: ['Shows motion and captions. Later: speech.', 'Keeps the last working rig loaded.'], example: 'Spine 4.3  ·  WebGL'});

  // Agent rows.
  const b1 = 574, b2 = 756, b3 = 944, H3 = 140;
  s.card({id: 'B1', x: c1, y: b1, w: W, h: H, title: 'Input routing', status: 'partly', pills: ['B5'],
    body: ['Separates user input from proposals.', 'Later: turns speech into text on the CPU.'], example: 'qwen3-asr-0.6b  ·  CPU'});
  s.card({id: 'B2', x: c2, y: b1, w: W, h: H, title: 'Turn coordinator', pills: ['B5'],
    body: ['Owns each turn, its order and its end.', 'Sends cues to A2 and replies to B3.'], example: 'Qwen3.5-9B'});
  s.card({id: 'B3', x: c3, y: b1, w: W, h: H, title: 'Reply & speech', status: 'partly', pills: ['B5'],
    body: ['Shows the text while it is written.', 'Later: speaks the sentences in order.'], example: 'irodori-tts-v5-mf'});
  s.card({id: 'B5', x: c1, y: b2, w: W, h: H3, title: 'Model scheduler',
    body: ['User first, then tasks, then perception.', 'Loads and unloads models within 12 GB.', 'One queue for GPU work, one for CPU.'], example: 'llama-server  ·  speech  ·  ComfyUI'});
  s.card({id: 'B4', x: c2, y: b2, w: W, h: H3, title: 'Local memory', status: 'partly', pills: ['B5', 'X2'],
    body: ['Keeps private history and mood.', 'Shares by fixed rules or asks first.', 'Later: finds related memories.'], example: 'Qwen3-Embedding-0.6B'});
  s.card({id: 'B6', x: c3, y: b2, w: W, h: H3, title: 'Tool permissions',
    body: ['Checks the tool, arguments and expiry.', 'Asks on the device in use.', 'One approval covers one exact action.'], example: 'One move in a game'});
  s.card({id: 'B7', x: c1, y: b3, w: W, h: H3, title: 'Task runner', pills: ['X1'],
    body: ['Runs skills that outlast a chat turn.', 'Saves each step and survives a restart.', 'Never repeats an uncertain action.'], example: 'task-42  ·  SQLite journal'});
  s.card({id: 'S2', x: c2, y: b3, w: c3 + W - c2, h: H3, title: 'Gameplay skill', status: 'partly', pills: ['S0', 'B5'],
    body: ['A skill owns its state and its steps. One move runs in this order:'],
    inner: g => {
      const cw = 134, gap = (c3 + W - c2 - 38 - 5 * cw) / 4;
      ['Ask the game', 'Choose · B5', 'Check the rules', 'Act · B6', 'Confirm, save'].forEach((t, i) => {
        const x = c2 + 19 + i * (cw + gap);
        g.add('<g data-box="">').rect(x, b3 + 69, cw, 33, {rx: 8, fill: '#1b293b', stroke: '#33475f', sw: 1.2});
        g.text(t, x + cw / 2, b3 + 91, {size: 16, anchor: 'middle'}).add('</g>');
        if (i < 4) g.text('→', x + cw + gap / 2, b3 + 91, {fill: INK.amber, size: 16, anchor: 'middle'});
      });
    }, example: '“Good move!” goes to P5 as a remark'});

  // P: planned read, interpretation, proposal.
  const px = P + PW / 2;
  const v = (y1, y2, label) => { s.arrow([[px, y1], [px, y2]], {color: 'rose'}); s.cap(label, px + 16, (y1 + y2) / 2 + 5, 'rose'); };
  v(p[0] + H, p[1], 'Timer fires');
  v(p[1] + H, p[2], 'Local sample');
  v(p[2] + H, p[3], 'Optional proposal');
  v(p[4], p[3] + 140, 'Reminder or remark');
  s.arrow([[P, 646], [72, 646], [72, 272], [P, 272]], {color: 'rose'});
  s.cap('Replan', P + 4, 350, 'rose');
  s.arrow([[P, 1014], [50, 1014], [50, 234], [P, 234]], {color: 'rose'});
  s.cap('Event: check now', P + 4, 934.5, 'rose');
  // P to the desktop and the agent. Lanes in the gutter never cross.
  const pr = P + PW;
  s.arrow([[pr, 420], [500, 420], [500, 326], [c1, 326]], {color: 'rose'});
  s.arrow([[c1, 366], [526, 366], [526, 462], [pr, 462]], {color: 'blue'});
  s.cap('Read', 506, 316, 'rose'); s.cap('Sample', 484, 482, 'blue');
  s.arrow([[pr, 806], [500, 806], [500, 614], [c1, 614]], {color: 'rose'});
  s.cap('Proposal', 555, 604, 'rose', 'end');
  s.arrow([[pr, 990], [526, 990], [526, 852], [c1, 852]], {color: 'rose'});
  s.cap('Free GPU', 555, 842, 'rose', 'end');
  s.arrow([[c1, 1046], [pr, 1046]], {color: 'teal'});
  s.cap('Remarks', 519, 1036, 'teal', 'middle');

  // Desktop row and the messages between the two processes.
  s.arrow([[c1 + W, 345], [c2, 345]], {color: 'blue'});
  s.arrow([[c2 + W, 345], [c3, 345]], {color: 'blue'});
  s.arrow([[894, 404], [894, b1]], {color: 'blue'});
  s.cap('Input or cancel', 882, 474, 'blue', 'end');
  s.arrow([[928, 404], [928, b1]], {both: true});
  s.cap('Approval', 940, 474, 'gray');
  s.arrow([[1080, b1], [1080, 404]], {color: 'teal'});
  s.cap('Character cue', 1092, 474, 'teal');
  s.arrow([[1236, 404], [1236, b1]], {both: true});
  s.cap('Rig abilities', 1248, 463, 'gray'); s.cap('New-turn notice', 1248, 485, 'gray');
  s.arrow([[1480, b1], [1480, 404]], {color: 'teal'});
  s.cap('Captions', 1492, 474, 'teal');
  s.arrow([[1612, 404], [1612, b1]], {dash: true, both: true});
  s.cap('Audio', 1624, 463, 'gray'); s.cap('Playback status', 1624, 485, 'gray');
  s.arrow([[c3 + W, 231], [1784, 231], [1784, 548], [1768, 548]], {color: 'blue'});
  s.cap('Restart', 1776, 508, 'blue', 'end');

  // Agent rows and the shared call bus.
  s.arrow([[c1 + W, 633], [c2, 633]], {color: 'teal'});
  s.arrow([[c2 + W, 633], [c3, 633]], {color: 'teal'});
  const m1 = c1 + W / 2, m2 = c2 + W / 2, m3 = c3 + W / 2, bus = 724;
  s.arrow([[m1, bus], [m3, bus]], {color: 'teal', head: false, join: true});
  s.arrow([[m1, b1 + H], [m1, b2]], {color: 'teal'});
  s.arrow([[m2, b1 + H], [m2, b2]], {color: 'teal'});
  s.arrow([[m3, b1 + H], [m3, bus]], {color: 'teal', head: false, join: true});
  s.arrow([[m3, bus], [m3, b2]], {color: 'teal'});
  s.cap('Typed calls inside one process', (m1 + m2) / 2, bus - 9, 'teal', 'middle');
  const lane = (c1 + W + c2) / 2;
  s.arrow([[lane, bus], [lane, 920], [880, 920], [880, b3]], {color: 'teal'});
  s.cap('Start, pause, cancel', 868, 925, 'teal', 'end');
  s.arrow([[c1 + W, 1014], [c2, 1014]], {color: 'teal'});
  s.arrow([[m3, b3], [m3, b2 + H3]], {color: 'amber'});
  s.cap('Ask before acting', m3 + 14, 925, 'amber');

  const y = 1136, note = {cls: 'note', size: 15};
  s.text('Line colour shows the sender.', 36, y, note);
  s.arrow([[270, y - 5], [314, y - 5]], {head: false}); s.text('Exists today, at least in part', 322, y, note);
  s.arrow([[560, y - 5], [604, y - 5]], {head: false, dash: true}); s.text('Planned or not connected yet', 612, y, note);
  s.pill('B5', 880, y - 17); s.text('Uses a model through B5', 888, y, note);
  s.pill('X1', 1122, y - 17); s.text('Continues on sheet 01 or 03', 1130, y, note);
  s.pill('S0', 1382, y - 17); s.text('Follows the skill contract', 1390, y, note);
  return s;
}

// ───────────────────────── 03 Spine production ─────────────────────────
function spine() {
  const s = new Sheet({
    key: 'spine', w: 1600, h: 716,
    title: 'PartnerAI v2 | Spine production and asset library',
    desc: 'A source snapshot feeds layers and rigging, which writes a candidate version with its manifest. The hash of the manifest is the version. A person reviews that exact version. Publication accepts only the approved version and switches one pointer, keeping the previous version for rollback. The desktop player loads published versions. The MUSE room and the official Spine 4.2 outfits are outside v2 for now.',
  });
  s.header('SPINE PRODUCTION', 3, 'Spine production & asset library',
    'Every version is complete and unchangeable. Only the version that a person approved can go live.');

  const x = [54, 428, 802], W = 330, y1 = 190, y2 = 488, H = 140;
  s.panel(32, 132, 1122, 216, 'amber', 'C  Spine production  /  Python', 'Background jobs give way to the user at safe points.');
  s.panel(32, 430, 1122, 216, 'purple', 'D  Asset library  /  files on disk');
  s.panel(1200, 132, 368, 514, 'blue', 'A  Players');

  s.card({id: 'C1', x: x[0], y: y1, w: W, h: H, title: 'Source snapshot', status: 'partly', pills: ['B5'],
    body: ['Keeps the description, art and seed.', 'Goes on after any interruption.', 'Later: asks B5 for the GPU.'], example: 'WAI-17  ·  OpenPose'});
  s.card({id: 'C2', x: x[1], y: y1, w: W, h: H, title: 'Layers & rigging', status: 'partly', pills: ['B5'],
    body: ['Splits the art and binds the bones.', 'Adds depth, gestures and clothes.', 'Stops when a part is missing.'], example: 'See-through  ·  rig-c/parts'});
  s.card({id: 'C3', x: x[2], y: y1, w: W, h: H, title: 'Asset review',
    body: ['Draws every pose and marks changes.', 'A person checks seams and clipping.', 'The approval names one exact version.'], example: 'Raised arm  ·  bent elbow'});

  s.add('<g data-box="">').rect(x[0], y2, W, H, {rx: 14, fill: '#1b1930', stroke: '#4b3f6b', sw: 1.2});
  s.text('Inside one version', x[0] + 19, y2 + 31, {cls: 'label', fill: INK.purple, size: 19});
  s.text('skeleton.json  ·  skeleton.atlas', x[0] + 19, y2 + 58);
  s.text('skeleton.png  ·  sets.json', x[0] + 19, y2 + 80);
  s.text('manifest.json', x[0] + 19, y2 + 102);
  s.text('Beside it: pictures and the decision', x[0] + 19, y2 + 125, {cls: 'note'}).add('</g>');
  s.card({id: 'D1', x: x[1], y: y2, w: W, h: H, title: 'Manifest',
    body: ['Lists motions, outfits, checks, sources', 'and a hash for every file.', 'Its own hash is the version ID.'], example: 'version = sha256(manifest)'});
  s.card({id: 'D2', x: x[2], y: y2, w: W, h: H, title: 'Publication',
    body: ['Checks the approved version again.', 'Switches one pointer in a single step.', 'Can roll back to the previous version.'], example: 'current.json'});

  const ax = 1220, AW = 328;
  s.add('<g data-box="">').rect(ax, y1, AW, 82, {rx: 14, fill: '#151f2e', stroke: '#8fa6bf', sw: 1.7, dash: '8 6'});
  s.text('MUSE room', ax + 19, y1 + 33, {cls: 'label', size: 19}).text('Outside v2 for now. Plays Spine too.', ax + 19, y1 + 60).add('</g>');
  s.add('<g data-box="">').rect(ax, y1 + 98, AW, 82, {rx: 14, fill: '#151f2e', stroke: '#8fa6bf', sw: 1.7, dash: '8 6'});
  s.text('Official outfits', ax + 19, y1 + 131, {cls: 'label', size: 19}).text('Outside v2 for now. Use Spine 4.2.', ax + 19, y1 + 158).add('</g>');
  s.card({id: 'A3', x: ax, y: y2, w: AW, h: H, title: 'Player & audio', status: 'partly',
    body: ['Follows current.json by itself.', 'Swaps only after the new version', 'has loaded, or keeps the old one.'], example: 'Spine 4.3  ·  WebGL'});

  s.arrow([[x[0] + W, 260], [x[1], 260]], {color: 'amber'});
  s.arrow([[x[1] + W / 2, y1 + H], [x[1] + W / 2, y2]], {color: 'amber'});
  s.cap('Candidate version', x[1] + W / 2 + 14, 394, 'amber');
  s.arrow([[x[0] + W, 558], [x[1], 558]], {color: 'purple', head: false});
  s.arrow([[x[1] + W, 558], [780, 558], [780, 260], [x[2], 260]], {color: 'purple'});
  s.cap('To review', 792, 394, 'purple');
  s.arrow([[x[2] + W / 2, y1 + H], [x[2] + W / 2, y2]], {color: 'amber'});
  s.cap('Approved version ID', x[2] + W / 2 + 14, 394, 'amber');
  s.arrow([[x[2] + W, 582], [ax, 582]], {color: 'purple'});
  s.arrow([[x[2] + W, 534], [1177, 534], [1177, 231], [ax, 231]], {dash: true});
  s.arrow([[1177, 329], [ax, 329]], {dash: true, join: true});

  const y = 684, note = {cls: 'note', size: 15};
  s.text('Line colour shows the sender.', 36, y, note);
  s.arrow([[270, y - 5], [314, y - 5]], {head: false}); s.text('Exists today, at least in part', 322, y, note);
  s.arrow([[560, y - 5], [604, y - 5]], {head: false, dash: true}); s.text('Planned or not connected yet', 612, y, note);
  s.pill('B5', 880, y - 17); s.text('Uses a model through B5', 888, y, note);
  return s;
}

export const sheets = () => ({system: system(), local: local(), spine: spine()});
