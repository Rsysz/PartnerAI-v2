# 模組清單

每個架構節點放在哪些檔案、現在做得到什麼、還缺什麼。節點編號對應[架構基準 05](architecture.html)。在互動頁點選節點，可以看到它的邊界、沿用了舊版哪些部分，以及由哪個測試驗證。

程式碼不寫註解。名稱說明不了的理由在[數字和做法的理由](decisions.md)。

## 程式怎麼分

| 位置 | 內容 |
|---|---|
| [partnerai/core](../partnerai/core) | 只做判斷。時鐘、資料庫和模型都由外面傳進來，所以測試不必等待、連網或開視窗 |
| [partnerai/adapters](../partnerai/adapters) | 真正接觸外界的部分：SQLite、llama-server、Windows、git、WebSocket、手機通知 |
| [partnerai/skills](../partnerai/skills) | 一項技能一個檔案 |
| [app.py](../partnerai/app.py)、[muse.py](../partnerai/muse.py) | 電腦端和 MUSE 端的啟動入口。只有它們把零件組起來 |
| [partnerai/spine](../partnerai/spine) | 製作、檢查和發布角色版本 |
| [desktop](../desktop) | Electron 桌面端。[main.ts](../desktop/main.ts) 開視窗，[desk.ts](../desktop/desk.ts) 在 Python、視窗和角色之間轉達 |
| [shared](../shared) | 由 Python 產生的 JSON Schema，以及兩端測試共用的訊息樣本 |
| [character](../character) | 兩端共用的起始角色設定，以及畫她用的描述 |
| [muse](../muse) | 給 MUSE 的 Skill 說明、安裝步驟和打包程式 |
| [gate](../gate) | 放在 Mac 上的單一檔案，負責叫醒電腦 |

## 兩端共用

| 節點 | 檔案 | 做得到 | 還缺 |
|---|---|---|---|
| S0 技能定義 | [catalog.py](../partnerai/core/catalog.py)、[skills](../partnerai/skills/__init__.py) | 每項技能宣告執行端、輸入、結果、權限、核准規則和時限。這些內容的雜湊就是清單版本，兩端版本不同就不執行 | 其他技能，等架構圖裡的部分做完再加 |
| S1 行事曆 | [calendar.py](../partnerai/skills/calendar.py) | 把「明天」換成確切範圍和時區，只回傳問到的內容。沒有行程或被拒絕都會說清楚 | 接上真的行事曆 |
| S2 遊戲 | [game.py](../partnerai/skills/game.py)、[tictactoe.py](../partnerai/adapters/tictactoe.py) | 本機模型下井字棋。每一步先檢查，只送出一次，看到新局面才算數。可以用說的或從選單暫停、繼續、停止 | 用 Neuro 協定接真正的遊戲 |
| 電腦操作 | [opening.py](../partnerai/skills/opening.py)、[sound.py](../partnerai/skills/sound.py)、[condition.py](../partnerai/skills/condition.py)、[hands.py](../partnerai/adapters/hands.py) | 打開程式、資料夾和網址，搜尋，調音量，控制播放，讀電腦狀況。只開得了開始功能表裡的程式。你自己說的立刻做，MUSE 要求的先問你 | 關閉程式、管理視窗 |
| 代說一句 | [companion.py](../partnerai/skills/companion.py) | 使用者在電腦前時，MUSE 可以把一句話交給桌面上的她說 | |
| X1 任務交換 | [tasks.py](../partnerai/core/tasks.py)、[exchange.py](../partnerai/core/exchange.py) | 請求、進度、結果、暫停、取消和核准，兩個方向都能用。訊息留到對方確認或過期為止，失敗一定附原因 | |
| X2 記憶交換 | [records.py](../partnerai/core/records.py) | 新增、更正和撤回，較晚的更正生效。撤回後兩端都不留內容，舊副本也不會把它帶回來 | 從對話整理里程碑和偏好。電腦端目前只會由說的話建立待辦和事實 |
| X3 在場狀態 | [presence.py](../partnerai/core/presence.py) | 在電腦前、全螢幕或離開，持續一分鐘才改變，鎖定畫面算離開。兩端都知道哪個話題已經有人提過，MUSE 的報告會列出今天還沒提過的待辦 | |
| T1 直接連線 | [direct.py](../partnerai/adapters/direct.py)、[tailscale.py](../partnerai/adapters/tailscale.py) | 主要路線。只聽 Tailscale 位址，只接受設定檔指定的裝置。MUSE 連上後收完等著它的訊息才離開，斷線重連會補問未完成的任務。電腦沒開時，訊息留在寫的那一端 | 在真實 Tailscale 和 MUSE 的代理上試 |
| T2 中繼站 | [relay.py](../partnerai/adapters/relay.py) | 選用，兩端總是碰不到面時才需要。一端寫一個 git 分支，只讀對方的。每 30 秒看一次，有變動才寫。分支上是舊版的信箱就不覆寫 | 舊版在 MUSE 上拿不到 git 能用的權杖，要用的話得改走 GitHub 的 API |
| T3 喚醒電腦 | [gate/gate.py](../gate/gate.py)、[adapters/gate.py](../partnerai/adapters/gate.py) | MUSE 要電腦做事時，先請 Mac 叫醒電腦。Mac 上已經換成這一版，開機會自動執行 | 用真的 MUSE 從睡眠叫醒一次 |
| L3、M3 兩端入口 | [endpoint.py](../partnerai/core/endpoint.py)、[muse.py](../partnerai/muse.py)、[SKILL.md](../muse/SKILL.md)、[INSTALL.md](../muse/INSTALL.md) | 兩端用同一份程式。MUSE 端每次執行一個指令（`sync`、`play`、`say`、`note`、`change`、`drop`、`told`、`answer`、`calendar`），做完印出報告，不需要常駐。Skill 說明教 MUSE 怎麼看報告、兩個排程各做什麼。`npm run skill` 打包成一個檔案 | 安裝到 MUSE |

## 自主感知

| 節點 | 檔案 | 做得到 | 還缺 |
|---|---|---|---|
| P1 安排觀察 | [observing.py](../partnerai/core/observing.py) | 已載入的模型選擇下一個來源和時間，程式限制在 15 秒到 30 分鐘、每小時最多 60 張圖。沒有模型時照固定規則，也不會為此載入模型 | |
| P2 讀取來源 | [observing.py](../partnerai/core/observing.py)、[windows.py](../partnerai/adapters/windows.py)、[sources.ts](../desktop/input/sources.ts)、[eye.ts](../desktop/shell/eye.ts) | 每次讀取前後都核對授權和私人視窗清單。只擷取指定的那一個來源，圖片只留在記憶體，用完就丟 | 瀏覽器的網頁事件 |
| P3 解讀 | [observing.py](../partnerai/core/observing.py) | 模型只說出畫面的狀態，由程式和上次比較。原本在跑的事情結束了，才算新消息 | |
| P4 能不能打擾 | [policy.py](../partnerai/core/policy.py)、[phone.py](../partnerai/adapters/phone.py) | 提醒準時響。觀察要等專注結束、5 分鐘沒說話、距離上次 20 分鐘。說「安靜一點」就安靜兩小時。人不在時，提醒和結果改發到手機 | |
| P5 事件和計時 | [timers.py](../partnerai/core/timers.py)、[app.py](../partnerai/app.py)、[watching.py](../partnerai/skills/watching.py)、[programs.py](../partnerai/adapters/programs.py) | 提醒存在 SQLite，重開後照樣會響。換了程式就提早觀察，全螢幕 5 秒後讓出顯示卡。看著一個程式或下載直到結束，重開後接著看。命令列只留程式名和最多兩個像檔名或子指令的字 | 網頁事件 |

## 本機 Agent

| 節點 | 檔案 | 做得到 | 還缺 |
|---|---|---|---|
| L1 對話做事 | [commands.py](../partnerai/core/commands.py)、[app.py](../partnerai/app.py) | 執行句子裡的要求：提醒、待辦、記住、技能，再把真實結果交給她說 | |
| B1 輸入 | [intents.py](../partnerai/core/intents.py)、[words.py](../partnerai/core/words.py)、[hearing.py](../partnerai/core/hearing.py)、[stdio.py](../partnerai/adapters/stdio.py) | 規則辨認明確的要求，日期和時間由程式計算。使用者說的話和主動提議分開處理。錄音在 CPU 上轉成文字，之後和打字走同一條路。圖片只給模型看一次 | |
| B2 回合 | [turns.py](../partnerai/core/turns.py)、[dialogue.py](../partnerai/adapters/dialogue.py) | 一次一個回合，使用者可以插話。技能和換裝先做完再開口，她主動說話前會先通知桌面。看圖時先寫下看到什麼，那段文字留在對話裡，下一句才接得上 | |
| B3 回覆 | [turns.py](../partnerai/core/turns.py)、[speech.py](../partnerai/core/speech.py)、[acting.py](../partnerai/adapters/acting.py)、[touch.py](../partnerai/core/touch.py)、[shelf.py](../partnerai/adapters/shelf.py)、[voice.toml](../character/voice.toml) | 邊寫邊顯示文字。第一句寫完就翻成日文念出來，桌面播完一段才送下一段。語音失敗時文字照常。點擊的台詞做好一次就存在 `data/voice/lines` | |
| B4 本機記憶 | [database.py](../partnerai/adapters/database.py)、[recall.py](../partnerai/core/recall.py) | 一端一個 SQLite 檔，每個模組只寫自己的表。對話和心情留在本機。提到以前的事時，從原始對話找出那一段，索引只在記憶體裡 | |
| B5 模型排程 | [models.py](../partnerai/core/models.py)、[llama.py](../partnerai/adapters/llama.py)、[speech.py](../partnerai/adapters/speech.py)、[process.py](../partnerai/adapters/process.py) | 使用者優先，觀察立刻讓位。模型在 10500 MiB 內載入和卸載，閒置 10 分鐘就離開。語音可以和對話或視覺模型同時載入，辨識只用 CPU。製作角色時把整張顯示卡借出去，使用者一開口就收回來 | |
| B6 工具和核准 | [tools.py](../partnerai/core/tools.py)、[approvals.py](../partnerai/core/approvals.py) | 檢查工具、參數、權限和時限，只執行一次。核准綁定使用者看到的那段文字，電腦上 90 秒、手機上 10 分鐘後過期 | |
| B7 執行任務 | [tasks.py](../partnerai/core/tasks.py) | 和對話並行。每次狀態改變先存檔，重開後先查明中斷的那一步，不自動重做 | |

## 桌面

| 節點 | 檔案 | 做得到 | 還缺 |
|---|---|---|---|
| A1 輸入 | [input](../desktop/input)、[chat](../desktop/chat) | 打字、語音聊天、傳圖片、按 Esc 停止、選擇她可以看什麼、回答核准問題。麥克風只在要求時打開，她說話時會關上。圖片在聊天視窗裡縮小並轉成 JPEG，只留最近五張給你看 | |
| A2 角色控制 | [controller.ts](../desktop/character/controller.ts) | 點擊優先於對話，對話優先於待機。做不到的動作或搭配就不做，換裝後會告訴 Python 現在穿什麼 | |
| A3 播放 | [character](../desktop/character)、[library.ts](../desktop/shell/library.ts)、[pet](../desktop/pet) | Spine 4.3 動作、表情、換裝、頭髮物理和字幕。照頭的深度即時加上影子和髮光。依序播放她的聲音，嘴唇跟著音量張開，插話就立刻停。自動換上新發布的版本，載入失敗就保留原來的角色 | 官方 Spine 4.2 服裝 |
| A4 視窗和重啟 | [windows.ts](../desktop/shell/windows.ts)、[menu.ts](../desktop/shell/menu.ts)、[place.ts](../desktop/shell/place.ts)、[wander.ts](../desktop/shell/wander.ts)、[supervisor.ts](../desktop/shell/supervisor.ts)、[python.ts](../desktop/shell/python.ts)、[store.ts](../desktop/shell/store.ts) | 透明視窗、多螢幕、選單。她偶爾走幾步或站上最前面的視窗，跟她說「走一走」也會走。腳步和視窗的速度一致，離家最多 420 像素，你一有動作就停。Python 當掉時角色留在畫面上，重開後補送沒回答的那一句 | |

## 角色製作

用 `npm run character -- <指令>` 操作，流程見 [README](../README.md#製作並換上角色)。

| 節點 | 檔案 | 做得到 | 還缺 |
|---|---|---|---|
| C1 畫圖和來源 | [jobs.py](../partnerai/spine/production/jobs.py)、[painting.py](../partnerai/spine/production/painting.py)、[judging.py](../partnerai/spine/production/judging.py)、[dressing.py](../partnerai/spine/production/dressing.py)、[accessories.py](../partnerai/spine/production/accessories.py)、[hands.py](../partnerai/spine/production/hands.py)、[feet.py](../partnerai/spine/production/feet.py)、[comfy.py](../partnerai/adapters/comfy.py)、[making.py](../partnerai/skills/making.py)、[workshop.py](../partnerai/adapters/workshop.py) | 一個人畫四張，由視覺模型挑臉畫得最好的。衣服、頭上的配件、表情、手勢和光腳都在同一個人身上畫四張，由你挑。每一步都存檔，隨時可以停下再接著做。跟她說「開始做角色」就在背景做，由 B5 安排顯示卡 | 用說的訂新角色和衣服 |
| C2 拆層和綁骨 | [splitting.py](../partnerai/spine/production/splitting.py)、[parting.py](../partnerai/spine/production/parting.py)、[opening.py](../partnerai/spine/production/opening.py)、[tidy.py](../partnerai/spine/production/tidy.py)、[restore.py](../partnerai/spine/production/restore.py)、[depth.py](../partnerai/spine/production/depth.py)、[sides.py](../partnerai/spine/production/sides.py)、[anatomy.py](../partnerai/spine/production/anatomy.py)、[rigging.py](../partnerai/spine/production/rigging.py)、[rigc.py](../partnerai/spine/production/rigc.py) | 用 See-through 拆成圖層，修到疊回去和原圖一樣，量出頭的深度，替大角度轉頭補畫側面的頭髮，量出關節，再交給 rig-c/parts 編譯。衣服的圖先去掉模型多畫的東西。只加表情或衣服時，不重新檢查她本人的關節。失敗的步驟會換一張圖重來，最多三次 | 光腳的腳掌 |
| C2 建出版本 | [build.py](../partnerai/spine/build.py)、[relief.py](../partnerai/spine/relief.py)、[shape.py](../partnerai/spine/shape.py)、[eyes.py](../partnerai/spine/eyes.py)、[fingers.py](../partnerai/spine/fingers.py)、[legs.py](../partnerai/spine/legs.py)、[gestures.py](../partnerai/spine/gestures.py)、[book.py](../partnerai/spine/book.py)、[extras.py](../partnerai/spine/extras.py)、[covering.py](../partnerai/spine/covering.py)、[weights.py](../partnerai/spine/weights.py)、[validation.py](../partnerai/spine/validation.py) | 照量到的深度轉頭，並加上轉身和彎腰的立體感，讓手指、膝蓋和腳踝會彎，依手的位置露出手心或手背，寫入跳舞、揮手、比耶、比讚等二十三個動作和平常的小動作，讓外套跟著身體動。`extras/` 裡的手勢、鹿角和耳環直接加進骨架，不用重新編譯。同樣的來源得到同樣的版本，缺了零件會指出是哪一個 | |
| C3 人工檢查 | [review.py](../partnerai/spine/review.py)、[review](../desktop/review) | 用播放器畫出每個姿勢，標出和使用中版本的差別。也能開視窗親自試每個動作。核准只對這一個版本有效 | |
| D1、D2 版本庫 | [library.py](../partnerai/spine/library.py) | 清單的雜湊就是版本 ID。發布前重新核對每個檔案，一步切換，可以回到上一版 | |

## 開發規則

1. **訊息格式只改一個地方。** 修改 [contracts.py](../partnerai/core/contracts.py) 後執行 `npm run contracts`，JSON Schema 和 TypeScript 型別會跟著更新。新的桌面訊息要在 [shared/samples](../shared/samples) 加一份樣本，兩種語言的測試讀的是同一份。
2. **新增技能不用改其他模組的內部。** 在 `skills` 加一個檔案，宣告輸入、結果、執行端、權限和核准規則，再加進 [CATALOG](../partnerai/skills/__init__.py)，最後在啟動入口交給它需要的東西。在電腦上會改變外界的動作一律經過 B6。
3. **核心不碰外界。** [test_boundaries.py](../tests/test_boundaries.py) 檢查三件事：核心只匯入 Pydantic 和標準函式庫中不碰外界的部分、只有啟動入口能匯入連接器、沒有循環匯入。
4. **快速測試不等待。** Python 測試使用虛擬時鐘，等一小時的測試立刻完成。需要真實程序、網路連線、git 或 Electron 的測試要標上 `pytest.mark.integration`。
5. **角色測試用真實的 Spine。** Python 和桌面測試都用 `data/characters/毛衣短裙新版`。Python 測試只複製建置所需的檔案。桌面測試會重用建好的骨架，來源或建置程式改了才重建。角色資料不在 git 裡，沒有時會略過這些測試。
6. **改架構先問。** 程序邊界、狀態所有權、持久化格式、權限範圍和測試隔離方式，依 README 的[停下確認的條件](../README.md#停下確認的條件)處理。
