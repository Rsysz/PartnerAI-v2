# 交接：疊合換裝用的底層

2026-12-23 由使用者決定要做，交給 codex。Claude 不畫內衣，也不寫它的畫圖描述，所以這份文件只寫接口、範圍和驗收。底層長什麼樣子由使用者決定，程式只要求它不透明，而且蓋滿下面的範圍。

## 為什麼需要

現在換裝是整件替換：同一個部位換成另一張圖。換裙子時舊裙子完全消失，不會露出來。只穿聖誕外套、沒換裙子時，原本黑色短裙的裙擺會從外套兩側露出來，因為那條裙子還穿著。

改成一件件疊上去，就要能把裙子整件拿掉。拿掉後腰到大腿之間現在是空的，需要一個底層補滿。

## 現在的檔案

2026-12-23 晚上換成新的身體，角色是 `data/characters/毛衣短裙新版`。舊的 `毛衣短裙` 留著沒動，但不要再往上加衣服。

原畫 `painting.png` 是 1664×2432、白底。下表是 `layers/clean` 裡各圖層在原畫上的範圍（像素）。

| 圖層 | x | y |
|---|---|---|
| `topwear` 上衣 | 634–1035 | 416–835 |
| `bottomwear` 裙子 | 544–1117 | 773–1227 |
| `legwear` 絲襪 | 568–1102 | 1030–2079 |

由後往前的順序是 `legwear`、`shoes`、`neck`、`neckwear`、`bottomwear`、`topwear`。完整順序在 `config.json` 的 `assemble.plan`。

絲襪從 y 1030 開始，兩條腿分開。底層至少要從上衣下緣蓋到絲襪上緣，兩邊各多留約 40 像素重疊。跳躍時衣襬會抬高約 31 像素（在舊的身體上量的）。

## 已經畫好的聖誕裝

2026-12-23 起衣服由使用者接手。兩件衣服是照舊的身體畫的，換了身體以後位置對不上，要用 `dress 毛衣短裙新版` 重畫。原本的描述在各自的 `job.json`，可以直接拿來用。

| 資料夾 | 狀態 | 接著做 |
|---|---|---|
| `data/characters/聖誕外套` | 舊身體的原畫，白色毛邊的袖口重畫過 | 在新的身體上重畫，當作參考圖 |
| `data/characters/聖誕裙` | 舊身體的原畫和拆層 | 在新的身體上重畫，當作參考圖 |
| 鹿角和紅球耳環 | 新的身體已經有了，在「毛衣短裙新版」的 `extras/`，可以穿脫 | |

兩件都加上以後，在 `data/characters/毛衣短裙新版/extras/extras.json` 寫 `"costumes": {"santa": ["santa_coat", "santa_skirt", "antlers"]}`，再執行 `build 毛衣短裙新版`，就能一次換好整套。

只換上外套時，兩側會露出原本的黑色短裙。整套一起換就不會，因為裙子也換掉了。這一點只在平面的疊圖上看過，還沒在會動的骨架上驗收。

## 還缺的程式

1. **畫圖範圍**　`dressing.region(person, "skirt")` 從 y 904 開始，刻意留下原本的裙頭。底層要從腰部開始，所以需要一個新的部位，例如 `base`。加在 [dressing.py](../../partnerai/spine/production/dressing.py) 的 `CLOTHES` 和 `region()`。
2. **自己的位置**　rig-c 的替換組只能換掉現有的部位，不能多加一層。[extras.py](../../partnerai/spine/extras.py) 可以加新的 slot：`extras.json` 裡寫 `slot`、`bone`、`over` 和 `set`。編譯後的 slot 由後往前是 `thigh_r`、`shin_l`、`foot_l`、`thigh_l`、`neck`、`bottomwear`、`topwear`，所以 `over` 用 `thigh_l`，底層就會在裙子和上衣下面。`bone` 用 `turn_bottomwear_hip`，轉身時才會和裙子一起移動。這種圖片只跟著一根骨頭，不會隨腿彎，所以不要畫到大腿。
3. **平常就穿著**　`extras.add()` 只有在穿上某一組時才顯示圖片。底層要一直在，需要多一個選項。
4. **脫掉裙子**　`sets.json` 的一組可以寫 `"hides": ["bottomwear"]`，桌面端和檢查都已經支援。目前製作衣服的指令不會產生這種組合。

## 做衣服時的清理

[tidy.py](../../partnerai/spine/production/tidy.py) 會在修圖層之前，只留下 See-through 認得的衣服，其他地方換回她原本的畫。模型在外套下面多畫的裙子就是這樣拿掉的。舊衣服原本遮住、新衣服又沒蓋到的地方，用的是新畫的像素。有了底層以後，這些地方應該改用底層的畫。

## 製作指令

```powershell
npm run character -- dress 毛衣短裙新版 <名稱> <部位> "<描述>" --as <選單上的名稱>
npm run character -- run
npm run character -- pick <名稱> <編號>
npm run character -- run
```

長裙要加 `--hem knee`、`calf` 或 `ankle`，換顏色要加 `--tint`，說明在 [spine-production.md](spine-production.md#衣服)。

先在 `data` 的副本上試，用 `--data <資料夾>` 指定。不要自己執行 `approve` 或 `publish`，那要由使用者看過圖片再決定。

## 驗收

- 只穿外套、脫掉裙子時，兩側看不到黑色裙擺，腰到大腿之間沒有空洞。
- 穿回原本的短裙、黑色長裙和聖誕裙時，底層完全被蓋住，靜止、跳躍、鞠躬、跳舞和走路都一樣。
- 平常的樣子和加入底層以前逐像素相同，用 `npm run character -- review <版本>` 比對。
- `npm run verify` 全部通過，並替新的範圍和 slot 加上測試，寫法參考 [test_extras.py](../../tests/test_extras.py) 和 [test_tidy.py](../../tests/test_tidy.py)。
