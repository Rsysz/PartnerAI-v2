# 交接：角色從原圖到會動的流程

給接手角色製作的人。指令和日常用法在 [README](../../README.md) 的「製作並換上角色」，這裡寫每一步的設定、為什麼這樣定、試過什麼不行，以及還沒做的。改流程時，這份文件要在同一次提交裡一起改。

最後更新：2026-12-23。

## 分工

- **動作**用 Live2D 式的 2.5D：平面圖層加上網格變形，做出轉頭、抬頭、眨眼和頭髮跟隨。執行時用 Spine 4.3。
- **光影**由 shader 在執行時加上。原圖用均勻的光，不帶投影，因為畫死的影子不會跟著頭髮移動，也換不了場景。

## 步驟

| 步驟 | 做什麼 | 產生的檔案 | 時間 |
|---|---|---|---|
| `paint` | 畫四張草稿，視覺模型挑臉。鞋底被畫面切掉的不用 | `paint/<種子>.png`（1040×1520） | 每張約 15 秒 |
| `finish` | 選中的草稿放大到 1664×2432 再細修一次，然後單獨重畫頭 | `painting.png`、`head.png`（1280×1280） | 約 1 分鐘 |
| `full`、`head` | See-through 各拆一次全身和頭。頭用 `head.png` 拆 | `layers/full`、`layers/head` | 各約 8 分鐘 |
| `plan` | 決定每個部位取自哪一次拆層 | `config.json` 的 `assemble.plan` | 幾秒 |
| `faces` | 每種表情畫一張、拆一次 | `alt/<表情>/` | 每種約 7 分鐘 |
| `touchup` | 修圖層，讓它們疊回去和原圖一樣 | `layers/clean` | 約 10 秒一份 |
| `assemble`、`propose`、`build`、`pack` | rig-c 組部件、放骨頭、編譯、排貼圖 | `out/` | 全部重算約 25 分鐘 |

`finish` 是 2026-12-23 加的。之前做的角色沒有 `head.png`，照舊從 `painting.png` 裁頭，不受影響。

## 原圖的設定

程式在 [painting.py](../../partnerai/spine/production/painting.py) 和 [portrait.py](../../partnerai/spine/production/portrait.py)。

| 設定 | 原因 |
|---|---|
| 頭端正、正面、左右對稱 | 往兩邊轉的幅度才會一樣，眼睛的線也是水平的 |
| 頭髮蓋住耳朵，兩邊都一樣 | 轉頭時不必憑空補出另一隻耳朵 |
| 均勻的光，負面描述寫 `cast shadow`、`sidelighting`、`shadow on face` | 影子交給 shader |
| 眉毛看得見、眼睛全開、嘴巴閉成一條線 | 每個五官都拆得出完整的一層 |
| 骨架姿勢縮成 95% | 原本的大小，8 張有 6 張鞋底被切掉。縮小後 6 張都完整 |
| 全尺寸再畫一次，強度 0.35 | 只放大的話，布料會留下小圖的髒斑 |
| 頭放大到 1280 重畫，強度 0.55 | 整張圖裡的頭只有約 330 像素高，睫毛和髮絲畫不清楚 |
| 重畫前先把遮住耳朵的那一半鏡射過去 | 生圖模型單靠文字畫不出對稱的頭髮 |
| 頭頂中央保留原畫，不鏡射 | 反光剛好在對稱軸上，會變成一顆菱形寶石 |
| 領子不重畫，取自沒有影子的那一半 | 一起重畫會變成偏紫，和毛衣不同色 |
| 痣用程式畫，寫在 `character/drawing.json` 的 `mole` | 寫在描述裡，模型會畫在另一邊或兩邊都畫 |

試過而不採用的：

- **描述加很重的權重**（`(…:1.3)`）：領子變成金屬，耳朵旁長出魚鰭。整張圖的描述不加權重，只有單獨畫頭時加。
- **在舊圖上修掉影子**：用重畫的方式，毛衣變紫色。用算的可以，但還會留一條細線。重新生圖比較乾淨。
- **`euler_ancestral` 取樣**：背景和領子的顏色不穩定。沿用 `dpmpp_2m`、20 步。

## 光影

程式在 [light.ts](../../desktop/character/light.ts)，由 [stage.ts](../../desktop/character/stage.ts) 的 `lighting.light` 設定，隨時可以改：

| 欄位 | 意思 |
|---|---|
| `x`、`y` | 光從哪個方向來，以看的人為準，向上是正的 |
| `shade` | 影子的深淺，0 到 1 |
| `tint` | 整個場景的顏色，白色等於不變 |
| `rim`、`glow` | 朝光那一側邊緣光的強度和顏色 |

做法是先把瀏海、頭和全身的輪廓畫進一張半尺寸的遮罩，再畫每個部位。臉上的像素朝光的方向找瀏海，脖子、領子和後髮找頭，找到就變暗。影子用的是當下的頭髮形狀，所以會跟著轉頭和飄動。

沒有用現成的 shader，因為找到的都綁在別的引擎：[URPSimpleGenshinShaders](https://github.com/NoiRC256/URPSimpleGenshinShaders) 是 Unity，[pixijs-light2d](https://www.pkgstats.com/pkg:pixijs-light2d) 是 PixiJS，[Live2DLighting](https://github.com/DenchiSoft/Live2DLighting) 要手繪法線圖。只參考「頭髮偏移後當成影子」的想法，沒有取用它們的程式碼。

## 參考專案

[LangCore Live2D Studio](https://github.com/Misakago/langcore-live2d-studio) 的動作是比較的標準。它的程式是 AGPL-3.0，角色是 CC BY-NC-ND 4.0，所以只學做法，**不能把它的程式碼、數值表或圖放進這個專案**。

## Claude 不做的部分

清單在 [README](../../README.md#claude-不做的部分)。疊穿用的底層另外交接在 [base-layer.md](base-layer.md)。
