# 安裝和更新

給 MUSE 照做。每一步失敗就停下來，把錯誤訊息原文告訴 Jack，不要自己繞過去。

## 需要什麼

- Python 3.12 以上，以及 `uv` 或 `pip`。先執行 `python3 --version` 和 `uv --version` 看有沒有。
- 和電腦在同一個 Tailscale 網路，裝置名稱是 `muse`。沒有連上就執行 `/opt/hatch/bin/tailscale up`，請 Jack 核准。不要執行 `tailscale down`，那會讓裝置要重新核准。

## 安裝

1. 把檔案放在 `~/workspace/skills/PartnerAI-v2`。舊版在 `~/workspace/skills/PartnerAI`，不要動它。
2. 在這個資料夾安裝套件：

   ```bash
   uv sync --locked --no-default-groups
   ```

   沒有 `uv` 就用 `python3 -m venv .venv && .venv/bin/pip install "pydantic>=2.10,<3" "websockets>=15,<17"`。
3. 向 Jack 要電腦的 Tailscale 位址，寫成 `data/config.toml`：

   ```toml
   pc = "100.64.0.2:8713"      # 電腦，port 和電腦的設定相同
   gate = "100.64.0.1:8712"    # 能叫醒電腦的 Mac。Jack 沒有給你位址就不寫這一行
   proxy_port = 3130           # MUSE 的對外代理要換到這個 port 才連得到 Tailscale
   ```
4. 請 Jack 打開電腦上的希亞，然後執行：

   ```bash
   .venv/bin/python -m partnerai.muse --data data sync
   ```

   報告的 `pc` 是 `connected` 就成功了。第一次連線可能要他在 MUSE 核准。
5. 告訴 Jack 會有下面兩個排程，各做什麼。他同意才用 `cron` 建立，已經有就更新。

   | 名稱 | 時間 | 內容 |
   |---|---|---|
   | `partnerai-sync` | 08:00 到 24:00，每 30 分鐘 | 用 PartnerAI Skill，照「排程執行時」的 `partnerai-sync` 做 |
   | `partnerai-morning` | 每天 09:30 | 用 PartnerAI Skill，照「排程執行時」的 `partnerai-morning` 做 |

6. 舊版還裝著的話，兩邊會各傳一次早安，也都會對「希亞」有反應。問 Jack 要不要停用舊版的 Skill 和它的排程 `partnerAI-morning`、`partnerAI-checkin`。他說好才停，不要刪除舊版的檔案。
7. 告訴 Jack 哪些完成、哪些跳過。

## 更新

電腦更新後，兩邊的技能清單可能不同，報告會說要先更新。拿到新的檔案後整份覆蓋，`data/` 留著，再做一次第 2 步和第 4 步。

## 連不上

| 報告說 | 檢查 |
|---|---|
| `pc` 是 `offline`，沒有 `problems` | 電腦睡著或希亞沒開。沒有急事時這樣是正常的 |
| `直連不通` | 電腦上的希亞有沒有開，`data/config.toml` 的位址和 port 對不對，兩邊的 Tailscale 有沒有連上 |
| `電腦拒絕了連線` | 請 Jack 核對電腦的 `muse_device`。它要和這台裝置在 Tailscale 的名稱一樣，先執行 `/opt/hatch/bin/tailscale status` 看名稱 |
| `找不到代理`、`代理不讓我連到電腦` | `echo $HTTP_PROXY $http_proxy` 看有沒有代理。沒有代理就拿掉 `proxy_port` 那一行再試一次，有的話就確認 port |
| `連不上 Mac` | Mac 有沒有開，`gate` 的位址對不對。沒有 Mac 就拿掉 `gate` 那一行 |
| `電腦叫不醒` | Mac 有沒有開，電腦是不是關機了 |
| `版本不同` | 照「更新」做 |
