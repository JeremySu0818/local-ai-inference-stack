# 服務維運

## 調整設定

[config/models.yaml](../config/models.yaml) 定義模型 ID、後端和各模型開放的 API。每個模型可用 `startup_timeout_seconds` 和 `stop_timeout_seconds` 設定啟停等待時間，預設分別為 600 秒和 30 秒。

| Router 設定 | 預設值 | 用途 |
| --- | --- | --- |
| `state_dir` | `state` | 日誌和 Router 鎖的目錄 |
| `queue_limit` | `1024` | 等候中的請求上限 |
| `request_timeout_seconds` | `3600` | 上游 HTTP 的讀取、寫入及連線池等待逾時，連線逾時固定 10 秒 |

以上預設來自 [config/router.yaml](../config/router.yaml)。模型設定檔可在與 `models` 同一層覆寫這三個值。`request_timeout_seconds` 的範圍是上游 HTTP 操作。等候佇列、模型啟動和 Qwen Image worker 推論各有自己的執行流程。

| 啟動環境變數 | 預設值 | 用途 |
| --- | --- | --- |
| `AI_ROUTER_CONFIG` | `config/models.yaml` | `setup.sh` 和 `start.sh` 讀取的模型設定檔 |
| `AI_ROUTER_HOST` | `0.0.0.0` | 監聽位址。設成 `127.0.0.1` 可僅接受本機連線 |
| `AI_ROUTER_PORT` | `9000` | 監聽埠 |
| `AI_ROUTER_GRACEFUL_SHUTDOWN_SECONDS` | `3700` | Uvicorn 關閉時等待請求結束的秒數 |

Router 的 API 路由沒有驗證機制。使用預設監聽位址時，能連到該埠的用戶端就能送出請求。修改設定後請重新啟動服務。

### 使用自訂模型清單

複製預設設定，將 `models` 清單縮減至所需的模型，再用同一份設定執行安裝和啟動。

```bash
cp config/models.yaml config/models.local.yaml
# 編輯 config/models.local.yaml，保留要使用的模型
export AI_ROUTER_CONFIG="$PWD/config/models.local.yaml"
./setup.sh
./start.sh
```

`setup.sh` 依清單決定要建置哪些引擎——llama.cpp、Edge0 與 Basalt 皆從上游原始碼編譯，見 [引擎版本與建置](#引擎版本與建置)——並準備列出的模型。新增模型或變更權重後，重新執行同一個安裝指令。若模型下載失敗，可依終端機印出的 `hf download` 指令重試，再執行 `./setup.sh`。模型權重繼續共用全域 Hugging Face 快取：llama.cpp 重用其中的 GGUF 檔案，Edge0 也可透過 `model_path` 使用現有權重目錄，Basalt 同樣重用其中的 `.basalt` 權重檔案。

## 排程管理

請求依到達順序排隊，並以模型 ID 指定要使用的模型。排程器按需載入模型，讓佇列中連續使用同一模型的請求共用已載入的模型。輪到不同模型時，排程器會等目前的推論完成，再卸載舊模型並載入下一個，讓多個模型輪流使用 GPU 顯存。

等待佇列的容量可調整。佇列已滿時，服務會拒絕新請求。

## 紀錄檔

Router 會將 API 存取紀錄同時印到終端機並寫入狀態目錄的 `access.log`（預設 `state/access.log`），包含時間、來源 IP、方法、路徑、狀態碼、耗時、模型 ID、請求 ID 和結果。每次啟動會清空前一次的存取紀錄。

透過 `./start.sh` 啟動時，終端機輸出也會寫入 `state/server.log`（使用自訂狀態目錄時會寫到該目錄），包含連線紀錄和後端診斷訊息。每次啟動清空，保留本次執行最近 100 萬行。

## 排查請求與啟動問題

`GET /health` 回傳 Router 的排程狀態。

| 欄位 | 意義 |
| --- | --- |
| `state` | `STOPPED`（未載入）、`STARTING`（載入中）、`READY`（就緒）、`DRAINING`（等待使用中的請求結束）、`STOPPING`（卸載中）或 `FAILED`（啟動或排程失敗） |
| `model` | 目前選中的模型，閒置且無模型時為 `null` |
| `active` | 已取得排程名額、尚未釋放的請求數 |
| `queued` | 等候中的請求數 |
| `accepting` | 排程器是否仍接受新請求。佇列剩餘容量可從 `queued` 和 `queue_limit` 判斷 |

用 `curl -i` 查看回應標頭，將 `X-Request-ID` 的值和 `access.log` 的 `request_id` 對照。收到 `503` 時，先讀取回應的 `error.message`。佇列已滿時可稍後重試，後端啟動失敗時可查 `server.log` 的啟動訊息，核對權重、顯存和啟動逾時設定。

同一個狀態目錄由 `router.lock` 保護。若啟動訊息指出目錄已被使用，先檢查既有 Router 是否仍在執行。`unclean` 記錄上次的 Router PID。該 PID 仍存活時 Router 會拒絕啟動，程序已退出時，Router 會在啟動期間清除過期記錄。

## 更新 Python 依賴

`setup.sh` 依照 `requirements/locked.txt` 安裝固定版本，鎖檔適用於 Linux x86-64、Python 3.12 和 CUDA 13.2。需要新增或調整 Python 依賴時，先修改 `requirements/base.txt` 或 `requirements/image.txt`，再於專案目錄更新鎖檔：

```bash
uv pip compile --torch-backend=cu132 --python-version 3.12 --python-platform x86_64-manylinux_2_28 --emit-index-url --no-annotate --no-header requirements/base.txt -o requirements/locked.txt
```

修改 requirements 後必須重新產生鎖檔，再執行 `./setup.sh` 安裝新的依賴版本。

## 引擎版本與建置

llama.cpp、Basalt 與 Edge0（含其 ggml 依賴）都由 `setup.sh` 從上游 Git repository 取得原始碼、在本機編譯，不再是預編譯發布套件或原始碼 tarball。版本由 [src/local_ai/backends/versions.env](../src/local_ai/backends/versions.env) 管理：

| 鍵 | 釘定的東西 |
| --- | --- |
| `LLAMA_CPP_REVISION` | llama.cpp（`llama-server`） |
| `LLAMA_CPP_COMMIT` | `LLAMA_CPP_REVISION` 這個 tag 鎖定到的完整 commit |
| `BASALT_REVISION` | Basalt（引擎、基準、視覺與伺服器） |
| `EDGE0_REVISION` | Edge0（`edge0-infer`、`edge0-strata`、`strata-vision`） |
| `EDGE0_COMMIT` | `EDGE0_REVISION` 這個 tag 鎖定到的完整 commit |
| `EDGE0_GGML_REVISION` | Edge0 的 ggml 依賴所用的 llama.cpp commit |

每個 `*_REVISION` 鍵接受 release tag 或完整 40 字元 commit hash，不接受浮動分支。Tag 釘定時，把 tag 指到的完整 commit 一併記在對應的 `*_COMMIT` 鍵：新安裝、清空快取或首次建置失敗後，setup 都建同一份原始碼，而且 commit 已在本機時完全不需要網路。上游日後移動同一個 tag，也不會無聲換版——建置用的還是鎖定的 commit，setup 有連網時會提示 tag 已移動。要跟隨新版本，就明確修改 versions.env（新的 tag 與它的 commit）；換 tag 時也可以先把對應的 `*_COMMIT` 留空，執行 `./setup.sh` 會透過網路解析並印出要填回的 commit。如果是 annotated tag（例如 `v1.1.1`），要記的是它指向的 commit（`git rev-parse <tag>^{}`），不是 tag 物件本身的 hash。完整 commit hash 釘定不需要 `*_COMMIT`：釘定值本身就是 commit。Edge0 的 ggml 依賴還必須與上游相容性一致：`EDGE0_GGML_REVISION` 要和該 Edge0 版本 `edge0-strata/third_party/ggml/VERSION.txt` 釘住的 commit 相同，不符時建置拒絕執行。

### 建置目錄與快取

每個引擎版本配置目錄：`$XDG_CACHE_HOME/local-ai-inference-stack/sources/<engine>/<revision>/`（預設 `~/.cache/local-ai-inference-stack/sources/…`），裡面包兩層：

- `builds/<key>/`：上游 checkout（detached HEAD，保留 `.git` 供版本識別）加上編譯產物。`<key>` 是建置識別的雜湊，涵蓋鎖定的 commit、依賴版本、所有影響產物的建置設定（含 CUDA toolkit、編譯器與 GPU 架構）、本地修補與工具鏈版本——不同設定與修補的產物各居其目錄，絕不共用。
- `published.json`：發布指標，記錄目前通過驗證、供 runtime 使用的 build key。

建置目錄完成後永不搬移：CMake cache、Python venv 與 RUNPATH 都 bake 了絕對路徑，搬移會直接弄壞產物；runtime 沿發布指標找到 canonical 目錄。每個建置目錄的 `.stack/build.json` 記錄 commit、組態雜湊與產物的 SHA-256/size。重複執行 `setup.sh` 時，可信的建置（build.json 與目前釘定相符、產物校驗通過、tree 只有預期的 patch 差異、依賴檢查通過）只重新發布指標就完成，不碰網路也不編譯。

產物損壞或遺失時，該建置目錄整個丟棄、從原始碼重建——增量建置不保證重新產生時間戳有效的損壞產物，所以損壞位元組絕不會被重新雜湊後當作正常；manifest 無效或屬於其他 commit 時同樣丟棄重建。Tree 漂移（非預期的修改）或依賴檢查失敗時，則在原地重設 tree、重跑建置步驟並重新標記。已發布的建置要重作時，先撤下發布指標，新產物通過驗證後才重新發布；重建失敗時，上一個成功發布的建置（若有）保持不變——建置中、失敗、中斷或損壞的產物絕不會被 runtime 視為可用。

編譯用 CMake 與 Ninja、Release build，並行數取自 `MAX_JOBS`（預設為 CPU 執行緒數）。Edge0 引擎的 GPU 架構用 `STRATA_CUDA_ARCHITECTURES` 指定；預設 `native` 會解析成本機 GPU 的實際運算能力並納入建置識別（架構改變就重建，不會重用舊產物）。llama.cpp 的產物驗證涵蓋 server 動態連結的建置內共享庫（Linux 預設建成共享庫，RUNPATH 位在 binary 旁邊）。Edge0 與 Basalt 在產物雜湊之外，還各自在發布前以 smoke import 檢查引擎/伺服器 `.venv` 的 Python 依賴（Basalt 的 `.venv` 由上游 `uv sync` 從 `pyproject.toml` 與 `uv.lock` 建立；Edge0 的由其 `requirements.txt` 建立）；環境損壞時，建置步驟會先丟棄再重建。Basalt 走上游原生 preset 流程（`cmake --preset release` 與 `cmake --build --preset release`），預設編譯所有模型架構。

### 版本切換與回滾

升級或回滾都是：改 versions.env 的鍵（或影響產物的組態），再執行 `./setup.sh`。舊建置目錄一律保留，切回去時只要改回鍵值重跑 setup，舊建置通過校驗就只是重新發布指標，不必重新編譯。執行時（router 與後端）只做路徑解析，不連網、不解析版本、不跑 git：發布指標指向的建置就用它；釘定版本連建置目錄都還沒有時，暫用舊版佈局的安裝目錄（例如 `~/.cache/local-ai-inference-stack/basalt-v0.7.1/`），讓遷移期間的服務不中斷；釘定版本已有目錄但沒有發布中的建置時，runtime 直接使用它自己的路徑明確失敗，絕不靜默改用其他版本。

### 引擎修補

Edge0 保留兩個本地修補，上游目前沒有等效功能。`src/local_ai/backends/edge0/patches/router-access-log.patch` 移除 `edge0-infer` 的逐請求紀錄輸出（Router 已自行鏡像並記錄該輸出）；它是標準 Git patch，上游程式移動、patch 無法套用時，建置會明確失敗，屆時更新 patch 或移動 `EDGE0_REVISION`。另一個是建置流程把視覺啟動設定（`strata-vision` 路徑、mmproj、CPU 執行緒數）寫入引擎啟動模板；此步驟可重複執行，結果納入建置識別。Patch 碰到的檔案（兩個 C++ 原始檔與兩個啟動模板）在 `edge0/build.py` 的 `DIRTY_ALLOWED` 中宣告，是 tree 唯一正當的漂移；其他任何修改都會觸發重設重建。Basalt 與 llama.cpp 不打 patch，tree 保持上游原樣。

## 開機自動啟動

請參閱 [systemd 與 tmux 設定指南](systemd.md)。
