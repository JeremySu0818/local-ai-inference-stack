# Local AI Inference Stack

針對搭載 **NVIDIA RTX PRO 4500** 的單機推論環境設計。透過同一個 OpenAI 相容 API，可使用本地模型進行對話、文字補全、Responses、圖片生成與編輯、文字轉向量。

## 快速開始

安裝需要 NVIDIA 驅動、CUDA Toolkit（含 `nvcc`）、C/C++ 編譯工具、`git` 和 `curl`；`uv`、CMake 和 Ninja 會由 `setup.sh` 自動安裝。llama.cpp、Basalt 與 Edge0 由 `setup.sh` 從上游 Git repository 取得原始碼並在本機編譯，版本釘在 [src/local_ai/backends/versions.env](src/local_ai/backends/versions.env)（見 [服務維運](docs/operations.md#引擎版本與建置)）。首次安裝會編譯三個引擎並下載依賴和已設定的模型，請預留磁碟空間與數十分鐘：模型權重（Qwen3.8-Flash-Next 約 123 GB、Edge0 145B 約 107 GB、Qwen4-35B-A3B-Fast 約 34 GB、Inkling 2 Mini 約 18 GB）之外，引擎原始碼與建置目錄各佔數 GB（XDG 快取下）。

在專案目錄執行安裝，完成後啟動服務。

```bash
./setup.sh
./start.sh
```

服務預設監聽 `0.0.0.0:9000`。在本機連線時，將用戶端的 API Base URL 設為 `http://127.0.0.1:9000/v1`。從區網內其他裝置連線時，將 `127.0.0.1` 換成主機 IP。

執行以下指令確認服務已啟動，並列出可用的模型 ID。

```bash
curl http://127.0.0.1:9000/health
curl http://127.0.0.1:9000/v1/models
```

## 預設模型

下表列出 [config/models.yaml](config/models.yaml) 隨附的 13 個模型。API 請求的 `model` 欄位使用表中的 ID，自訂設定啟動後則以 `/v1/models` 回傳的清單為準。

| 用途 | 模型 ID |
| --- | --- |
| 對話、文字補全、Responses | `gemma-4-E2B-it`、`gemma-4-E4B-it`、`Inkling-2-Mini`、`NVIDIA-Nemotron-3.5-Lightning-30B-A3B`、`Qwen3.5-0.8B`、`Qwen3.8-27B`、`Qwen3.8-Flash-Next`、`Qwen4-35B-A3B`、`Qwen4-35B-A3B-Fast`、`Qwen4-35B-A3B-UNCENSORED` |
| 對話、Responses | `Edge0-145B` |
| 圖片生成與編輯 | `Qwen-Image-2.1` |
| 文字轉向量 | `embeddinggemma-2` |

## 文件

| 主題 | 內容 |
| --- | --- |
| [使用 API](docs/api.md) | 測試對話、文字轉向量與圖片輸入 |
| [服務維運](docs/operations.md) | 模型與 Router 設定、排程、紀錄檔及依賴更新 |
| [推論後端](docs/backends.md) | llama.cpp、Edge0、Basalt、Qwen Image 與自訂 HTTP 服務的執行方式和設定 |
| [systemd 與 tmux](docs/systemd.md) | 開機啟動與查看服務輸出 |
