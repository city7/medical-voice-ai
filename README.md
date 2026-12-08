# medical-voice-ai

在 `medical-voice-ai` 目錄下載[聯發科官方 Breeze-ASR-25 ONNX 模型](https://huggingface.co/MediaTek-Research/Breeze-ASR-25-onnx-250806)並執行下列指令。ASR 與說話者分離的模型都存放在 `../models/`。

```bash
uvx --from huggingface-hub hf download MediaTek-Research/Breeze-ASR-25-onnx-250806 \
  breeze-asr-25-half-encoder.int8.onnx \
  breeze-asr-25-half-decoder.int8.onnx \
  breeze-asr-25-half-tokens.txt \
  --local-dir ../models/asr/breeze-asr-25

uv run --no-sync app/test_asr.py ../storage/audio/deptconf-cmwsr4gq.wav --speakers 2
```

ASR 預設在 CPU 上使用 Breeze-ASR-25 INT8 ONNX 模型。說話者分離預設使用 CUDA 執行 Pyannote 語音分段和 ERes2Net 聲紋擷取，再由 CPU 分群。Jetson Thor 的專案環境需先安裝適用於 ARM64、`sm_110` 和機器上 CUDA 版本的 Sherpa-ONNX GPU 版本。`--no-sync` 會沿用這個環境中已安裝的套件。

Thor 的 CUDA 版 ONNX Runtime 在執行卷積時會載入 `libcudnn.so`。若系統缺少這個檔名，請從 NVIDIA 套件來源安裝 `libcudnn9-dev-cuda-13`。

加上 `--asr-provider cuda` 可要求以 CUDA 執行 Breeze-ASR-25。加上 `--diarization-provider cpu` 可改用 CPU 執行說話者分離。

所有音訊與影片格式（WAV、FLAC、OGG、MP3、M4A、AAC、MKV、AVI 等）皆統一透過 `imageio-ffmpeg`（備援系統 `ffmpeg`）解碼並轉換為 16 kHz 單聲道 WAV。需要轉檔時，程式會在原音檔旁寫入 `<音檔名>.converted.wav`。流程結束後會刪除此次建立的轉檔。若該檔名已存在，程式會報錯。

已裝好 CUDA 版 Sherpa-ONNX 的 Thor 專案環境，可用下列指令補裝轉檔依賴，再沿用 `uv run --no-sync` 執行。

```bash
uv pip install --python .venv/bin/python 'imageio-ffmpeg>=0.5.1'
```

`--speakers` 指定說話者人數，省略時由模型估算。`--threads` 指定各模型的 CPU 執行緒數，預設為 4。

終端機會即時顯示兩項工作的開始與完成。ASR 依已辨識的音訊比例回報進度，說話者分離會在語音分段後回報聲紋擷取進度，分群結束後才會顯示完成。

執行時會更新 `../storage/output/asr/<音檔名>.progress.json`。其中 `msg` 累積程式寫到 stdout 的進度與摘要，`progress` 是 0–100 的整數。若需轉檔，轉檔狀態、進度和實際耗時也會寫進 `msg`，此時整體 `progress` 維持 0。`conversion_time` 記錄轉檔耗時（秒，精度為毫秒），尚未取得結果時為 `null`，可直接使用的 WAV 為 `0.0`。ASR 占 26%，說話者分離占 74%，逐字稿成功寫入後才會顯示 100。

ASR 與說話者分離並行執行，兩者成功後才寫入 `../storage/output/asr/<音檔名>.json`。`speakers` 是偵測到的說話者人數，`audio_duration` 是音檔長度。`asr_time` 和 `diarization_time` 分別記錄各項工作從載入模型到完成推論的耗時。`inference_time` 是兩項工作並行執行的總耗時。時間欄位都以秒表示，精度為毫秒。`transcript` 收錄各說話區段，說話者編號從 0 開始，起訖時間採用 `MM:SS.mmm` 格式。

```json
{
  "speakers": 2,
  "audio_duration": 463.488,
  "asr_time": 24.686,
  "diarization_time": 66.614,
  "inference_time": 66.864,
  "transcript": [
    {"speaker": 0, "start": "00:00.000", "end": "00:11.759", "content": "說話內容"}
  ]
}
```

Breeze 以每段最多 25 秒的方式辨識長錄音。辨識片段按時間分給重疊最長的說話區段，沒有重疊時分給最近的區段。若辨識文字沒有可用的時間戳，或未偵測到任何說話區段，會保留文字，並將 `speaker` 設為 `null`。

## 擷取指定區段的聲紋

同時指定 `--start-time` 和 `--end-time` 可單獨擷取一段音訊的 ERes2Net 聲紋。時間可用秒數或 `MM:SS.mmm`，例如 `12.5` 或 `00:12.500`。此模式只將聲紋向量以 JSON 陣列輸出到 stdout。轉檔訊息會寫到 stderr，方便將 JSON 另存成檔案。

```bash
uv run --no-sync app/test_asr.py ../storage/audio/deptconf-cmwsr4gq.wav \
  --start-time 00:12.500 --end-time 00:18.000 > segment.embedding.json
```

可用 `--diarization-provider cpu` 指定 CPU 擷取聲紋，預設使用 CUDA。

## 啟動 FastAPI 服務

在 `medical-voice-ai` 目錄執行下列指令啟動 API 服務（預設監聽 `0.0.0.0:10001`）：

```bash
uv run --no-sync python -m medical_voice_ai.api
```

或使用 `uvicorn` 啟動：

```bash
uv run --no-sync uvicorn medical_voice_ai.api:app --host 0.0.0.0 --port 10001
```

**單一 worker 限制**：請勿使用 `uvicorn --workers <大於1的數字>` 啟動多個 API 程序。每個 API 程序都會各自啟動背景排程執行緒，且啟動時的 `initialize_queue()` 會在假設沒有其他程序同時接收上傳的前提下清理 `pending/` 中未完成的上傳；此外，佇列透過 `queue-scheduler.lock` 與 `queue-worker.lock` 維持單一任務序列執行，多開 API worker 可能造成啟動清理誤刪正在上傳的檔案或增加鎖競爭。
