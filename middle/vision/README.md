# 目標定位工具與本機試驗

這個套件負責預訓練 detector 的推論、統一 box 輸出與離線選框試驗，不訓練分類模型。實際結果、七項交付與前後對照見 [本機試驗報告](../training/runs/detector_pilot_20261211/REPORT.md)；逐張視覺檢查見本機 [index.html](../training/runs/detector_pilot_20261211/index.html)。2026-12-11 checkpoint 將小型報告及 JSON／CSV 結果列入 Git 收錄範圍；權重、JPG 及 HTML 圖庫仍是本機產物。

最新決定：正式 CV 路徑先只整合 YOLO11n，候選框交由 Agent 協調選目標、裁切與分類；Grounding 暫不串入正式路徑，保留本次比較證據。Agent／網站整合尚未完成；沒有偵測框不等於照片品質差，不能只憑偵測信心要求補拍。整體 checkpoint 見[根 README](../README.md#2026-12-11-期末-checkpoint)。

輸入固定在 `training/runs/detector_pilot_20261211/` 的 `samples.json`、`annotations.json`、`protocol.json`。五類各六張原始 train 圖，seed=42；未使用分類保留 test。29 個參考框是 Codex 偵測前的暫定視覺標註，不是使用者獨立驗收的 ground truth；密集瓶罐堆保留為無單一參考目標的難例。

小型輸入另保存於可版本控管的 `pilot_cases_20261211.json`，沒有原圖或權重。需要重現時用 `--prepare --root training/runs/新的名稱` 建立全新輸入目錄，之後所有推論／報告命令加同一個 `--root`；已有資料夾即拒絕覆寫。這份 bundle 複用原本已在偵測前固定的內容，沒有在看到結果後改參考框。

```powershell
.\.venv\Scripts\python.exe -B -m unittest vision.test_detector_pilot -v
# 日後重現才需要此步；本次輸出已存在，不要覆寫：
.\.venv\Scripts\python.exe -B -m vision.detector_pilot --prepare --root training/runs/detector_reproduction
.\.venv\Scripts\python.exe -B -u -m vision.detector_pilot --model yolo
# 只有 YOLO 固定條件觸發後，才安裝 Grounding 依賴／下載單份權重並執行：
.\.venv\Scripts\python.exe -B -u -m vision.detector_pilot --model grounding
# 從既有預測重新整理報告／預覽，不重跑推論：
.\.venv\Scripts\python.exe -B -m vision.detector_pilot --report-only
```

每個模型的資料夾存在就拒絕覆寫；若失敗保留 `status.json`、`failure.txt`。重現新實驗要使用新輸出目錄並保留同一組來源／參考／protocol 指紋，不任意改框後覆蓋舊結果。

YOLO11n 使用官方 `v8.3.0` 資產，固定 Ultralytics 8.3.203；conf=0.25、NMS IoU=0.7、imgsz=640、FP32、batch=1。Grounding DINO Tiny 若觸發，使用官方 revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`、同一句 `bottle. cup. food container. takeout container.`、box=0.4／text=0.3、短邊640長邊至多960、原生 PyTorch kernel，不編譯 CUDA 擴充。

安裝沿用 `.venv`，使用試驗 `constraints.txt` 固定既有核心版本；YOLO 階段只安裝 requirements 前兩項，Grounding 觸發才安裝 Transformers。完整實際版本及新增套件見 environment_before/after 與 delivery.json。權重只存一份於 `.cache/detectors/`，Grounding 不同時下載 `.bin` 和 `.safetensors`。

這是本機 pilot 的可重現版本，遠端完整 VLM／LLM 系統會另做整體依賴相容性驗證。模型來源：[YOLO11 官方說明](https://docs.ultralytics.com/models/yolo11)、[官方 YOLO11n 資產](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)、[Grounding DINO Tiny 官方固定版本](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)。

評分分開列：所有提案中的最佳 IoU（事後上限）、模擬點選後的框 IoU、以及參考框 coverage。真正工具只會回傳 detector boxes，不會知道 IoU／coverage，因為部署時沒有參考答案。表中的像素幾何合格也不代表內部可見、殘留足以辨識。裁圖由程式完成，模型不負責保存裁切檔。

可清理：JPG 預覽、HTML 可由既有 cases.json 重建；模型快取可刪但再次推論須下載；安裝快取 `.cache/uv` 可清理但未來安裝須重下載。不要直接刪 `.venv` 裡的個別套件。原始資料、分類權重與先前實驗沒有刪除或覆寫。

## 本次完成狀態

2026-12-11 已完成兩模型各 30 張本機推論及逐張預覽檢視。YOLO 在瓶杯較好，Grounding 改善餐盒候選，但不全面取代 YOLO；最高分選框在堆疊場景仍可能選錯，不能當成已完成的 Agent。正式數字與限制以本次 REPORT.md 為準。

沿用原 `.venv` 共新增 27 個依賴套件，原有套件沒有升降版或移除；30 項回歸檢查（8 項 CV、6 項訓練、7 項評估、9 項原訓練測試）與 `uv pip check` 通過。本次新建 `.cache/uv` 安裝快取已透過 `uv --cache-dir .cache/uv cache clean` 清除，套件仍可載入；快取移除的 486.5 MiB 是目錄邏輯量，不代表等量實體磁碟釋放（uv 可能使用硬連結）。權重與已安裝套件保留供後續使用。

Ultralytics 初次因自訂設定父目錄未建立，將兩個小型設定檔放在根目錄 `Ultralytics/`；已將這兩檔移至試驗內 `ultralytics_settings/Ultralytics/` 並刪除空的根目錄資料夾，修正程式先建目錄，未刪除使用者原有檔案。Grounding 的 HF model card 範例與固定 Transformers 版本的參數名稱不同，已在推論前依實際簽名改用 `threshold`；推論後只調整 label 欄位存取以消除 API 警告，未改原始預測、門檻或參考框。
