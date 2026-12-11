# 本機容器偵測試驗交付

更新：2026-12-11T17:28:33.188010+08:00

## 1. 工作摘要

固定五類容器各 6 張、共 30 張 canonical original train 圖片，未使用分類模型的 val/test 或生成圖片。29 張在偵測前指定一個暫定參考目標；1 張密集瓶罐堆不適合可靠指定單一目標，保留並標記，不替換成容易案例。
完整對照圖見 index.html。這是小規模可行性試驗，不是正式偵測 benchmark；尚未整合 LLM/Agent 或網站。

## 2. 修改紀錄

- 新增 vision 套件：detector_pilot.py（推論、定位幾何評分、框選與報告）、test_detector_pilot.py（幾何與點選測試）、requirements.txt、README.md、__init__.py，以及可版本控管的 pilot_cases_20261211.json（固定小型案例與參考框，不含圖片或權重）。更新根與 training README 入口。
- 在原 .venv 新增必要依賴；environment_before.json、environment_after.json 記錄前後版本差異。constraints.txt 固定原有 torch、torchvision、numpy、Pillow 等版本，沒有另外建立環境。
- 官方權重只存一份在 .cache/detectors；本資料夾是輸出、參考與審核預覽，不含訓練／分類權重副本。不修改來源圖片、labels、manifest、既有分類結果或網站。

## 3. 實驗設定與結果

固定 seed=42。YOLO11n：{'version': '8.3.203', 'weights': '.cache/detectors/yolo11n.pt', 'imgsz': 640, 'conf': 0.25, 'iou': 0.7, 'batch': 1, 'half': False}。Grounding 若觸發：{'repo': 'IDEA-Research/grounding-dino-tiny', 'revision': 'a2bb814dd30d776dcf7e30523b00659f4f141c71', 'prompt': 'bottle. cup. food container. takeout container.', 'box_threshold': 0.4, 'text_threshold': 0.3, 'shortest_edge': 640, 'longest_edge': 960}。兩者都 batch=1，無訓練及閾值搜尋；模型信心不跨模型直接比較。

| 模型 | 類別 | 圖片 | 有參考框 | 至少一框 IoU≥0.5 | 點選框 IoU≥0.5 | 點選框含參考框≥90%且 IoU≥0.5 | 無偵測 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolo | glass_beverage_bottles | 6 | 6 | 6 | 6 | 5 | 0 |
| yolo | paper_cups | 6 | 6 | 6 | 6 | 4 | 0 |
| yolo | plastic_water_bottles | 6 | 5 | 5 | 5 | 5 | 0 |
| yolo | plastic_food_containers | 6 | 6 | 2 | 2 | 1 | 4 |
| yolo | styrofoam_food_containers | 6 | 6 | 3 | 3 | 2 | 1 |
| grounding | glass_beverage_bottles | 6 | 6 | 4 | 4 | 4 | 1 |
| grounding | paper_cups | 6 | 6 | 5 | 4 | 3 | 0 |
| grounding | plastic_water_bottles | 6 | 5 | 4 | 3 | 3 | 1 |
| grounding | plastic_food_containers | 6 | 6 | 5 | 3 | 3 | 0 |
| grounding | styrofoam_food_containers | 6 | 6 | 4 | 3 | 3 | 1 |

### 整體定位、耗時與判讀

| 模型 | 有參考目標 | 至少一合適候選 | 點選選框命中 | 點選裁切診斷通過 | 暖機後中位秒／張 | PyTorch allocated 峰值 MiB |
| --- | --- | --- | --- | --- | --- | --- |
| yolo | 29 | 22 | 22 | 17 | 0.060 | 69.6 |
| grounding | 29 | 22 | 17 | 16 | 2.192 | 1191.6 |

實測結論：YOLO11n 在這批瓶子／杯子的定位較好，Grounding 在塑膠餐盒改善候選框涵蓋，但不是全面更好；不能只看兩者都是 Tiny/Nano 就認為能力相同。
逐張檢視：YOLO 對單一橙色塑膠盒（4-2）沒有候選，Grounding 在同一原圖能框出，說明此例不能僅因 YOLO 無輸出就認定照片差並要求補拍。
Grounding 在 4-3、4-4 等堆疊圖產生單盒與整組的大框；最高分且包含點選位置的框不一定是使用者想要的單盒。這是候選選擇問題，與沒有候選不同。
兩模型候選框事後聯集上限為 26/29，這是知道參考框後的潛力，不是已實作 Agent／自動切換的成績。
YOLO 對部分泡棉盒給出 cell phone／toilet／cake 等標籤；本次定位分數刻意不依最終類別判定，不能把這些標籤當成可靠的垃圾語意輸入。

所有選中標籤的分布與首張暖機時間保存於 comparison.json。Grounding 使用固定通用提示且未做 prompt/threshold 搜尋；不能把本次結果當成其最佳可達能力。
本機為 GTX 1650 4 GiB。PyTorch allocated 峰值不是整張卡的總使用量，CUDA 保留快取、驅動及其他程式也會佔用顯存。兩模型均 FP32，Grounding 未用自訂 CUDA kernel。

## 4. 自主決策與判讀

- 先檢查 YOLO 是否出現任一漏框或點選裁切診斷失敗，再決定是否下載／測試較大的 Grounding DINO Tiny。若觸發，仍對相同 30 張測試，不只挑 YOLO 失敗圖片報成另一模型的全體成績。
- Grounding 使用同一句通用 prompt，不讀取每張圖片的 folder/正確類別當提示。定位評分不要求 detector 的類別等於最終垃圾類別；專用分類器才負責垃圾與殘留。
- 「至少一框」是在知道參考答案後挑最佳 IoU，僅表示候選框存在的上限，不能當成 Agent 已選對。點選政策只用事前指定的點與本模型最高分，不用參考框來挑預測框。
- 90% coverage 也是離線參考框診斷，部署沒有參考框可計算；它不代表真的看得到容器內部。

## 5. 驗證與限制

- 所有參考框是 Codex 看原圖後、偵測前畫的暫定 visible-extent 框；尚未由使用者獨立驗收。堆疊、遮擋、極小物體、附著上蓋的邊界有主觀性，結果需搭配圖逐張閱讀。
- 已逐張檢視兩模型的五類 contact sheets。八項定位／點選／可重現輸入測試與既有分類回歸測試的實際結果見 delivery.json。原圖、標籤與既有權重的核對亦存於該檔。
- 隨機原圖多為商品／堆疊圖且均為 256×256，不能代表真實手機多物品場景。單一選定目標的試驗不是所有實例的 recall/mAP。
- 本次只有矩形偵測框，沒有像素級實例分割或 LLM/VLM；定位圖不是已完成的 Agent 系統。
- 模型 score 的大小不是跨模型可比較的正確率。推論時間含必要的前後處理，首張含暖機；不是遠端網站延遲承諾。
- 密集瓶堆缺少可靠單一參考，計入 30 張預覽與時間，但不混入 29 個定位指標分母；未標註物品不能被宣稱偵測成功或失敗。
- 模型無法補出原圖被遮住或沒拍到的部分。矩形框合格不等於這張裁切足以判斷殘留。

指令（結果存在即拒絕覆寫；報告可從既有預測重新整理）：

```powershell
.\.venv\Scripts\python.exe -B -m unittest vision.test_detector_pilot -v
# 重現時可從版本控管的小型案例 bundle 準備全新目錄，再用 --root 指定它：
.\.venv\Scripts\python.exe -B -m vision.detector_pilot --prepare --root training/runs/detector_reproduction
.\.venv\Scripts\python.exe -B -u -m vision.detector_pilot --model yolo
# 僅在 YOLO 的固定條件觸發後：
.\.venv\Scripts\python.exe -B -u -m vision.detector_pilot --model grounding
.\.venv\Scripts\python.exe -B -m vision.detector_pilot --report-only
```

## 6. 知識交付

- 優先閱讀 vision/detector_pilot.py：box_stats（第 38 行，IoU 與覆蓋率）、pick_by_click（第 50 行，用使用者點選選框）、score_case（第 58 行，候選存在與選框成功不同）、yolo_detector（第 122 行）、grounding_detector（第 144 行，輸出統一格式）。
- Grounding DINO 本身有文字編碼器，這裡作為文字提示式定位工具；文字 LLM 後續讀取它回傳的框，並不因此直接看到圖片。
- IoU 是預測框和參考框的交集除聯集；coverage 是交集除參考框面積。大框可能 coverage 高但混入很多背景，所以同時看 IoU。
- CV 偵測器提供框與類別分數，程式依座標裁圖，分類模型負責垃圾與殘留；LLM 需要這些工具輸出及使用者意圖才能決策。

理解檢查：

1. 為什麼有正確候選框，仍可能選錯目標？
2. 為什麼很大的框 coverage 高，卻可能不適合裁切？
3. 偵測器把餐盒叫成 bowl，只要框準，是否一定無法使用？
4. 瓶罐堆案例為什麼不能硬算成一次定位成功或失敗？

## 7. 後續與清理

- 初版可保留 YOLO 作低成本瓶杯候選工具，Grounding 作餐盒／漏框的候選補充；這只是依 pilot 提出的工具配置，尚未實作或驗證動態切換。
- 使用者點選落在多個框時應呈現候選框讓使用者選具體目標，或另外驗證 LLM 的選框策略；不能無條件用最高分的大框。CV 無框時也不能無條件認定照片不足，可能是 detector 類別涵蓋或能力問題。
- 先由使用者檢查 index.html 的綠色參考框與紅色選框，確認目標設定是否符合意圖；再用新的手機單物品、多物品、遮擋案例驗證，而不反覆使用分類 test。
- 標準介面統一輸出 xyxy、label、score、image_size；低信心或多候選先問使用者選目標，不把 detector score 當殘留可見性判斷。
- 權重在 .cache/detectors，只下載一次；可刪但再次推論要重下載。預覽 JPG、contact sheet 與 index.html 可再生成，可刪以省空間；samples/protocol/annotations、cases、model metadata 與報告建議保留以重現。
- .cache/uv 是安裝快取，可清理但會使未來安裝重新下載；不要直接刪 .venv 裡套件資料夾。套件新增與大小、實際檔案清單會另記 delivery.json/files.json。


### 本次實際新增與清理量

新增 27 個套件；既有套件變更 0 個、移除 0 個。新增套件的已安裝檔案邏輯大小約 472.5 MiB。

模型權重合計 662.8 MiB；本次 installer cache 已清除（uv 報告移除 6337 檔、486.5 MiB 邏輯量），套件載入仍通過。以上邏輯大小不直接等於實體磁碟增量，uv 硬連結可能共用資料。

產物逐檔大小見 files.json；權重路徑與 SHA256、新增套件版本、原有核心版本核對、30 項檢查、設定檔移動與清理範圍見 delivery.json。

工程紀錄：首次 Ultralytics 設定目錄父層未建立，庫改用根目錄；已將兩個小型設定檔移回試驗內並刪除空根目錄，修正為先建立目錄。HF 範例的 box_threshold 與固定版本實際 API 不符，已在 Grounding 推論前查簽名並改用 threshold；模型與幾何門檻不變。推論中 labels 舊欄位警告已在完成後改為先判斷 text_labels 是否存在，原始結果未重跑或改寫。