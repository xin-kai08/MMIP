# 2026-12-11 checkpoint 與檔案整理盤點

## 1. 工作摘要

根 README 已記錄分類模型、YOLO 定位與三套 Agent 架構的最新決定。已完成的是分類訓練／測試與定位 pilot；遠端模型載入、Agent、補拍決策及新版網站整合尚未完成。

本次只改文件與 Git 忽略規則，沒有刪除檔案、安裝套件、重新推論、重訓、commit 或 push。`final_proposal.pptx` 在本次開始前就有修改，本次未碰它。Git 根目錄是 `D:\project\MMIP`，本次盤點限 `middle/`。

## 2. 修改紀錄

| 檔案 | 修改與原因 |
|---|---|
| 根 `README.md` | 新增期末 checkpoint、已完成／待實作、選定與暫定模型、網站現況及保存範圍 |
| `.gitignore` | 原本整個 runs 忽略，改為開放四個已知實驗資料夾的小型證據，繼續排除權重、圖庫及工具快取 |
| `training/README.md` | 更新實驗報告可收錄 Git 的敘述 |
| `vision/README.md` | 記錄正式 CV 路徑先用 YOLO；Grounding 保留研究紀錄；說明報告與圖庫不同保存方式 |
| 本文件 | 新增大小盤點、可清理條件、驗證及上傳說明；沒有建立備份副本 |

開放收錄的 runs：`experiment_v3/`、`final_preflight_20261209/`、`final_20261209/`、`detector_pilot_20261211/`。包含報告、參數、訓練曲線、預測 CSV、模型 SHA256、環境快照、成功／失敗狀態與 log。後續未知 runs 仍預設忽略，必須明確決定要保存什麼。

## 3. 盤點方法與結果

使用唯讀 Python `os.walk`／`Path.stat` 加總檔案邏輯大小，搭配 `git status`、`git ls-files`、`git check-ignore --no-index` 檢查收錄範圍。單位 MiB（1024² bytes），不是磁碟實際配置量，硬連結或壓縮可能造成差異；本次沒有新模型實驗。

| 項目 | 大小 MiB | 建議 |
|---|---:|---|
| `.venv/` | 4974.05 | 保留目前可執行環境，已忽略；不要手動刪其中 DLL／套件 |
| `.cache/` | 698.85 | 已忽略；其中 detectors 663.68、ImageNet 快取 20.45、browser 14.72 |
| `training/` | 580.77 | 保留模型與證據；可重建 smoke 另見下表 |
| `dataset_generate/` | 327.86 | 保留人工決策、來源及備份；衍生圖選擇性忽略 |
| `website/` | 242.56 | 原始碼保留，套件／工具／runtime 已忽略 |
| `dataset/` | 209.77 | 保留原圖、生成圖、人工標籤，不納入本次刪除建議 |
| `maintenance/` | 12.77 | 大部分是已忽略的本機盤點紀錄；程式與操作文件保留 |
| 其他（含 uploads、簡報等） | 約 1.1 | uploads 屬使用者資料，已忽略但不自動刪除 |

合計約 6.88 GiB。大部分容量來自執行環境，並非大量多餘程式碼。修改忽略規則後、加入本文件前，可見未追蹤檔 209 個、約 4.67 MiB，最大單檔約 0.293 MiB；不是將整個 6.88 GiB 上傳。

### 可重建／可選擇清理（本次均未刪）

| 路徑 | 大小 MiB | 清理代價與條件 |
|---|---:|---|
| `website/.tools/node-v22.14.0-win-x64.zip` | 33.29 | Node 已解壓後，安裝壓縮包可刪；重建工具時可能重下載 |
| `website/.cache/` | 37.40 | 下載／建置快取；日後需要時可能重下載，避開正在建置時清理 |
| `training/artifacts/v2/smoke/` | 92.82 | 舊版短程測試產物，可重跑；保留正式 v2/v3 manifest 與紀錄 |
| `training/artifacts/v3/smoke/` | 92.82 | 可重建，但未來使用有 smoke 前置檢查的訓練流程時可能須重跑驗證 |
| `website/frontend/node_modules/` | 76.83 | 保留 package.json／package-lock.json，開發或建置前需 `npm ci` |
| `website/frontend/dist/` | 0.25 | 可重新 build；現有後端提供網頁需用它，刪後須重建才能正常看網站 |
| `.cache/detectors/grounding-dino-tiny/` | 約 658 | 正式路徑暫不用；刪後重現 Grounding 試驗須重下載。結果與 SHA256 應保留 |
| detector pilot 的 JPG 預覽與 HTML 圖庫 | 約 4.53 | 可用既有 cases 及來源圖片重建；GitHub 不收錄，本機檢視需要 |
| `__pycache__/` | 很小 | Python 自動重建，已忽略 |

前四項合計約 **256.3 MiB**，是較低影響的清理候選；目前先保留。`website/tmp*`、`dataset_generate/tmp*` 有若干存取被拒的目錄，未繞過權限或刪除，不能僅憑名稱認定內容已確認無用。

### 不建議現在刪除

- `training/runs/experiment_v3/`：期中基準；`stage2_best.pt` 是現有網站使用的模型。兩個 `last.pt` 合計約 92.96 MiB，是續訓／還原紀錄，不當成垃圾直接刪。
- `training/runs/final_20261209/`：保留九輪成功紀錄、12 個最佳權重、模型選擇與測試證據。不因未選中就刪除其他輪，避免失去研究可追溯性。
- `dataset_generate/dataset_workflow/backups/archives/`：約 216 MiB 的 ZIP 是封存人工標籤歷史，不是普通安裝快取；特殊命名備份同樣保留。
- dataset、人工標籤、固定切分、生成來源、網站 SQLite 與使用者圖片：各有資料用途，不能用「已 gitignore」推論可刪。
- `.vscode/settings.json` 已追蹤，目前只含通用環境管理設定，沒有舊 F: 絕對路徑，保留。

## 4. 決策紀錄

### 追加檢查：只在比較過程使用的大檔

使用者後續要求再檢查比較產物。已重新掃描權重並對 20 份分類／smoke checkpoint 計算 SHA256，沒有內容完全相同的重複權重。以下是「不再使用的用途」而非重複副本；本次仍未刪除：

| 候選 | 實際大小 MiB | 保留什麼／刪除後影響 |
|---|---:|---|
| `.cache/detectors/grounding-dino-tiny/` | 658.33 | 最新決定暫不整合；可移除整個模型快取，保留 vision 程式及 pilot 結果。日後重跑 Grounding 要依固定 revision 重下載 |
| v2／v3 smoke 裡的四份 `.pt` | 185.64 | 純短程存取／訓練測試權重，正式分類與網站不使用。只刪 `.pt`，保留 smoke JSON、設定及驗證紀錄。現有 engine 的正式 train 前置檢查讀取 smoke JSON，不會讀這四份權重；要重新執行 smoke 時會再產生 |
| 未被 selected_models 選中的八份 `best.pt` | 124.83 | 不是網站或最終比較鎖定的權重；可在明確接受無法直接重載這些輪次後裁減。必須保留各輪設定、曲線、驗證預測、指標、log 與清理紀錄；既有 result/files/verification 會含歷史權重路徑與 SHA，不得假稱那些檔案仍存在 |

八份未選中的權重位於 `joint_r1/`、`joint_r3/`、`pcgrad_r1/`、`pcgrad_r2/`，及 `independent_r2/`、`independent_r3/` 各自的 `waste/`、`residual/`，檔名均為 `best.pt`。最終須保留 `joint_r2/best.pt`、`pcgrad_r3/best.pt`、`independent_r1/waste/best.pt`、`independent_r1/residual/best.pt`，以及期中 baseline 權重。

前兩類約 **843.97 MiB**，不影響目前網站與已選定分類模型；若另外接受捨棄未選輪次的可直接重載性，三類合計約 **968.80 MiB**。不與前面的 256.3 MiB 再直接相加，因 smoke 已重複計入。這些目前均被 Git 忽略，刪除主要節省本機磁碟，不改變一般 Git 上傳量。此處是候選清單，不是已執行刪除的紀錄。

選擇「收錄小型證據、忽略大型執行產物」，而不是全部 runs 忽略或全部上傳。前者會讓 GitHub 缺少成果，後者會帶入權重與可重建預覽。這次不刪除任何資料，讓使用者可先 checkpoint，再依清理成本決定。

Grounding 既已完成比較，保留結果可以說明為何初版選 YOLO；暫不整合不代表程式無用。VLM／LLM 型號仍是候選，遠端尚未驗證，不能記為部署完成。

## 5. 驗證、限制與上傳方式

已檢查 13 個代表性路徑的 Git 忽略結果：報告、鎖定紀錄、定位比較與固定案例可見；分類權重、偵測權重、預覽 JPG／HTML、環境、SQLite、uploads 與未知新 run 均維持忽略。新公開檔沒有單檔超過 1 MiB；不執行與文件修改無關的模型測試。

完成本文件後，未追蹤且可收錄的檔案為 210 個、約 4.68 MiB；其中沒有權重、DLL、EXE、SQLite、JPG／PNG 或 ZIP。四份本次相關 Markdown 的本機連結均存在，`git diff --check` 通過；`git ls-files -ci --exclude-standard` 為空，沒有已追蹤卻仍落在忽略規則內的檔案。

上傳前在 `D:\project\MMIP\middle` 執行：

```powershell
git status --short
# 只將 middle 目前的可追蹤變更加入暫存，不含上一層其他專案：
git add -- .
git diff --cached --stat
# 確認後再提交、推送：
git commit -m "Record final model and agent checkpoint"
git push
```

`git add -- .` 會包含先前修改但未提交的簡報及程式，請一併看暫存摘要。Git 倉庫在父目錄，若父目錄先前已有暫存內容，`git commit` 也會包含那些內容，應以 `git diff --cached --stat` 為準。本次沒有幫使用者暫存或推送。忽略規則不會自動解除已追蹤檔案；已確認目前沒有追蹤 `.pt`／`.pth`、SQLite、node_modules 或 __pycache__。

GitHub 只保留模型指紋，不含權重本體；遠端搬移仍須另傳選定權重、資料及按規格重建環境。本次未更動既有實驗產物，產物內舊的檔案清單／程式 SHA256 仍是當時快照；根 checkpoint 才是目前狀態。

## 6. 知識交付

優先看根 README 的 checkpoint，再看 `.gitignore` 的 runs 例外與本文件清理表。`.gitignore` 只控制未追蹤檔案能否被一般 `git add` 選入，不會釋放硬碟空間；磁碟清理和 Git 保存是不同操作。

理解檢查：

1. 為什麼報告應進 Git，但 `.venv` 和模型權重這次不進 Git？
2. 已被 Git 追蹤的檔案，加到 `.gitignore` 後會自動從倉庫消失嗎？
3. 刪除 Grounding 權重和刪除它的比較結果，有什麼不同的代價？

## 7. 後續建議

1. 先檢查暫存摘要並推送 checkpoint，保留目前成果，成本最低。
2. 若需要釋放空間，優先考慮上表 256.3 MiB 的重建項目；刪 smoke 前理解重跑驗證成本，不碰正式模型與資料。
3. 遠端確認 GPU／驅動／套件相容性後，再做最小可執行 Agent 流程；不為了搬移再複製一份本機環境或建立多份權重備份。
