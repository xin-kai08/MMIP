"""Summarize saved validation results without loading models or evaluating test."""
from pathlib import Path
import argparse
import ast
from datetime import datetime, timezone, timedelta
from . import data as d


def report(root):
    root = Path(root).resolve()
    state = d.read_json(root/'status.json')
    runs = d.read_json(root/'summary.json') if (root/'summary.json').exists() else []
    rows = []
    for run in runs:
        folder = Path(run['directory'])
        metrics = {}
        histories = []
        for task in ('waste', 'residual'):
            base = folder/task if run['mode'] == 'independent' else folder
            if (base/'best_validation.json').exists():
                metrics[task] = d.read_json(base/'best_validation.json')['original'][task]
            if (base/'history.json').exists() and (run['mode'] == 'independent' or task == 'waste'):
                histories.append(d.read_json(base/'history.json'))
        row = dict(mode=run['mode'], round=run['round'], status=run['status'], score=run['score'],
                   backbone_lr=run['config']['backbone_lr'], head_lr=run['config']['head_lr'])
        for task in ('waste', 'residual'):
            m = metrics.get(task, {})
            row.update({task+'_accuracy':m.get('accuracy'), task+'_macro_f1':m.get('macro_f1'), task+'_n':m.get('n')})
        results = run['result'].get('tasks', [run['result']])
        row.update(seconds=sum(r.get('seconds', 0) for r in results),
                   peak_memory_mb=max((r.get('peak_memory_mb', 0) for r in results), default=0),
                   epochs='/'.join(str(r.get('completed_epochs', 0)) for r in results),
                   best_epochs='/'.join(str(max(h, key=lambda e:e['score'])['epoch']) for h in histories if h))
        pairs = sum(e['gradient_batches'] for h in histories for e in h)
        conflicts = sum(e['conflict_batches'] for h in histories for e in h)
        row['conflict_ratio'] = conflicts/pairs if pairs else None
        row['directory'] = str(folder)
        rows.append(row)
    d.write_csv(root/'comparison.csv', rows)

    def pct(value):
        return f'{100*value:.2f}%' if value is not None else '—'

    source = d.ROOT/'final_experiments.py'
    positions = {n.name:n.lineno for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    completed = sum(r['status'] in ('completed', 'early_stopped') for r in rows)
    artifact_bytes = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    weight_count = len(list(root.rglob('best.pt')))
    taipei = timezone(timedelta(hours=8))
    elapsed = ''
    if state.get('ended_at'):
        end = datetime.fromisoformat(state['ended_at'])
        minutes = (end-datetime.fromisoformat(state['started_at'])).total_seconds()/60
        elapsed = f"訓練佇列於 {end.astimezone(taipei).isoformat()} 結束，總經過時間 {minutes:.1f} 分鐘（含啟動與切換）。"
    lines = ['# 期末本機訓練實驗紀錄', '',
             f"更新：{datetime.now(timezone(timedelta(hours=8))).isoformat()}；狀態：{state['status']}。", '',
             '## 1. 工作摘要', '',
             f"已完成 {completed}/9 次完整實驗。目前進度／最後執行：{state.get('current', '尚未啟動')}。上限為每種策略三輪，或 2026-12-10 08:00 台灣時間，以先到者為準。", '',
             elapsed, '',
             '本次完成範圍為本機分類模型程式、驗證與訓練；網站及遠端 Agent 系統尚未執行。joint=共同訓練、pcgrad=共同訓練加梯度投影、independent=兩個獨立模型。', '',
             '## 2. 修改紀錄', '',
             '| 檔案／位置 | 前後差異與理由 | 效果與限制 |',
             '| --- | --- | --- |',
             f"| training/final_experiments.py:{positions['train_one']}、:{positions['manage']} | 原本只有期中兩階段訓練；新增三策略、完整 train 與截止控制 | 保留原流程；新權重格式尚未接網站 |",
             f"| training/final_experiments.py:{positions['project_pair']}、:{positions['gradients']} | 新增共同骨幹的衝突診斷及 PCGrad | 診斷增加運算成本；不修改任務專屬頭的梯度方向 |",
             '| training/test_final_experiments.py | 新增梯度公式、遮罩、截止邊界與調參測試 | 驗證實作，不能保證泛化更好 |',
             '| training/final_report.py、training/FINAL_EXPERIMENTS.md | 新增結果整理與實驗規則；每次更新同一份報告 | 明列結果、決策、限制及清理資訊 |',
             '| README.md、training/README.md | 原本記錄期中流程；加入期末實驗入口 | 舊指令及期中權重保留 |', '',
             '## 3. 實驗紀錄', '',
             '動機與假設：比較共享骨幹的任務干擾；PCGrad 可能改善衝突，獨立骨幹可能減少干擾但成本較高。以上是假設，是否改善由下表驗證結果判斷。', '',
             '環境：GTX 1650 4 GB、Python 3.12.13、PyTorch 2.5.1+cu121、TorchVision 0.20.1+cu121；詳細環境指紋見 environment.json。模型均為 ImageNet EfficientNet-B0，224 輸入、batch=8、FP32、AdamW、weight_decay=1e-4、Dropout=0.2、每次最多 30 epoch、patience=5。骨幹與分類頭皆訓練；資料增強與期中相同。', '',
             '完整 train：垃圾 1297 張、有效殘留 813 張。固定 v3 的 70/20/10 分配與 seed=42；每輪 LR 見 comparison.csv、*_spec.json。共同模型以原圖 val 兩任務 Macro-F1 平均選權重，獨立模型各以對應任務選權重。', '',
             '以下全部是原圖驗證集結果，沒有評估保留測試集。不同輪是不同超參數，固定 seed=42，並非多種子重複實驗。', '',
             '表中 epoch 是實際完成次數，獨立模型依「垃圾／殘留」列出；最佳權重的 epoch 另列於 comparison.csv 的 best_epochs 欄，不一定是最後一個 epoch。', '',
             '| 策略 | 輪 | 狀態 | epoch | 垃圾 Accuracy | 垃圾 Macro-F1 | 殘留 Accuracy | 殘留 Macro-F1 | F1 平均 | 分鐘 | 峰值 MB |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in rows:
        lines.append(f"| {r['mode']} | {r['round']} | {r['status']} | {r['epochs']} | {pct(r['waste_accuracy'])} | {pct(r['waste_macro_f1'])} | {pct(r['residual_accuracy'])} | {pct(r['residual_macro_f1'])} | {pct(r['score'])} | {r['seconds']/60:.1f} | {r['peak_memory_mb']:.0f} |")
    lines += ['', '### 每種策略的驗證最佳結果', '']
    for mode in ('joint', 'pcgrad', 'independent'):
        eligible = [r for r in rows if r['mode']==mode and r['status'] in ('completed', 'early_stopped') and r['score'] is not None]
        if not eligible:
            lines.append(f'- {mode}：尚未完成。')
            continue
        best = max(eligible, key=lambda r:r['score'])
        lines.append(f"- {mode}：第 {best['round']} 輪，F1 平均 {pct(best['score'])}；骨幹 LR={best['backbone_lr']:g}、頭 LR={best['head_lr']:g}。權重位於 `{Path(best['directory']).name}/`。")
    lines += ['', '## 4. 自主決策紀錄', '',
              '- 新增三種訓練實作，統一 EfficientNet-B0、資料切分、ImageNet 初始權重與資料增強，讓前兩輪能比較訓練方式本身。',
              '- 共同訓練讓同一個骨幹同時學垃圾與殘留；PCGrad 在此基礎處理方向相反的共同梯度，檢查是否減少兩個任務互相干擾；獨立模型則用來比較完全不共享骨幹的效果。',
              '- 使用完整可用 train，因為這三種方法不需要期中的分階段對半配置；未確認的殘留標籤仍不參與殘留 loss，避免把猜測當答案。',
              '- 逐組執行以控制 GTX 1650 顯存，並設每個 batch 的時間檢查及父程序硬性截止，確保不超過使用者的時限。',
              '- 以驗證集挑設定與權重，不在調參過程看測試表現；完成的實驗刪除 last.pt，保留必要 best.pt 與紀錄。', '',
              '- 替代方案：增加新架構、改資料增強、改類別權重或擴大參數搜尋，可能改善結果，但會同時引入更多變因；初步三輪先檢查 LR，不超過既定預算。',
              '- 已驗證事實是各輪實際驗證數值與梯度統計；較高 LR 或較小步幅是否更好是待驗證假設，不能把調參動機當成已證實原因。', '',
              '### 每輪調整理由與實際效果', '']
    for mode in ('joint', 'pcgrad', 'independent'):
        previous_best = None
        for r in sorted([r for r in rows if r['mode']==mode], key=lambda r:r['round']):
            why = {1:'建立與其他策略相同設定的基準',
                   2:'將兩組 LR 同時提高至基準的 3 倍，測試基準是否學習過慢',
                   3:'從前兩輪驗證較佳的 LR 再減半，測試較小更新步幅能否改善泛化'}[r['round']]
            delta = ''
            if previous_best is not None and r['score'] is not None:
                change = (r['score']-previous_best)*100
                delta = f'；較此前最佳 {change:+.2f} 個百分點'
            lines.append(f"- {mode} 第 {r['round']} 輪：{why}。F1 平均 {pct(r['score'])}{delta}，狀態 {r['status']}。")
            if r['score'] is not None and r['status'] in ('completed', 'early_stopped'):
                previous_best = max(previous_best, r['score']) if previous_best is not None else r['score']
    finished = [r for r in rows if r['status'] in ('completed', 'early_stopped') and r['score'] is not None]
    lines += ['', '### 結果如何解讀', '']
    if finished:
        winner = max(finished, key=lambda r:r['score'])
        lines.append(f"目前已完成的實驗中，驗證 F1 平均最高為 {winner['mode']} 第 {winner['round']} 輪（{pct(winner['score'])}）。這是目前驗證集上的最佳候選，不代表已證明在新資料上一定最好。")
    if state['status'] == 'running':
        lines.append('實驗尚在執行，排名與結論都是暫時的。')
    else:
        lines.append('不同策略最佳設定之間的差距小，只能視為本次驗證候選排序；沒有多種子誤差範圍或測試集結果，不宣稱統計上顯著或普遍優於其他方法。')
    paired = {(r['mode'],r['round']):r for r in finished}
    for number in (1,2,3):
        if ('joint',number) in paired and ('pcgrad',number) in paired:
            a,b=paired['joint',number],paired['pcgrad',number]
            if a['backbone_lr']==b['backbone_lr'] and a['head_lr']==b['head_lr']:
                lines.append(f"- 同設定第 {number} 輪：PCGrad 相對 joint 的 F1 平均差為 {(b['score']-a['score'])*100:+.2f} 個百分點。")
    lines.append('沒有勝出的設定也完整保留。較低 LR 未改善的可能原因是固定 epoch／early-stop 預算下學習不足，但這是待驗證推測；本次沒有另外增加 epoch 或再開第四輪來驗證。')
    lines += ['', '### 各策略最佳候選的弱項', '']
    for mode in ('joint', 'pcgrad', 'independent'):
        candidates = [r for r in finished if r['mode']==mode]
        if not candidates:
            continue
        winner = max(candidates, key=lambda r:r['score'])
        for task in ('waste', 'residual'):
            folder = Path(winner['directory']) / task if mode=='independent' else Path(winner['directory'])
            m = d.read_json(folder/'best_validation.json')['original'][task]
            supported = [c for c in m['per_class'] if c['support'] > 0]
            weak = min(supported, key=lambda c:c['f1'])
            lines.append(f"- {mode} / {task}：有效原圖 val {m['n']} 張；F1 較低類別為 {weak['label']}，F1 {pct(weak['f1'])}，該類 {weak['support']} 張。")
    legacy = d.ROOT/'runs/experiment_v3'
    if (legacy/'stage2_best_validation.json').exists() and (legacy/'stage2_completed.json').exists():
        completion = d.read_json(legacy/'stage2_completed.json')
        if completion.get('manifest_sha256') == state['manifest_sha256']:
            old = d.read_json(legacy/'stage2_best_validation.json')['original']
            lines += ['', '### 期中歷史基準（同一份原圖 val）', '',
                      f"期中 stage2_best：垃圾 Accuracy {pct(old['waste']['accuracy'])}、Macro-F1 {pct(old['waste']['macro_f1'])}；殘留 Accuracy {pct(old['residual']['accuracy'])}、Macro-F1 {pct(old['residual']['macro_f1'])}。", '',
                      '來源為原本 experiment_v3/stage2_best_validation.json，且核對 manifest 指紋相同。期中是分階段、分半資料訓練，本次用完整可用 train，因此只能作歷史參照，並非同資料使用量的受控比較。沒有讀取或重跑其 test。']
    lines += ['', '## 5. 驗證與限制', '',
              '- 已通過：6 項新增測試、9 項既有回歸測試、三種訓練的短程 CUDA 驗證、4 份測試權重重載，以及共同／PCGrad 骨幹實際產生不同更新的檢查。正式實驗已逐 batch 檢查非有限 loss/gradient。',
              '- 最後交付核對見 verification.json：再次驗證固定資料與圖片指紋，並將三種策略最佳候選的共 4 份權重重新載入，使用原圖 val 樣本確認預測類別與已存紀錄相符，信心差小於 0.0002；沒有使用 test。',
              '- 失敗與修正：首次短程測試只取 val 前幾張，沒有有效殘留標籤，於 2026-12-09T14:54:17Z 因 Missing original validation task support 中止；改成各任務各類別抽樣後通過。原始小型失敗輸出已在先前清理要求下移除，這裡保留原因與修正摘要，不宣稱原 log 仍存在。正式資料沒有更動。',
              '- 沙盒曾拒絕 D 槽建立輸出；透過核准的執行權限完成，並非訓練數學或資料錯誤。正式失敗若發生，其 *.log 與 status.json 保留。',
              '- 初始兩輪三種策略使用相同設定；第三輪依各策略的驗證最佳設定細調，必須分開看受控比較與各自最佳結果。',
              '- 共同訓練及 PCGrad 用全部有效垃圾 train，殘留 loss 僅用有效標籤；獨立殘留網路只用有效殘留 train。獨立方案有兩個骨幹，參數量與資料曝光不同。',
              '- 衝突比例是每次更新前兩個任務的共同骨幹梯度內積小於零的 batch 比例；僅統計兩任務都有有效標籤的 batch。歷程另存平均 cosine。',
              '- 兩個共同模型都計算梯度診斷；joint 先做兩次任務梯度診斷，再做聯合 backward，PCGrad 直接用已算出的任務梯度更新。因此本次耗時是含診斷的實際實作成本，不能當成無診斷的純演算法速度比較。記憶體是 PyTorch allocated 峰值，不是整張 GPU 總使用量。',
              '- history 的 learning_rates 是驗證後 scheduler 更新的「下一個 epoch LR」；當前 epoch 使用第 1 次 config LR 或上一個 entry 的 LR。資料增強即時在讀圖時執行，不另存擴增圖片。',
              '- 目前只有驗證集選權重，沒有把新權重接入網站，也未做遠端部署。PCGrad 不保證優於共同訓練。',
              '- 歷史期中使用分階段的半份 train，本次每項任務使用完整可用 train；不能把成績差異全部歸因於方法。',
              '- 原資料仍有未決近似重複風險，沿用固定分配；未確認殘留保持遮罩。', '',
              '- 同分查核：共同訓練與 PCGrad 第二輪的原圖 val 預測標籤完全相同，但已檢查 309 個共享浮點 state tensor（包含權重及 BatchNorm 狀態）不同，詳見 tie_verification.json。同分不代表兩個演算法或權重相同。',
              '### 實際指令與重現方式', '',
              '```powershell',
              '.\\.venv\\Scripts\\python.exe -B -m unittest training.test_final_experiments -v',
              '.\\.venv\\Scripts\\python.exe -B -m unittest discover -s training -p test_training.py -v',
              '.\\.venv\\Scripts\\python.exe -B -u -m training.final_experiments --smoke --output training/runs/final_preflight_20261209 --deadline 2026-12-10T08:00:00+08:00',
              '.\\.venv\\Scripts\\python.exe -B -u -m training.final_experiments --output training/runs/final_20261209 --deadline 2026-12-10T08:00:00+08:00',
              '.\\.venv\\Scripts\\python.exe -B -m training.final_report',
              '```', '',
              '上述為本次實際指令。日後重現必須使用新輸出目錄及未來截止時間，保持資料、權重、套件與設定一致；可核對 code_provenance.json、orchestration_patch.json、各 checkpoint 的資料指紋。GPU/套件不同仍可能有數值差異。', '',
              '### 檔案與清理', '',
              '- 新增 training/final_experiments.py（訓練與停止控制）、training/test_final_experiments.py（數學與邊界測試）、training/final_report.py（報告整理）、training/FINAL_EXPERIMENTS.md（實驗規則與檔案說明）。',
              '- 修改根 README.md 及 training/README.md，加入本實驗說明入口；沒有改網站、原圖、標籤、固定分配或期中權重。既有簡報修改不屬於本次訓練工作。',
              '- 新增約 20 MB 官方預訓練權重快取 .cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth；刪除後下次從 ImageNet 訓練需重新下載。',
              '- 每次完整結束只保留 best.pt；last.pt 已由訓練程式刪除，實際刪除清單見各 result.json。中斷的 last.pt 保留。',
              '- 四份短程驗證權重已在重新載入通過後刪除，詳見 ../final_preflight_20261209/cleanup.json。',
              '- 本目錄的 log、JSON、CSV 與報告是實驗證據，不是備份；正式權重在完成比較及部署前保留。',
              f'- 正式輸出目錄目前約 {artifact_bytes/1024**2:.1f} MiB，含 {weight_count} 份 best.pt。另有約 20 MB ImageNet 快取；沒有另建環境、安裝套件或儲存擴增圖片。',
              '- selected_models.json 列出各策略最佳權重及 SHA256，可依清單複製到遠端；verification.json 是最終交付檢查紀錄。本次未替換網站模型。',
              '- 權重和快取可清理規則、全部程式與文件異動，見 training/FINAL_EXPERIMENTS.md。實際剩餘檔案大小逐筆列在 files.json。', '',
              '## 6. 知識交付', '',
              f"優先閱讀 training/FINAL_EXPERIMENTS.md，再看 training/final_experiments.py 的 project_pair（第 {positions['project_pair']} 行）、gradients（第 {positions['gradients']} 行）、train_one（第 {positions['train_one']} 行）、round_config（第 {positions['round_config']} 行）及 manage（第 {positions['manage']} 行）。", '',
              '流程：先驗證固定資料 → 由 ImageNet 初始化 → 各 batch 對有效標籤計算 CE → 一般相加或 PCGrad 更新 → 每個 epoch 驗證 → 選最佳權重 → 完成後再進入下一組。', '',
              '核心概念：骨幹提取共同特徵，兩個頭各負責一個任務；loss 是學習誤差，optimizer 依梯度更新，LR 決定步幅。PCGrad 在共同梯度內積為負時去掉衝突分量，不保證分數一定提高。Macro-F1 讓每個類別同等影響總分；驗證集用來選模型，測試集留作最後評估。', '',
              '理解檢查：', '',
              '1. 為什麼垃圾標籤有效、殘留標籤未知的圖片，仍可以訓練垃圾任務？',
              '2. PCGrad 為什麼只修正共享骨幹，而不把兩個分類頭也一起投影？',
              '3. 第二輪提高 LR 與第三輪降低 LR，各想驗證什麼假設？',
              '4. 為什麼不能拿這三輪裡測試集最高的設定當作最終模型？',
              '5. 獨立模型分數較高時，還需要考慮哪些參數量、資料曝光與運算成本差異？', '',
              '## 7. 後續建議', '',
              '- 優先：完成／確認本次比較並鎖定候選，再評估保留測試集；效益是取得較可信的最終成績，成本低於再訓練。此項本次尚未執行。',
              '- 其次：遠端實作新權重載入與網站／Agent 串接；直接支援期末系統展示，需要額外整合與測試，本次未執行。',
              '- 有餘裕再做：多種子重複驗證，檢查 PCGrad 優劣是否穩定；需增加數倍訓練時間，超出本次三輪預算。',
              '- 若因截止中止，先確認未完成輪次是否值得補跑，不把部分結果當成完整三輪比較；詳見上表狀態與 status.json。', '']
    (root/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    files = [dict(path=str(p.relative_to(root)), bytes=p.stat().st_size) for p in root.rglob('*') if p.is_file() and p.name!='files.json']
    d.write_json(root/'files.json', dict(generated_at=datetime.now(timezone.utc).isoformat(),
                 total_bytes=sum(f['bytes'] for f in files), files=files))
    print(str(root/'REPORT.md'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', default='training/runs/final_20261209')
    report(parser.parse_args().directory)
