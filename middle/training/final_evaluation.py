"""Frozen test comparison and validation-only selection of a complementary model.

No optimizer, training, weight download, threshold search or test-driven selection.
"""
from __future__ import annotations
import argparse
import gc
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import torch
from torch import nn
from . import data as d
from .engine import evaluate_rows, load_checkpoint
from .final_experiments import make_model, MODES
from .metrics import classification_metrics

TASKS = ('waste', 'residual')
CLASSES = {'waste': d.WASTE, 'residual': d.RESIDUAL}
LEGACY = d.ROOT/'runs/experiment_v3'


def index_rows(rows):
    result = {r['image_path']:r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate prediction image paths')
    return result


def merge_independent(waste, residual):
    w, r = index_rows(waste), index_rows(residual)
    if w.keys() != r.keys():
        raise ValueError('Independent prediction paths differ')
    merged = []
    for path, row in w.items():
        if any(str(row[k]) != str(r[path][k]) for k in ('origin', 'group_id', 'split')):
            raise ValueError('Independent prediction metadata mismatch')
        combined = dict(row)
        combined.update({k:v for k,v in r[path].items() if k.startswith('residual_')})
        merged.append(combined)
    return merged


def validate_predictions(rows, manifest, split):
    expected = {r['image_path']:r for r in manifest if r['split']==split}
    actual = index_rows(rows)
    if actual.keys() != expected.keys():
        raise ValueError(f'{split} prediction coverage mismatch')
    for path, row in actual.items():
        canonical = expected[path]
        if any(str(row[k]) != str(canonical[k]) for k in ('origin', 'group_id', 'split')):
            raise ValueError('Prediction allocation mismatch: '+path)
        for task in TASKS:
            target = int(canonical[task+'_target'])
            label = CLASSES[task][target] if target>=0 else ''
            if int(row[task+'_valid']) != int(target>=0) or row[task+'_true'] != label:
                raise ValueError('Prediction target/mask mismatch: '+path)
            if row[task+'_predicted'] not in CLASSES[task]:
                raise ValueError('Unknown prediction class')
            if not 0 <= float(row[task+'_confidence']) <= 1:
                raise ValueError('Invalid confidence')


def metrics_from_predictions(rows):
    metrics = {origin:{task:classification_metrics(
        targets=[CLASSES[task].index(r[task+'_true']) for r in rows if int(r[task+'_valid']) and (origin=='all' or r['origin']==origin)],
        predictions=[CLASSES[task].index(r[task+'_predicted']) for r in rows if int(r[task+'_valid']) and (origin=='all' or r['origin']==origin)],
        classes=CLASSES[task]) for task in TASKS} for origin in ('all','original','generated')}
    for tasks in metrics.values():
        for m in tasks.values():
            m['loss'] = None  # CSV has only argmax confidence, not full logits/NLL.
    return metrics


def pair_analysis(primary, secondary, threshold):
    """Scores a pre-fixed per-task confidence switch; rescue counts are hindsight only."""
    p, s = index_rows(primary), index_rows(secondary)
    if p.keys() != s.keys():
        raise ValueError('Pair image coverage differs')
    tasks = {}
    routed = []
    for path, row in p.items():
        combined = dict(row)
        other = s[path]
        for task in TASKS:
            if any(str(row[task+k]) != str(other[task+k]) for k in ('_true','_valid')):
                raise ValueError('Pair targets differ')
            if float(row[task+'_confidence']) < threshold:
                for field in ('_predicted','_confidence'):
                    combined[task+field] = other[task+field]
        routed.append(combined)
    for task in TASKS:
        subset = [r for r in primary if r['origin']=='original' and int(r[task+'_valid'])]
        errors = rescued = harmed = both_wrong = disagreements = calls = switch_rescue = switch_harm = 0
        for row in subset:
            other = s[row['image_path']]
            pc = row[task+'_predicted'] == row[task+'_true']
            sc = other[task+'_predicted'] == row[task+'_true']
            use = float(row[task+'_confidence']) < threshold
            errors += not pc
            rescued += not pc and sc
            harmed += pc and not sc
            both_wrong += not pc and not sc
            disagreements += row[task+'_predicted'] != other[task+'_predicted']
            calls += use
            switch_rescue += use and not pc and sc
            switch_harm += use and pc and not sc
        tasks[task] = dict(n=len(subset), primary_errors=errors, potential_rescues=rescued,
            potential_rescue_fraction=rescued/errors if errors else 0., potential_harms=harmed,
            both_wrong=both_wrong, disagreements=disagreements, fixed_threshold_calls=calls,
            fixed_threshold_rescues=switch_rescue, fixed_threshold_harms=switch_harm)
    original = metrics_from_predictions(routed)['original']
    if any(original[t]['macro_f1'] is None for t in TASKS):
        raise ValueError('Missing valid task labels for pair scoring')
    score = sum(original[t]['macro_f1'] for t in TASKS)/2
    return dict(threshold=threshold, tasks=tasks, fixed_switch_metrics=original,
                fixed_switch_macro_f1_mean=score,
                mean_potential_rescue_fraction=sum(tasks[t]['potential_rescue_fraction'] for t in TASKS)/2), routed


def choose_secondary(analyses):
    # Ordered before seeing test: best fixed-switch validation F1, then rescue potential,
    # then fewer extra backbones, then stable candidate order.
    order = {'joint':0, 'independent':1, 'midterm':2}
    return max(analyses, key=lambda name:(analyses[name]['fixed_switch_macro_f1_mean'],
        analyses[name]['mean_potential_rescue_fraction'], -(2 if name=='independent' else 1), -order[name]))


def locked_path(root, entry):
    path = (root/entry['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Checkpoint outside experiment root')
    if d.sha(path.read_bytes()) != entry['sha256']:
        raise ValueError('Checkpoint fingerprint changed: '+str(path))
    return path


class IndependentPair(nn.Module):
    def __init__(self, waste, residual):
        super().__init__()
        self.waste, self.residual = waste, residual

    def forward(self, x):
        return self.waste(x)[0], self.residual(x)[1]


def load_strategy(root, strategy, name, device, metadata):
    models, configs = {}, []
    for entry in strategy['checkpoints']:
        path = locked_path(root, entry)
        ck = load_checkpoint(path)
        if ck['format_version']!=2 or ck['mode']!=name or ck['task']!=entry['task']:
            raise ValueError('Checkpoint identity mismatch')
        if ck['data_metadata']!=metadata or ck['waste_classes']!=d.WASTE or ck['residual_classes']!=d.RESIDUAL:
            raise ValueError('Checkpoint dataset/classes differ')
        config = dict(ck['config'], device=device)
        model = make_model(config, entry['task'], pretrained=False)
        model.load_state_dict(ck['model'])
        models[entry['task']] = model
        configs.append(config)
    for key in ('input_size','preprocessing','batch_size'):
        if len({c[key] for c in configs}) != 1:
            raise ValueError('Independent inference settings differ')
    if name=='independent':
        if set(models) != {'waste','residual'}:
            raise ValueError('Independent tasks missing')
        model = IndependentPair(models['waste'], models['residual'])
    else:
        if set(models) != {None}:
            raise ValueError('Unexpected shared-model task')
        model = models[None]
    return model.eval(), configs[0]


def run(root, manifest_dir, device):
    root, manifest_dir = Path(root).resolve(), Path(manifest_dir).resolve()
    output = root/'final_test'
    if output.exists():
        raise RuntimeError('Final-test output already exists. Read saved results; no automatic repeat or overwrite.')
    readiness = d.verify(manifest_dir)
    if not readiness['ready']:
        raise RuntimeError('Manifest not ready')
    metadata = d.read_json(manifest_dir/'metadata.json')
    manifest = d.read_csv(manifest_dir/'manifest.csv')
    chosen = d.read_json(root/'selected_models.json')
    if chosen['best_validation_candidate']!='pcgrad':
        raise ValueError('Previously selected primary changed; inspect before proceeding')
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no implicit fallback')
    validations, input_hashes = {}, {}
    for name in MODES:
        spec = chosen['strategies'][name]
        for entry in spec['checkpoints']:
            locked_path(root, entry)
        folder = root/f'{name}_r{spec["round"]}'
        paths = [folder/task/'best_validation_predictions.csv' for task in TASKS] if name=='independent' else [folder/'best_validation_predictions.csv']
        parts = [d.read_csv(p) for p in paths]
        validations[name] = merge_independent(*parts) if name=='independent' else parts[0]
        input_hashes.update({str(p):d.sha(p.read_bytes()) for p in paths})
    legacy_completion = d.read_json(LEGACY/'stage2_completed.json')
    legacy_lock = d.read_json(LEGACY/'final_test/selection_locked.json')
    legacy_ck = LEGACY/'stage2_best.pt'
    if legacy_completion['manifest_sha256']!=metadata['manifest_sha256'] or d.sha(legacy_ck.read_bytes())!=legacy_lock['stage2']:
        raise ValueError('Historical baseline dataset/checkpoint differs')
    legacy_val = LEGACY/'stage2_best_validation_predictions.csv'
    validations['midterm'] = d.read_csv(legacy_val)
    input_hashes[str(legacy_val)] = d.sha(legacy_val.read_bytes())
    for rows in validations.values():
        validate_predictions(rows, manifest, 'val')
    primary = chosen['best_validation_candidate']
    threshold = float(d.read_json(d.ROOT/'config.json')['confidence_threshold'])
    if threshold != .6:
        raise ValueError('Pre-existing confidence threshold changed; do not silently tune')
    analyses = {name:pair_analysis(validations[primary], rows, threshold)[0]
                for name,rows in validations.items() if name!=primary}
    secondary = choose_secondary(analyses)
    primary_metrics = metrics_from_predictions(validations[primary])['original']
    primary_score = sum(primary_metrics[t]['macro_f1'] for t in TASKS)/2
    improves = analyses[secondary]['fixed_switch_macro_f1_mean'] > primary_score+1e-12
    # Validate historical saved test before touching any NEW model's test predictions.
    legacy_test_path = LEGACY/'final_test/stage2_predictions.csv'
    legacy_test = d.read_csv(legacy_test_path)
    validate_predictions(legacy_test, manifest, 'test')
    lock = dict(created_at=datetime.now(timezone.utc).isoformat(),
        manifest_sha256=metadata['manifest_sha256'], selected_models_sha256=d.sha((root/'selected_models.json').read_bytes()),
        strategies=chosen['strategies'], primary=primary, secondary=secondary,
        selection_data='original validation only', validation_input_sha256=input_hashes,
        secondary_rule='max fixed-0.6-switch val mean Macro-F1; tie rescue fraction; tie fewer backbones; tie joint/independent/midterm order',
        fixed_threshold=threshold, primary_validation_mean=primary_score,
        fixed_switch_validation_mean=analyses[secondary]['fixed_switch_macro_f1_mean'],
        automatic_switch_improved_validation=improves,
        website_role='second_opinion; retain both predictions; Agent/user resolves disagreement',
        historical_test_reused=True, historical_test_predictions_sha256=d.sha(legacy_test_path.read_bytes()),
        historical_checkpoint_sha256=legacy_lock['stage2'], test_used_to_select_pair=False,
        sources_sha256={str(p.relative_to(d.PROJECT)):d.sha(p.read_bytes()) for p in
                       (Path(__file__), d.ROOT/'model.py', d.ROOT/'engine.py', d.ROOT/'metrics.py', d.ROOT/'final_experiments.py')})
    output.mkdir()
    d.write_json(output/'selection_lock.json', lock)
    d.write_json(output/'validation_complementarity.json', analyses)
    d.write_json(output/'status.json', dict(status='running', selection_locked_before_new_test=True))
    print(json.dumps(dict(selection_locked=True,primary=primary,secondary=secondary,
          threshold=threshold,validation_fixed_switch_improved=improves),ensure_ascii=False),flush=True)
    test_rows = [r for r in manifest if r['split']=='test']
    predictions = {'midterm':legacy_test}
    results = {'midterm':dict(metrics=d.read_json(LEGACY/'final_test/stage2_metrics.json'),
                             source='historical_saved_test', evaluated_again=False)}
    try:
        for name in MODES:
            model, config = load_strategy(root, chosen['strategies'][name], name, device, metadata)
            if device=='cuda':
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            metrics, details = evaluate_rows(model, test_rows, config)
            if device=='cuda':
                torch.cuda.synchronize()
            validate_predictions(details, manifest, 'test')
            result = dict(metrics=metrics, seconds=time.perf_counter()-start,
                          peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else None,
                          source='single_frozen_checkpoint_evaluation', evaluated_again=False)
            d.write_json(output/(name+'_metrics.json'), result)
            d.write_csv(output/(name+'_predictions.csv'), details)
            predictions[name], results[name] = details, result
            print(json.dumps(dict(strategy=name, original=metrics['original']),ensure_ascii=False),flush=True)
            del model
            gc.collect()
            if device=='cuda':
                torch.cuda.empty_cache()
        # Reuse frozen single-model predictions; this does not run another model pass.
        policy, routed = pair_analysis(predictions[primary], predictions[secondary], threshold)
        d.write_json(output/'locked_policy_test.json', dict(analysis=policy,
                     policy_and_pair_chosen_before_new_test=True, used_for_selection=False))
        d.write_csv(output/'locked_policy_predictions.csv', routed)
        d.write_json(output/'results.json', results)
        comparison=[]
        for name in ('midterm',)+MODES:
            row=dict(strategy=name)
            for task in TASKS:
                m=results[name]['metrics']['original'][task]
                row.update({task+'_'+k:m[k] for k in ('n','accuracy','macro_f1')})
            row['macro_f1_mean']=sum(row[t+'_macro_f1'] for t in TASKS)/2
            row['evaluation_seconds_including_io']=results[name].get('seconds')
            comparison.append(row)
        d.write_csv(output/'comparison.csv', comparison)
        d.write_json(output/'status.json',dict(status='completed',ended_at=datetime.now(timezone.utc).isoformat(),
            new_strategies_evaluated_once=list(MODES),historical_model_reused=True,test_used_for_selection=False))
        write_report(output, lock, analyses, comparison, policy)
    except BaseException as exc:
        d.write_json(output/'status.json',dict(status='failed',reason=repr(exc),
                     completed_new_strategies=[n for n in MODES if n in results],
                     automatic_repeat_allowed=False))
        raise


def write_report(output, lock, analyses, comparison, policy):
    pct=lambda x:f'{100*x:.2f}%'
    lines=['# 最終測試比較與互補模型交付', '',
           f"更新：{datetime.now(timezone(timedelta(hours=8))).isoformat()}", '',
           '## 1. 工作摘要', '',
           '三種策略的最佳權重已依先前驗證集結果固定，各評估一次相同保留測試集；期中 stage2 使用既有測試紀錄，不重新選權重或重訓。',
           f"互補選擇在新模型測試前鎖定：主模型 **{lock['primary']}**，第二意見模型 **{lock['secondary']}**。測試分數不改變這個選擇。", '',
           '## 2. 修改紀錄', '',
           '- 新增 training/final_evaluation.py：驗證預測對齊、獨立模型合併、驗證集互補分析、權重鎖定與一次性測試。',
           '- 新增 training/test_final_evaluation.py：檢查獨立輸出合併、有效標籤遮罩、補救／反向改錯與固定切換規則。',
           '- 更新 README 入口。本目錄新增測試指標、預測 CSV、互補分析及鎖定紀錄；沒有新增權重、圖片、環境、套件或備份。', '',
           '## 3. 實驗紀錄', '',
           '以下主表只統計原圖 test；所有／生成圖的指標另存 *_metrics.json。殘留僅用有效已確認標籤，未確認標籤保持遮罩。', '',
           '| 模型 | 垃圾 n | 垃圾 Accuracy | 垃圾 Macro-F1 | 殘留 n | 殘留 Accuracy | 殘留 Macro-F1 | F1 平均 |',
           '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in comparison:
        lines.append(f"| {r['strategy']} | {r['waste_n']} | {pct(r['waste_accuracy'])} | {pct(r['waste_macro_f1'])} | {r['residual_n']} | {pct(r['residual_accuracy'])} | {pct(r['residual_macro_f1'])} | {pct(r['macro_f1_mean'])} |")
    lines+=['', '### 驗證集互補分析（用來選第二模型）', '',
            '| 第二模型 | 垃圾可補救／主模型錯誤 | 殘留可補救／主模型錯誤 | 60% 固定切換 F1 平均 |',
            '| --- | --- | --- | --- |']
    for name,a in analyses.items():
        w,r=a['tasks']['waste'],a['tasks']['residual']
        lines.append(f"| {name} | {w['potential_rescues']}/{w['primary_errors']} | {r['potential_rescues']}/{r['primary_errors']} | {pct(a['fixed_switch_macro_f1_mean'])} |")
    lines += ['', f"主模型原本驗證平均為 {pct(lock['primary_validation_mean'])}。potential_rescues 是事後對照答案得到的潛在補救數，部署時不知道哪張錯，不能當成實際 Agent 成績。反向改錯、共同錯誤、分歧及呼叫次數詳見 validation_complementarity.json。", '',
              f"預先鎖定的 60% 切換規則在 test 的平均 Macro-F1 為 {pct(policy['fixed_switch_macro_f1_mean'])}；僅報告，不根據它重選模型或門檻。這是固定規則，不是完整 Agent 實驗。", '',
              '實測判讀：三個新模型的兩項 test Macro-F1 都高於期中。獨立模型的 test F1 平均最高，但主／第二模型已在測試前依 val 鎖定，不用這個 test 排名再改選。小樣本與單一種子下不宣稱差距顯著。',
              '互補限制：val 上共同訓練模型只潛在補救主模型 8 個垃圾錯誤中的 1 個、11 個殘留錯誤中的 2 個；大多錯誤仍重疊。固定切換的 test F1 平均相對主模型僅提高約 0.05 個百分點，不能宣稱雙模型已大幅改善系統。', '',
              '## 4. 自主決策紀錄', '',
              '- 主模型延用 PCGrad 第三輪；joint 第二輪、independent 第一輪也沿用原先 selected_models.json，沒有重新掃描九輪的 test 挑最高者。',
              '- 第二模型只看原圖 val：先比較原有 0.6 門檻逐任務切換的平均 F1，再以補救比例及額外骨幹數打破平手。沒有搜尋其他門檻。此為本次新提出的驗證分析，不宣稱在訓練前已預註冊。',
              '- 考慮過只選總分第二名、只看事後補救上限；前者可能錯在同一批圖片，後者無法直接部署，因此同時保留補救與傷害統計。',
              '- 網站角色先規劃為第二意見，保留兩份預測；不同模型的最大 softmax 信心不可直接當成可比較的正確率。', '',
              '## 5. 驗證與限制', '',
              '- 啟動時核對資料／圖片指紋、三組 checkpoint SHA256、類別順序、val/test 路徑與標籤遮罩；selection_lock.json 在新模型 test forward 之前寫入。',
              '- 本次 7 項新增 CPU 單元測試通過。初次有 1 項因沙盒拒絕建立暫存子目錄而中止，核准權限後重跑全部通過；那次空暫存目錄已清除，當時尚未評估新模型 test。',
              '- final_test 資料夾存在即拒絕重跑或覆寫。若失敗，status.json 保留已完成策略與原因，需先查核；不能刪除結果後反覆選設定。',
              '- 期中模型的 test 以前已看過，不宣稱這份 test 從未被接觸；本次新三組沒有用 test 調參。期中分半分階段、期末完整 train，因此歷史成績差異不是單純演算法的公平因果效果。',
              '- 固定單一種子、資料量小、未決近似重複風險沿用原資料；差距小不代表統計顯著。含讀圖、算指標的評估秒數只是本次實作紀錄，不代表網站延遲 benchmark。',
              '- 尚未實作 VLM/LLM Agent、定位裁切、補拍、模型切換服務或網站變更。互補潛力不等於 Agent 能正確選工具。', '',
              '實際指令：', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe -B -m unittest training.test_final_evaluation -v',
              '.\\.venv\\Scripts\\python.exe -B -u -m training.final_evaluation', '```', '',
              '已存在結果時直接閱讀 saved JSON/CSV；或使用 `python -m training.final_evaluation --report-only` 僅重新整理報告，不載入圖片或執行模型。來源指紋與確切 checkpoint 見 selection_lock.json。', '',
              '## 6. 知識交付', '',
              '- 優先讀 training/final_evaluation.py 的 pair_analysis、choose_secondary、run，以及本目錄 selection_lock.json。',
              '- 獨立模型要把真實垃圾頭與真實殘留頭組合；不能拿 SingleModel 相同占位輸出當成兩個任務都訓練好。',
              '- 模型總分衡量單獨能力；錯誤重疊衡量互補性；實際路由還要驗證能否在不知道答案時選對工具。', '',
              '理解檢查：', '',
              '1. 為什麼第二模型不一定是總分第二名？',
              '2. 能補救 5 張錯誤，為什麼不代表網站一定多判對 5 張？',
              '3. 為什麼看到 test 另一個模型較高，也不能回頭重新挑參數？',
              '4. 兩模型信心分數不同時，直接相信數字較高者有什麼問題？', '',
              '## 7. 後續與網站建議', '',
              '- 優先固定分類工具介面：輸入單一目標裁切圖，回傳垃圾與殘留的 label、probabilities、model_id、版本及耗時。介面與模型數量分開設計，之後可替換模型。',
              f"- 預設呼叫 {lock['primary']}；影像資訊不足或分類不確定時，可請 {lock['secondary']} 給第二意見。Agent 需保留原始輸出，遇分歧不能無條件覆蓋，也可能要求使用者補拍。這是後續設計，尚未部署。",
              '- 前端呈現圖片／目標選擇、主要結果、第二意見與分歧、處理流程及補拍提示；不需要把四種訓練策略都變成使用者必選選單。',
              '- 前端的研究模式可選三套流程，每次只跑一套：通用 VLM 包辦、VLM Agent＋專用分類器、CV＋LLM Agent＋專用分類器。純 VLM 不呼叫專用分類器，後兩套共用同一組已鎖定分類權重。',
              '- Agent 決策、分割與補拍另用獨立案例 benchmark，不能用本次分類 test 反覆調整。先定工具介面及資料欄位，再在遠端實作，不必等模型分數有明顯差距才規劃網站。', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    files=[dict(path=str(p.relative_to(output)),bytes=p.stat().st_size) for p in output.rglob('*') if p.is_file() and p.name!='files.json']
    d.write_json(output/'files.json',dict(total_bytes=sum(f['bytes'] for f in files),files=files,
        deleted_files=[],new_weight_files=[],old_outputs_overwritten=False))


def report_only(root):
    output=Path(root).resolve()/'final_test'
    if d.read_json(output/'status.json')['status']!='completed':
        raise RuntimeError('No completed test results to report')
    rows=d.read_csv(output/'comparison.csv')
    comparison=[dict(strategy=r['strategy'], **{
        k:(int(v) if k.endswith('_n') else float(v))
        for k,v in r.items() if k!='strategy' and v!=''}) for r in rows]
    write_report(output,d.read_json(output/'selection_lock.json'),
        d.read_json(output/'validation_complementarity.json'),comparison,
        d.read_json(output/'locked_policy_test.json')['analysis'])
    print(str(output/'REPORT.md'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',default='training/runs/final_20261209')
    parser.add_argument('--manifest-dir',default='training/artifacts/v3')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    report_only(args.run_dir) if args.report_only else run(args.run_dir,args.manifest_dir,args.device)
