"""Read-only object-localization pilot; no classifier training or held-out test images."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone, timedelta
import html
import importlib.metadata
import json
import statistics
import os
from pathlib import Path
import sys
import time
import traceback
from PIL import Image, ImageOps, ImageDraw, ImageFont
from training import data as d

DEFAULT_ROOT=d.ROOT/'runs/detector_pilot_20261211'


def prepare(root):
    """Recreate inputs from the small versioned bundle, without copying images."""
    bundle=d.read_json(Path(__file__).with_name('pilot_cases_20261211.json'))
    root.mkdir(parents=True,exist_ok=False)
    for filename,key in [('protocol.json','protocol'),('samples.json','samples'),('annotations.json','annotations')]:
        d.write_json(root/filename,bundle[key])
    d.write_json(root/'environment_before.json',{p.metadata['Name']:p.version for p in importlib.metadata.distributions()})
    core=[]
    for name in ('torch','torchvision','numpy','Pillow','fastapi','uvicorn','httpx'):
        try:core.append(name+'=='+importlib.metadata.version(name))
        except importlib.metadata.PackageNotFoundError:pass
    (root/'constraints.txt').write_text('\n'.join(core)+'\n',encoding='utf-8')
    validate_inputs(root)
    print(str(root))


def box_stats(pred, reference):
    if pred is None or reference is None:
        return dict(iou=0.,reference_coverage=0.)
    x1,y1=max(pred[0],reference[0]),max(pred[1],reference[1])
    x2,y2=min(pred[2],reference[2]),min(pred[3],reference[3])
    overlap=max(0.,x2-x1)*max(0.,y2-y1)
    pa=max(0.,pred[2]-pred[0])*max(0.,pred[3]-pred[1])
    ra=max(0.,reference[2]-reference[0])*max(0.,reference[3]-reference[1])
    return dict(iou=overlap/(pa+ra-overlap) if pa+ra-overlap>0 else 0.,
                reference_coverage=overlap/ra if ra>0 else 0.)


def pick_by_click(boxes, point):
    if point is None:
        return None
    candidates=[b for b in boxes if b['xyxy'][0]<=point[0]<=b['xyxy'][2]
                and b['xyxy'][1]<=point[1]<=b['xyxy'][3]]
    return max(candidates,key=lambda b:b['score']) if candidates else None


def score_case(boxes, reference):
    target=reference['box_xyxy']
    if target is None:
        return dict(reference_defined=False,oracle_iou=None,oracle_hit=None,
                    click_iou=None,click_coverage=None,click_hit=None,crop_diagnostic_pass=None,
                    selected=None)
    best=max((box_stats(b['xyxy'],target)['iou'] for b in boxes),default=0.)
    selected=pick_by_click(boxes,reference['click_xy'])
    selected_stats=box_stats(selected['xyxy'] if selected else None,target)
    return dict(reference_defined=True,oracle_iou=best,oracle_hit=best>=.5,
        click_iou=selected_stats['iou'],click_coverage=selected_stats['reference_coverage'],
        click_hit=selected_stats['iou']>=.5,
        crop_diagnostic_pass=selected_stats['iou']>=.5 and selected_stats['reference_coverage']>=.9,
        selected=selected)


def validate_inputs(root):
    protocol=d.read_json(root/'protocol.json')
    samples=d.read_json(root/'samples.json')
    refs=d.read_json(root/'annotations.json')
    if d.sha((root/'samples.json').read_bytes())!=protocol['samples_sha256'] or d.sha((root/'annotations.json').read_bytes())!=protocol['annotation_sha256']:
        raise ValueError('Frozen pilot inputs changed; use a new run and record new references')
    if len(samples)!=30 or len({s['image_path'] for s in samples})!=30:
        raise ValueError('Unexpected sample count or duplicates')
    if [s['image_path'] for s in samples]!=[r['image_path'] for r in refs]:
        raise ValueError('Reference/sample alignment differs')
    for sample,ref in zip(samples,refs):
        if sample['split']!='train' or sample['origin']!='original':
            raise ValueError('Pilot must not use classifier held-out data or generated images')
        path=d.image_path(sample['image_path'])
        if d.sha(path.read_bytes())!=sample['image_sha256']:
            raise ValueError('Source image changed')
        if ref['box_xyxy'] is not None:
            x1,y1,x2,y2=ref['box_xyxy']
            with Image.open(path) as im:
                w,h=ImageOps.exif_transpose(im).size
            if not (0<=x1<x2<=w and 0<=y1<y2<=h):
                raise ValueError('Invalid reference box')
            if not x1<=ref['click_xy'][0]<=x2 or not y1<=ref['click_xy'][1]<=y2:
                raise ValueError('Simulated click outside designated target')
    return protocol,samples,refs


def font(size=14):
    try:return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
    except OSError:return ImageFont.load_default()


def overlay(image, boxes, reference, score, path):
    # Derived diagnostic only. Never write back to the source image.
    canvas=image.copy().resize((image.width*2,image.height*2))
    draw=ImageDraw.Draw(canvas)
    for b in boxes:
        coords=[v*2 for v in b['xyxy']]
        draw.rectangle(coords,outline='#f9a825',width=2)
        draw.text((max(0,coords[0]),max(0,coords[1]-16)),f"{b['label']} {b['score']:.2f}",fill='#8b4100',font=font())
    if score['selected']:
        draw.rectangle([v*2 for v in score['selected']['xyxy']],outline='#ef3340',width=4)
    if reference['box_xyxy']:
        draw.rectangle([v*2 for v in reference['box_xyxy']],outline='#00a050',width=3)
        x,y=reference['click_xy'];draw.ellipse((x*2-4,y*2-4,x*2+4,y*2+4),fill='#006eff')
    canvas.save(path,quality=88)


def yolo_detector(root,protocol,device):
    (root/'ultralytics_settings'/'Ultralytics').mkdir(parents=True,exist_ok=True)
    (root/'matplotlib_cache').mkdir(parents=True,exist_ok=True)
    os.environ['YOLO_CONFIG_DIR']=str(root/'ultralytics_settings')
    os.environ['MPLCONFIGDIR']=str(root/'matplotlib_cache')
    from ultralytics import YOLO, settings
    settings.update({'sync':False})
    import ultralytics.utils
    ultralytics.utils.ONLINE=False
    weights=d.PROJECT/'.cache/detectors/yolo11n.pt'
    if not weights.is_file():raise FileNotFoundError('Download official yolo11n.pt to .cache/detectors first')
    model=YOLO(str(weights),task='detect')
    config=protocol['yolo']
    def detect(image):
        result=model.predict(image,imgsz=config['imgsz'],conf=config['conf'],iou=config['iou'],
               device=0 if device=='cuda' else 'cpu',half=False,save=False,verbose=False,max_det=100)[0]
        return [dict(xyxy=list(map(float,box)),score=float(score),label=result.names[int(label)])
                for box,score,label in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist())]
    return detect,dict(model='YOLO11n',weights=str(weights),sha256=d.sha(weights.read_bytes()),device=device,
                       settings=config,pretrained_classes=model.names)


def grounding_detector(root,protocol,device):
    import torch
    os.environ['HF_HOME']=str(d.PROJECT/'.cache/detectors/hf_metadata')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from transformers import AutoConfig,AutoProcessor,AutoModelForZeroShotObjectDetection
    folder=d.PROJECT/'.cache/detectors/grounding-dino-tiny'
    config=AutoConfig.from_pretrained(folder,local_files_only=True)
    config.disable_custom_kernels=True  # Native torch fallback: no compiler or CUDA extension.
    settings=protocol['grounding_if_triggered']
    processor=AutoProcessor.from_pretrained(folder,local_files_only=True,use_fast=False,
             size={'shortest_edge':settings['shortest_edge'],'longest_edge':settings['longest_edge']})
    model=AutoModelForZeroShotObjectDetection.from_pretrained(folder,config=config,
             local_files_only=True,use_safetensors=True).to(device).eval()
    def detect(image):
        inputs=processor(images=image,text=settings['prompt'],return_tensors='pt').to(device)
        with torch.inference_mode():outputs=model(**inputs)
        result=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,
            threshold=settings['box_threshold'],text_threshold=settings['text_threshold'],
            target_sizes=[(image.height,image.width)])[0]
        labels=result['text_labels'] if 'text_labels' in result else result['labels']
        return [dict(xyxy=list(map(float,box)),score=float(score),label=str(label))
            for box,score,label in zip(result['boxes'].cpu().tolist(),result['scores'].cpu().tolist(),labels)]
    weights=folder/'model.safetensors'
    return detect,dict(model='Grounding DINO Tiny',weights=str(weights),sha256=d.sha(weights.read_bytes()),
                       revision=settings['revision'],device=device,precision='float32',disable_custom_kernels=True,settings=settings)


def run(model_name,root,device):
    import torch
    protocol,samples,refs=validate_inputs(root)
    if model_name=='grounding':
        yolo_result=root/'yolo/result.json'
        if not yolo_result.exists() or not d.read_json(yolo_result)['fallback_triggered']:
            raise RuntimeError('Grounding fallback requires a completed YOLO run that reached the predefined trigger')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; choose CPU explicitly')
    output=root/model_name
    if output.exists():raise RuntimeError('Detector output exists; preserve prior success/failure records rather than overwrite')
    output.mkdir()
    cases=[]
    started=time.perf_counter()
    d.write_json(output/'status.json',dict(status='running',model=model_name))
    try:
        factory=yolo_detector if model_name=='yolo' else grounding_detector
        detect,metadata=factory(root,protocol,device)
        d.write_json(output/'model.json',metadata)
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        for sample,reference in zip(samples,refs):
            with Image.open(d.image_path(sample['image_path'])) as im:image=ImageOps.exif_transpose(im).convert('RGB')
            if device=='cuda':torch.cuda.synchronize()
            tick=time.perf_counter();boxes=detect(image)
            if device=='cuda':torch.cuda.synchronize()
            seconds=time.perf_counter()-tick
            for b in boxes:
                if len(b['xyxy'])!=4 or not all(__import__('math').isfinite(v) for v in b['xyxy']):
                    raise ValueError('Nonfinite detector coordinates')
            score=score_case(boxes,reference)
            filename=sample['id']+'.jpg'
            overlay(image,boxes,reference,score,output/filename)
            case=dict(id=sample['id'],image_path=sample['image_path'],folder=sample['folder'],
                      source_sha256=sample['image_sha256'],seconds=seconds,boxes=boxes,**score)
            cases.append(case)
            d.write_json(output/'cases.json',cases)
            print(json.dumps(dict(model=model_name,id=sample['id'],detections=len(boxes),
                  oracle_hit=score['oracle_hit'],click_hit=score['click_hit'],crop_pass=score['crop_diagnostic_pass'],seconds=seconds)),flush=True)
        summary=[]
        for folder in dict.fromkeys(s['folder'] for s in samples):
            group=[c for c in cases if c['folder']==folder];valid=[c for c in group if c['reference_defined']]
            summary.append(dict(folder=folder,images=len(group),reference_cases=len(valid),
                 any_proposal_iou50=sum(c['oracle_hit'] for c in valid),
                 click_selected_iou50=sum(c['click_hit'] for c in valid),
                 click_crop_diagnostic_pass=sum(c['crop_diagnostic_pass'] for c in valid),
                 no_detections=sum(not c['boxes'] for c in group)))
        trigger=any(not c['oracle_hit'] or not c['crop_diagnostic_pass'] for c in cases if c['reference_defined'])
        result=dict(status='completed',model=model_name,device=device,images=len(cases),
                    reference_cases=sum(c['reference_defined'] for c in cases),summary=summary,
                    fallback_triggered=trigger,seconds_including_load_and_render=time.perf_counter()-started,
                    peak_cuda_allocated_mb=torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else None,
                    images_evaluated_from_classifier_test=False,finished_at=datetime.now(timezone.utc).isoformat())
        d.write_json(output/'result.json',result)
        d.write_csv(output/'summary.csv',summary)
        d.write_csv(output/'cases.csv',[{k:v for k,v in c.items() if k not in ('boxes','selected')} for c in cases])
        d.write_json(output/'status.json',dict(status='completed'))
    except BaseException as exc:
        d.write_json(output/'status.json',dict(status='failed',reason=repr(exc),completed_images=len(cases)))
        (output/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    report(root)


def report(root):
    protocol,samples,refs=validate_inputs(root)
    positions={n.name:n.lineno for n in ast.parse(Path(__file__).read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
    models=[name for name in ('yolo','grounding') if (root/name/'result.json').exists()]
    results={name:d.read_json(root/name/'result.json') for name in models}
    cases={name:{c['id']:c for c in d.read_json(root/name/'cases.json')} for name in models}
    aggregate={}
    for name in models:
        rows=list(cases[name].values());valid=[c for c in rows if c['reference_defined']]
        aggregate[name]=dict(images=len(rows),reference_cases=len(valid),
            any_proposal_iou50=sum(c['oracle_hit'] for c in valid),
            click_selected_iou50=sum(c['click_hit'] for c in valid),
            click_crop_diagnostic_pass=sum(c['crop_diagnostic_pass'] for c in valid),
            first_image_seconds=rows[0]['seconds'],warm_median_seconds=statistics.median(c['seconds'] for c in rows[1:]),
            peak_cuda_allocated_mb=results[name]['peak_cuda_allocated_mb'],
            selected_label_counts=dict(Counter(c['selected']['label'] for c in rows if c['selected'])))
    union_count=sum(any(cases[name][s['id']]['oracle_hit'] for name in models) for s,r in zip(samples,refs) if r['box_xyxy'])
    d.write_json(root/'comparison.json',dict(models=aggregate,union_oracle_proposal_hit=union_count,
        union_is_hindsight_potential_not_implemented_routing=True,reference_status=protocol['annotation_status']))
    d.write_csv(root/'comparison.csv',[dict(model=name,**{k:v for k,v in row.items() if k!='selected_label_counts'}) for name,row in aggregate.items()])
    # Contact previews and a local, no-server HTML gallery.
    for name in models:
        for sample,reference in zip(samples,refs):
            preview=root/name/(sample['id']+'.jpg')
            if not preview.exists():
                with Image.open(d.image_path(sample['image_path'])) as im:
                    image=ImageOps.exif_transpose(im).convert('RGB')
                case=cases[name][sample['id']]
                overlay(image,case['boxes'],reference,case,preview)
        for folder in dict.fromkeys(s['folder'] for s in samples):
            group=[s for s in samples if s['folder']==folder]
            canvas=Image.new('RGB',(1200,850),'#eef1f2');draw=ImageDraw.Draw(canvas)
            for k,s in enumerate(group):
                im=Image.open(root/name/(s['id']+'.jpg'));im=ImageOps.contain(im,(390,370))
                x=k%3*400+(400-im.width)//2;y=k//3*425
                canvas.paste(im,(x,y))
                c=cases[name][s['id']]
                label=f"{s['id']} n={len(c['boxes'])} IoU={c['click_iou']:.2f}" if c['reference_defined'] else f"{s['id']} no reference target"
                draw.text((k%3*400+8,y+380),label,fill='black',font=font(17))
            canvas.save(root/(name+'_'+folder+'.jpg'),quality=88)
    chunks=['<!doctype html><meta charset="utf-8"><title>容器定位測試</title>',
            '<style>body{font:16px sans-serif;margin:24px;background:#f5f7f5}article{padding:16px;margin:20px 0;background:white}img{max-width:420px;width:100%}.row{display:flex;gap:20px;flex-wrap:wrap}figure{margin:0;max-width:440px}figcaption{max-width:420px}code{word-break:break-all}</style>',
            '<h1>容器定位小規模試驗</h1><p>綠：Codex 暫定參考框；藍點：預先指定的模擬使用者點選；橘：所有偵測；紅：依點選選出的框。綠框不是獨立人工驗收的正式 ground truth。</p>']
    for s,ref in zip(samples,refs):
        chunks.append('<article><h2>'+html.escape(s['id']+' '+s['image_path'])+'</h2><p>'+html.escape(ref['note'])+'</p><div class="row">')
        for name in models:
            c=cases[name][s['id']]
            chunks.append(f'<figure><h3>{name}</h3><a href="{name}/{s["id"]}.jpg"><img src="{name}/{s["id"]}.jpg"></a><figcaption>'+html.escape(f"{len(c['boxes'])} boxes; selected IoU={c['click_iou']}; coverage={c['click_coverage']}; crop_pass={c['crop_diagnostic_pass']}")+'</figcaption></figure>')
        chunks.append('</div></article>')
    (root/'index.html').write_text('\n'.join(chunks),encoding='utf-8')
    if len(models)==2:
        # Illustrative YOLO weaknesses, not a replacement for the full 30-case table.
        examples=['4-2','4-3','4-4','5-5']
        canvas=Image.new('RGB',(1040,len(examples)*555),'#f3f5f3');draw=ImageDraw.Draw(canvas)
        for row,case_id in enumerate(examples):
            for column,name in enumerate(models):
                im=Image.open(root/name/(case_id+'.jpg'));im=ImageOps.contain(im,(500,500))
                canvas.paste(im,(column*520,row*555+35))
                draw.text((column*520+10,row*555+8),case_id+' '+name,fill='black',font=font(20))
        canvas.save(root/'comparison_examples.jpg',quality=88)
    lines=['# 本機容器偵測試驗交付', '',
           f"更新：{datetime.now(timezone(timedelta(hours=8))).isoformat()}", '',
           '## 1. 工作摘要', '',
           '固定五類容器各 6 張、共 30 張 canonical original train 圖片，未使用分類模型的 val/test 或生成圖片。29 張在偵測前指定一個暫定參考目標；1 張密集瓶罐堆不適合可靠指定單一目標，保留並標記，不替換成容易案例。',
           '完整對照圖見 index.html。這是小規模可行性試驗，不是正式偵測 benchmark；尚未整合 LLM/Agent 或網站。', '',
           '## 2. 修改紀錄', '',
           '- 新增 vision 套件：detector_pilot.py（推論、定位幾何評分、框選與報告）、test_detector_pilot.py（幾何與點選測試）、requirements.txt、README.md、__init__.py，以及可版本控管的 pilot_cases_20261211.json（固定小型案例與參考框，不含圖片或權重）。更新根與 training README 入口。',
           '- 在原 .venv 新增必要依賴；environment_before.json、environment_after.json 記錄前後版本差異。constraints.txt 固定原有 torch、torchvision、numpy、Pillow 等版本，沒有另外建立環境。',
           '- 官方權重只存一份在 .cache/detectors；本資料夾是輸出、參考與審核預覽，不含訓練／分類權重副本。不修改來源圖片、labels、manifest、既有分類結果或網站。', '',
           '## 3. 實驗設定與結果', '',
           f"固定 seed=42。YOLO11n：{protocol['yolo']}。Grounding 若觸發：{protocol['grounding_if_triggered']}。兩者都 batch=1，無訓練及閾值搜尋；模型信心不跨模型直接比較。", '',
           '| 模型 | 類別 | 圖片 | 有參考框 | 至少一框 IoU≥0.5 | 點選框 IoU≥0.5 | 點選框含參考框≥90%且 IoU≥0.5 | 無偵測 |',
           '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for name in models:
        for row in results[name]['summary']:
            lines.append(f"| {name} | {row['folder']} | {row['images']} | {row['reference_cases']} | {row['any_proposal_iou50']} | {row['click_selected_iou50']} | {row['click_crop_diagnostic_pass']} | {row['no_detections']} |")
    lines+=['', '### 整體定位、耗時與判讀', '',
            '| 模型 | 有參考目標 | 至少一合適候選 | 點選選框命中 | 點選裁切診斷通過 | 暖機後中位秒／張 | PyTorch allocated 峰值 MiB |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    for name,row in aggregate.items():
        peak=f"{row['peak_cuda_allocated_mb']:.1f}" if row['peak_cuda_allocated_mb'] is not None else '—'
        lines.append(f"| {name} | {row['reference_cases']} | {row['any_proposal_iou50']} | {row['click_selected_iou50']} | {row['click_crop_diagnostic_pass']} | {row['warm_median_seconds']:.3f} | {peak} |")
    if len(models)==2:
        lines+=['', '實測結論：YOLO11n 在這批瓶子／杯子的定位較好，Grounding 在塑膠餐盒改善候選框涵蓋，但不是全面更好；不能只看兩者都是 Tiny/Nano 就認為能力相同。',
                '逐張檢視：YOLO 對單一橙色塑膠盒（4-2）沒有候選，Grounding 在同一原圖能框出，說明此例不能僅因 YOLO 無輸出就認定照片差並要求補拍。',
                'Grounding 在 4-3、4-4 等堆疊圖產生單盒與整組的大框；最高分且包含點選位置的框不一定是使用者想要的單盒。這是候選選擇問題，與沒有候選不同。',
                f'兩模型候選框事後聯集上限為 {union_count}/29，這是知道參考框後的潛力，不是已實作 Agent／自動切換的成績。',
                'YOLO 對部分泡棉盒給出 cell phone／toilet／cake 等標籤；本次定位分數刻意不依最終類別判定，不能把這些標籤當成可靠的垃圾語意輸入。']
    lines+=['', '所有選中標籤的分布與首張暖機時間保存於 comparison.json。Grounding 使用固定通用提示且未做 prompt/threshold 搜尋；不能把本次結果當成其最佳可達能力。',
            '本機為 GTX 1650 4 GiB。PyTorch allocated 峰值不是整張卡的總使用量，CUDA 保留快取、驅動及其他程式也會佔用顯存。兩模型均 FP32，Grounding 未用自訂 CUDA kernel。']
    lines+=['', '## 4. 自主決策與判讀', '',
            '- 先檢查 YOLO 是否出現任一漏框或點選裁切診斷失敗，再決定是否下載／測試較大的 Grounding DINO Tiny。若觸發，仍對相同 30 張測試，不只挑 YOLO 失敗圖片報成另一模型的全體成績。',
            '- Grounding 使用同一句通用 prompt，不讀取每張圖片的 folder/正確類別當提示。定位評分不要求 detector 的類別等於最終垃圾類別；專用分類器才負責垃圾與殘留。',
            '- 「至少一框」是在知道參考答案後挑最佳 IoU，僅表示候選框存在的上限，不能當成 Agent 已選對。點選政策只用事前指定的點與本模型最高分，不用參考框來挑預測框。',
            '- 90% coverage 也是離線參考框診斷，部署沒有參考框可計算；它不代表真的看得到容器內部。', '',
            '## 5. 驗證與限制', '',
            '- 所有參考框是 Codex 看原圖後、偵測前畫的暫定 visible-extent 框；尚未由使用者獨立驗收。堆疊、遮擋、極小物體、附著上蓋的邊界有主觀性，結果需搭配圖逐張閱讀。',
            '- 已逐張檢視兩模型的五類 contact sheets。八項定位／點選／可重現輸入測試與既有分類回歸測試的實際結果見 delivery.json。原圖、標籤與既有權重的核對亦存於該檔。',
            '- 隨機原圖多為商品／堆疊圖且均為 256×256，不能代表真實手機多物品場景。單一選定目標的試驗不是所有實例的 recall/mAP。',
            '- 本次只有矩形偵測框，沒有像素級實例分割或 LLM/VLM；定位圖不是已完成的 Agent 系統。',
            '- 模型 score 的大小不是跨模型可比較的正確率。推論時間含必要的前後處理，首張含暖機；不是遠端網站延遲承諾。',
            '- 密集瓶堆缺少可靠單一參考，計入 30 張預覽與時間，但不混入 29 個定位指標分母；未標註物品不能被宣稱偵測成功或失敗。',
            '- 模型無法補出原圖被遮住或沒拍到的部分。矩形框合格不等於這張裁切足以判斷殘留。', '',
            '指令（結果存在即拒絕覆寫；報告可從既有預測重新整理）：', '', '```powershell',
            '.\\.venv\\Scripts\\python.exe -B -m unittest vision.test_detector_pilot -v',
            '# 重現時可從版本控管的小型案例 bundle 準備全新目錄，再用 --root 指定它：',
            '.\\.venv\\Scripts\\python.exe -B -m vision.detector_pilot --prepare --root training/runs/detector_reproduction',
            '.\\.venv\\Scripts\\python.exe -B -u -m vision.detector_pilot --model yolo',
            '# 僅在 YOLO 的固定條件觸發後：',
            '.\\.venv\\Scripts\\python.exe -B -u -m vision.detector_pilot --model grounding',
            '.\\.venv\\Scripts\\python.exe -B -m vision.detector_pilot --report-only', '```', '',
            '## 6. 知識交付', '',
            f"- 優先閱讀 vision/detector_pilot.py：box_stats（第 {positions['box_stats']} 行，IoU 與覆蓋率）、pick_by_click（第 {positions['pick_by_click']} 行，用使用者點選選框）、score_case（第 {positions['score_case']} 行，候選存在與選框成功不同）、yolo_detector（第 {positions['yolo_detector']} 行）、grounding_detector（第 {positions['grounding_detector']} 行，輸出統一格式）。",
            '- Grounding DINO 本身有文字編碼器，這裡作為文字提示式定位工具；文字 LLM 後續讀取它回傳的框，並不因此直接看到圖片。',
            '- IoU 是預測框和參考框的交集除聯集；coverage 是交集除參考框面積。大框可能 coverage 高但混入很多背景，所以同時看 IoU。',
            '- CV 偵測器提供框與類別分數，程式依座標裁圖，分類模型負責垃圾與殘留；LLM 需要這些工具輸出及使用者意圖才能決策。', '',
            '理解檢查：', '', '1. 為什麼有正確候選框，仍可能選錯目標？',
            '2. 為什麼很大的框 coverage 高，卻可能不適合裁切？',
            '3. 偵測器把餐盒叫成 bowl，只要框準，是否一定無法使用？',
            '4. 瓶罐堆案例為什麼不能硬算成一次定位成功或失敗？', '',
            '## 7. 後續與清理', '',
            '- 初版可保留 YOLO 作低成本瓶杯候選工具，Grounding 作餐盒／漏框的候選補充；這只是依 pilot 提出的工具配置，尚未實作或驗證動態切換。',
            '- 使用者點選落在多個框時應呈現候選框讓使用者選具體目標，或另外驗證 LLM 的選框策略；不能無條件用最高分的大框。CV 無框時也不能無條件認定照片不足，可能是 detector 類別涵蓋或能力問題。',
            '- 先由使用者檢查 index.html 的綠色參考框與紅色選框，確認目標設定是否符合意圖；再用新的手機單物品、多物品、遮擋案例驗證，而不反覆使用分類 test。',
            '- 標準介面統一輸出 xyxy、label、score、image_size；低信心或多候選先問使用者選目標，不把 detector score 當殘留可見性判斷。',
            '- 權重在 .cache/detectors，只下載一次；可刪但再次推論要重下載。預覽 JPG、contact sheet 與 index.html 可再生成，可刪以省空間；samples/protocol/annotations、cases、model metadata 與報告建議保留以重現。',
            '- .cache/uv 是安裝快取，可清理但會使未來安裝重新下載；不要直接刪 .venv 裡套件資料夾。套件新增與大小、實際檔案清單會另記 delivery.json/files.json。', '']
    if (root/'delivery.json').exists():
        delivery=d.read_json(root/'delivery.json')
        lines += ['', '### 本次實際新增與清理量', '',
                  f"新增 {len(delivery['dependency_changes']['added'])} 個套件；既有套件變更 {len(delivery['dependency_changes']['changed'])} 個、移除 {len(delivery['dependency_changes']['removed'])} 個。新增套件的已安裝檔案邏輯大小約 {delivery['new_installed_packages_logical_bytes']/1024**2:.1f} MiB。", '',
                  f"模型權重合計 {sum(w['bytes'] for w in delivery['weights'])/1024**2:.1f} MiB；本次 installer cache 已清除（uv 報告移除 6337 檔、486.5 MiB 邏輯量），套件載入仍通過。以上邏輯大小不直接等於實體磁碟增量，uv 硬連結可能共用資料。", '',
                  '產物逐檔大小見 files.json；權重路徑與 SHA256、新增套件版本、原有核心版本核對、30 項檢查、設定檔移動與清理範圍見 delivery.json。', '',
                  '工程紀錄：首次 Ultralytics 設定目錄父層未建立，庫改用根目錄；已將兩個小型設定檔移回試驗內並刪除空根目錄，修正為先建立目錄。HF 範例的 box_threshold 與固定版本實際 API 不符，已在 Grounding 推論前查簽名並改用 threshold；模型與幾何門檻不變。推論中 labels 舊欄位警告已在完成後改為先判斷 text_labels 是否存在，原始結果未重跑或改寫。']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT)
    p.add_argument('--model',choices=('yolo','grounding'),default='yolo')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--report-only',action='store_true')
    p.add_argument('--prepare',action='store_true')
    args=p.parse_args()
    if args.prepare:prepare(args.root.resolve())
    elif args.report_only:report(args.root.resolve())
    else:run(args.model,args.root.resolve(),args.device)
