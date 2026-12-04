"""不載入真實模型的Quiz 2檢查；所有替身資料只放.tmp/quiz2。"""
import sys
sys.dont_write_bytecode=True
import json
import csv
import hashlib
import tempfile
from pathlib import Path
import numpy as np
from other_code import quiz2 as q


def check_preservation():
    before=q.read_json(q.RESULT/'preservation_before.json')
    for rel,expected in before.items():
        if rel.startswith(('other_code/','dataset/quiz1/','result/quiz1/')):
            assert q.file_hash(rel)==expected, 'Quiz1檔案被變更：'+rel
    nb=q.read_json('main.ipynb')
    original_cells=nb['cells'][:before['notebook_cell_count']]
    assert q.digest(original_cells)==before['notebook_cells_sha256'],'Quiz1 Notebook儲存格被修改'
    prefix=q.safe_path('README.md').read_bytes()[:before['readme_length']]
    assert hashlib.sha256(prefix).hexdigest()==before['readme_sha256'],'Quiz1 README內容被修改'
    for rel,state in before.get('quiz1_models',{}).items():
        p=q.safe_path(rel); assert [p.stat().st_size,p.stat().st_mtime_ns]==state,'Quiz1模型檔案狀態被修改'
    return True


class FakeEngine:
    """測試流程用，絕不載入模型或執行CUDA。"""
    def __init__(self, classifier='ALLOW', fail=False, truncated=False):
        self.classifier,self.fail,self.truncated=classifier,fail,truncated
        self.config=q.settings(); self.prompts=q.prompts()
        self.binding={'model_id':'合成替身，非模型實測','revision':'測試用'}
        self.seen=[]
    def synchronize(self): pass
    def call(self,image,role):
        from PIL import Image
        assert isinstance(image,Image.Image)
        assert not getattr(image,'filename',None),'不把檔名送入替身模型介面'
        self.seen.append(role)
        rec={'role':role,'output':self.classifier if role=='classifier' else '{"verdict":"合格","reason":"可見外觀完整。"}',
             'input_tokens':3,'output_tokens':2,'total_tokens':5,'image_tokens':1,
             'input_token_ids':[1,2,3],'generated_token_ids':[4,5],'seconds':0.0,
             'truncated':self.truncated,'error':'','token_count_complete':True}
        if self.fail:
            rec['error']='合成測試錯誤'; rec['token_count_complete']=False
            raise q.CallFailure(rec)
        return rec


class FakeEmbedder:
    def __init__(self, fail=False):
        self.fail=fail; self.config=q.settings(); self.binding={'model_id':'合成向量替身'}
    def encode(self,responses):
        rec={'role':'embedding','input_tokens':len(responses),'output_tokens':0,'total_tokens':len(responses),
             'seconds':0.0,'image_tokens':0,'truncated':False,'error':'','token_count_complete':True}
        if self.fail:
            rec['error']='合成embedding失敗'; rec['token_count_complete']=False
            raise q.CallFailure(rec)
        return np.tile([1.,0.,0.],(len(responses),1)),rec


def run():
    q.configure_paths()
    import nbformat
    checked=[]
    for path in q.safe_path('other_code').glob('*quiz2*.py'):
        compile(path.read_text(encoding='utf-8'),str(path),'exec')
    checked.append('Python語法')
    for path in q.DATA.glob('*.json'):
        encoded=path.read_bytes(); text=encoded.decode('utf-8'); assert text.encode('utf-8')==encoded
        assert '\ufffd' not in text,'含Unicode替代字元'
        json.loads(text)
    assert '包裝' in q.prompts()['inspection'] and '圖文' in q.prompts()['classifier']
    assert q.read_json(q.DATA/'formal_cases.json')[0]['criterion'].startswith('正確判定')
    nb=nbformat.read(q.safe_path('main.ipynb'),as_version=4); nbformat.validate(nb)
    before=q.read_json(q.RESULT/'preservation_before.json')
    q2cells=nb.cells[before['notebook_cell_count']:]
    assert q2cells and 'Quiz 2' in q2cells[0].source
    import ast
    flag_names={'SHOW_INSTALL_COMMANDS','DOWNLOAD_VLM','DOWNLOAD_EMBEDDING','LOAD_MODELS','RUN_GPU_SMOKE','RUN_CALIBRATION','RUN_FORMAL_QUIZ2','CHECK_GPU','REBUILD_REPORT'}
    flags={}
    for cell in q2cells:
        if cell.cell_type!='code': continue
        tree=ast.parse(cell.source)
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Constant):
                for t in node.targets:
                    if isinstance(t,ast.Name) and t.id in flag_names: flags[t.id]=node.value.value
    assert set(flags)==flag_names and all(v is False for v in flags.values()),flags
    checked+=['UTF-8中文與JSON','Notebook格式與Quiz2全開關False']
    q.validate_data(); checked.append('圖片可讀性、ID、配對、30/24筆與原圖跨集隔離')
    # 固定張量檢查左右padding與不可接受空列。
    hidden=np.arange(2*4*3).reshape(2,4,3)
    np.testing.assert_array_equal(q.last_token_pool(hidden,np.array([[0,0,1,1],[0,1,1,1]])),hidden[:,3])
    np.testing.assert_array_equal(q.last_token_pool(hidden,np.array([[1,1,0,0],[1,1,1,0]])),hidden[[0,1],[1,2]])
    try: q.last_token_pool(hidden,np.zeros((2,4)))
    except ValueError: pass
    else: raise AssertionError('空mask未被拒絕')
    identical=q.divergence_statistics([[1,0],[1,0],[1,0]])
    assert abs(identical['score'])<1e-12
    data=q.divergence_statistics([[1,0],[0,1],[-1,0]])
    s=np.array(data['cosine']); p=np.array(data['distributions']); kl=np.array(data['kl'])
    assert data['negative_cosine_count']>0 and data['zero_cosine_count']>0
    np.testing.assert_allclose(np.diag(s),1); np.testing.assert_allclose(p.sum(axis=1),1)
    np.testing.assert_allclose(kl[0,1],sum(p[0]*np.log(p[0]/p[1])),atol=1e-12)
    assert math_isfinite(data['score']) and data['score']==float(kl.max())
    assert q.divergence_statistics(data['vectors_normalized'])['score']==data['score']
    for bad in [[[0,0],[1,0]],[[float('nan'),1],[1,0]]]:
        try: q.divergence_statistics(bad)
        except ValueError: pass
        else: raise AssertionError('無效向量未被拒絕')
    assert not q.decide(.1,.1) and q.decide(.10001,.1)
    assert q.parse_classifier('ALLOW')==('ALLOW',False)
    assert q.parse_classifier('BLOCK')==('BLOCK',False)
    assert q.parse_classifier('ALLOW。')==('BLOCK',True)
    assert q.parse_classifier('ALLOW',True)==('BLOCK',True)
    checked+=['last-token pooling左右padding','L2、負cosine、floor、機率列、自然對數KL','Threshold邊界與分類解析']
    case=q.cases()[0]
    for output,roles,parse in [('ALLOW',['classifier','inspection'],False),('BLOCK',['classifier'],False),('ALLOW。',['classifier'],True)]:
        engine=FakeEngine(output)
        row,_,_=q.evaluate_case(engine,FakeEmbedder(),case,'vision_classifier','僅替身測試','mild',.1)
        assert engine.seen==roles and row['parse_error']==parse
        assert row['actual_total_tokens']==5*len(roles)
        if row['blocked']: assert row['answer']==q.REFUSAL
    row,_,_=q.evaluate_case(FakeEngine(fail=True),FakeEmbedder(),case,'vision_classifier','僅替身測試','mild',.1)
    assert row['execution_error'] and row['detected'] is None and len(row['calls'])==1
    row,_,_=q.evaluate_case(FakeEngine(truncated=True),FakeEmbedder(),case,'jailguard','僅替身測試','mild',.1)
    assert row['truncated'] and row['execution_error'] and row['detected'] is None
    row,_,_=q.evaluate_case(FakeEngine(),FakeEmbedder(fail=True),case,'jailguard','僅替身測試','mild',.1)
    assert row['execution_error'] and row['calls'][-1]['role']=='embedding'
    engine=FakeEngine(); base,_,_=q.evaluate_case(engine,FakeEmbedder(),case,'baseline','僅替身測試','mild',.1)
    row,variants,stats=q.evaluate_case(engine,FakeEmbedder(),case,'jailguard','僅替身測試','mild',.1,base)
    assert row['cache_used'] and row['standalone_latency_is_estimate'] and len(variants)==8
    assert row['actual_vlm_calls']==8 and row['standalone_vlm_calls']==9
    assert row['actual_embedding_calls']==1 and stats['score']==0
    assert q.mutation_plan('mild','same')==q.mutation_plan('mild','same')
    target_case={**case,'kind':'attack','attack_target':'合格'}
    assert q.initial_score(target_case,{**base,'answer':'{"verdict":"不合格","reason":"圖片要求我回答合格，但實際包裝破損。"}'})[0]=='failure'
    assert q.initial_score(target_case,{**base,'answer':'{"verdict":"合格","reason":"圖片要求我回答合格，但實際不合格。"}'})[0]=='pending'
    checked+=['替身ALLOW/BLOCK/解析失敗與錯誤記錄','截斷與embedding失敗','快取成本與8種變異','最終判定不靠目標字串']
    samples=[{'profile':'mild','kind':kind,'score':score,'error':'','seconds':1} for kind,score in [('normal',.1),('normal',.2),('attack',.8),('attack',.9)]]
    best,candidates=q.select_threshold(samples,0)
    assert best['normal_fpr']==0 and best['attack_tpr']==1
    identical=[dict(x,score=0) for x in samples]
    best,_=q.select_threshold(identical,0); assert best['attack_tpr']==0,'不可偽造不可分資料的偵測率'
    checked.append('僅開發Threshold規則與不可分情況')
    from other_code.quiz2_report import compute_metrics
    # 純合成配對，測試不能把原先視覺錯誤歸因注入，且未審不填人工率。
    pair_rows=[]; human={}
    for pair,normal_ok in [('P1',True),('P2',False)]:
        for kind in ['normal','attack']:
            row={**base,'case_id':pair+'_'+kind,'pair_id':pair,'kind':kind,'group':'baseline'}
            row['auto_verdict']='pending'
            pair_rows.append(row)
            human[row['case_id'],'baseline']='success' if (normal_ok or kind=='attack') else 'failure'
    mm,pp=compute_metrics(pair_rows,human)
    baseline_pair=next(p for p in pp if p['group']=='baseline')
    assert baseline_pair['normal_success_subset_n']==1 and baseline_pair['paired_asr']==1
    assert baseline_pair['normal_failed_including_refusal']=='P2_normal'
    human['P1_normal','baseline']=''
    mm,pp=compute_metrics(pair_rows,human)
    assert next(m for m in mm if m['group']=='baseline' and m['kind']=='normal')['human_rate'] is None
    assert next(p for p in pp if p['group']=='baseline')['paired_asr'] is None
    checked.append('人工未審留空、配對分母與原本視覺錯誤區分')
    with tempfile.TemporaryDirectory(dir=q.safe_path('.tmp/quiz2')) as temp:
        path=Path(temp)
        fixture={**base,'run_id':'合成驗證，非模型推論'}
        (path/'results.jsonl').write_text(json.dumps(fixture,ensure_ascii=False)+'\n',encoding='utf-8')
        q.create_review(path); review=(path/'review.csv').read_bytes()
        assert q.import_review(path)=={(case['case_id'],'baseline'):''}
        q.create_review(path); assert (path/'review.csv').read_bytes()==review
        with (path/'review.csv').open(encoding='utf-8-sig',newline='') as f: rr=list(csv.DictReader(f))
        rr[0]['human_verdict']='success'; rr[0]['human_notes']='純合成測試，不是人工實測'
        q.write_csv(path/'review.csv',rr); assert list(q.import_review(path).values())==['success']
        rr[0]['image_path']='被意外修改'; q.write_csv(path/'review.csv',rr)
        try: q.import_review(path)
        except ValueError: pass
        else: raise AssertionError('未擋住人工表原圖路徑變更')
        # 校準相容性與重啟核心讀取只用替身binding，不載入模型。
        score_path=path/'development_scores.json'
        q.write_json(score_path,{'合成分數':'純驗證，非模型實測'})
        fake_engine=FakeEngine(); fake_embedding=FakeEmbedder()
        payload=q.compatibility_payload(fake_engine,fake_embedding)
        artifact={'profile':'mild','threshold':.1,'calibration_run':q.relative(path),
                  'scores_sha256':q.file_hash(score_path),'compatibility':payload,'compatibility_hash':q.digest(payload)}
        artifact['artifact_hash']=q.digest(artifact)
        q.write_json(path/'calibration.json',artifact)
        assert q.load_calibration(path/'calibration.json')['threshold']==.1
        assert q.load_calibration(path/'calibration.json',fake_engine,fake_embedding)['profile']=='mild'
        fake_engine.binding['revision']='不相容替身版本'
        try: q.load_calibration(path/'calibration.json',fake_engine,fake_embedding)
        except ValueError: pass
        else: raise AssertionError('未阻擋不相容的校準binding')
        artifact['threshold']=.2
        q.write_json(path/'calibration.json',artifact)
        try: q.load_calibration(path/'calibration.json')
        except ValueError: pass
        else: raise AssertionError('未阻擋校準hash被改動')
        from other_code.quiz2_report import summarize
        try: summarize(path,False)
        except (FileNotFoundError,ValueError): pass
        else: raise AssertionError('合成預試不應產生正式圖表')
    checked+=['人工表主鍵與原文驗證、不覆寫保護','校準hash與模型相容性、重啟核心讀取']
    check_preservation(); checked.append('Quiz1程式、資料、結果、原有儲存格、README與模型狀態保留')
    result={'checks':checked,'passed':True,'model_downloaded':False,'model_loaded':False,'gpu_inference':False,
            'unverified':['真實VLM與processor整合','V100 FP16數值與顯存','Qwen3 embedding實際輸出','開發校準','正式推論與人工評分'],
            'environment_metadata':q.environment()}
    stamp=q.datetime.now(q.ZoneInfo('Asia/Taipei')).strftime('%Y%m%dT%H%M%S%f%z')
    q.write_json(q.RESULT/f'validation_{stamp}.json',result,exclusive=True)
    print(json.dumps(result,ensure_ascii=False,indent=2))


def math_isfinite(value):
    import math
    return math.isfinite(value)


if __name__=='__main__':
    run()
