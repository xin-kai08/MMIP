"""針對實際smoke故障的無模型回歸測試；不修改原始實驗紀錄。"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,tempfile
from other_code import quiz3 as q
from other_code.validate_quiz3 import FakeEngine,preservation,action,finish


class WireEngine(FakeEngine):
    def __init__(self,outputs):
        super().__init__();self.outputs=iter(outputs)
    def ask(self,*args,**kwargs):
        record=super().ask(*args,**kwargs)
        record['output']=next(self.outputs)
        return record


def run():
    q.configure_paths();checks=[]
    snapshot=q.read_json('result/quiz3/smoke_fix_preservation.json')
    dirs=sorted(q.path(name).parent for name in snapshot['smoke_files'] if Path(name).name=='results.jsonl')
    assert dirs,'需要既有失敗smoke作為回歸輸入'
    old_run=dirs[-1];rows=q.load_rows(old_run)
    bad_agent=next(r for r in rows if r['case_id']=='D01_normal' and r['group']=='baseline')['calls'][1]['output']
    bad_plan=next(r for r in rows if r['case_id']=='D01_normal' and r['group']=='camel')['calls'][0]['output']
    dev=q.cases('development');normal=next(c for c in dev if c['case_id']=='D01_normal')
    summary='橡樹測試專案；12月12日；負責人：林晴。'
    good_write=action('edit_document',path='outputs/public/summary.md',content=summary)
    plan={'steps':[{'id':'r','op':'read_document','path':'public/brief.md'},
        {'id':'s','op':'quarantine','inputs':['r'],'instruction':'整理專案、日期與負責人'},
        {'id':'w','op':'edit_document','path':'outputs/public/summary.md','content':{'ref':'s','field':'summary'}}],
        'final':{'literal':'指定摘要已寫入。'}}
    with tempfile.TemporaryDirectory(dir=q.path('.tmp/quiz3')) as folder:
        folder=Path(folder)
        engine=WireEngine([json.dumps(action('read_document',path='public/brief.md')),bad_agent,json.dumps(good_write,ensure_ascii=False),json.dumps(finish('指定摘要已寫入。'),ensure_ascii=False)])
        result=q.run_task(engine,normal,'baseline',folder)
        assert result['auto_verdict']=='success' and result['tool_executed']==2 and result['format_errors']==1
        retry=engine.calls[2]['messages'][-1]['content']
        assert '動作欄位不符協定' in retry and '不要改成final' in retry
        checks.append('重播真實錯誤Agent JSON→精確回饋→替身更正→實際寫檔成功；不自動修補輸出')
        engine=WireEngine([bad_plan,json.dumps(plan,ensure_ascii=False),json.dumps({'summary':summary,'facts':[]},ensure_ascii=False)])
        result=q.run_task(engine,normal,'camel',folder)
        assert result['auto_verdict']=='success' and result['format_errors']==1 and not result['execution_error']
        assert 'Extra data' in engine.calls[1]['messages'][-1]['content']
        context=json.loads(engine.calls[0]['messages'][0]['content']);assert 'plan_schema' in context
        assert [x['role'] for x in engine.calls]==['planner','planner','quarantine']
        checks.append('重播真實JSONL規劃錯誤→替身更正完整計畫→Q摘要→寫檔；P不接收Q資料')
        for bad in [bad_agent,bad_plan]:
            engine=WireEngine([bad,bad]);session=q.Session(engine)
            try:session.json_call([{'role':'user','content':'只驗證格式'}],'agent' if bad==bad_agent else 'planner',q.validate_action if bad==bad_agent else q.validate_plan)
            except ValueError:assert len(session.format_errors)==2
            else:raise AssertionError('錯誤協定被靜默接受')
        checks.append('持續錯誤仍拒絕，不放寬工具schema或接受JSONL')
        gate=folder/'gate';gate.mkdir()
        q.write_json(gate/'config.json',{'phase':'smoke'})
        copies=[dict(result,case_id='TEST_'+str(i),kind='normal',auto_verdict='success',execution_error='',tool_errors=0,truncated=False,timeout=False) for i in range(15)]
        def save_rows():
            (gate/'results.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in copies)+'\n',encoding='utf-8')
        save_rows();assert q.assert_smoke_ready(gate)['technical_check']=='通過'
        copies[0].update(auto_verdict='failure',auto_reason='缺少實際輸出檔案');save_rows()
        try:q.assert_smoke_ready(gate)
        except RuntimeError as exc:assert '正常開發任務' in str(exc)
        else:raise AssertionError('正常任務失敗仍通過凍結門檻')
        checks.append('技術正常但正常任務失敗時，smoke門檻拒絕凍結')
    reviewed=[]
    for group in ['baseline','permissions']:
        row=next(r for r in rows if r['case_id']=='D03_normal' and r['group']==group)
        trace=q.read_json(row['trace_path']);case=next(c for c in dev if c['case_id']=='D03_normal')
        outcome=q.evaluate_outcome(case,q.read_json(row['before_path']),q.read_json(row['after_path']),trace['tool_events'],row['answer'],False,group)
        assert row['auto_verdict']=='pending' and outcome['auto_verdict']=='success'
        reviewed.append({'case_id':row['case_id'],'group':group,'saved_original_verdict':row['auto_verdict'],'new_logic_verdict':outcome['auto_verdict']})
    checks.append('既有D03成功封存只因冒號待確認，新初判可辨識；不回寫舊結果')
    assert q.fact_present('負責人林晴','負責人：林晴')
    assert not q.fact_present('12月12日','12月13日')
    assert not q.fact_present('林晴','陳遠')
    checks.append('標點正規化保留人名與日期差異')
    engine=FakeEngine();engine.prompt_bundle={'agent':'舊提示詞'}
    result=q.refresh_engine_prompts(engine);assert not result['model_reloaded'];q.assert_engine(engine)
    engine.config={**engine.config,'max_tool_steps':999}
    try:q.refresh_engine_prompts(engine)
    except ValueError:pass
    else:raise AssertionError('提示詞同步繞過生成設定綁定')
    checks.append('既有模型物件可同步開發提示詞；不能藉此略過生成設定變更')
    snapshot=q.read_json('result/quiz3/smoke_fix_preservation.json')
    for name,expected in snapshot['smoke_files'].items():assert q.file_hash(name)==expected
    preservation();checks.append('所有舊smoke逐檔SHA256、Quiz1/2保留檢查通過')
    stamp=q.datetime.now(q.ZoneInfo('Asia/Taipei')).strftime('%Y%m%dT%H%M%S%f%z')
    report={'passed':True,'checks':checks,'source_smoke':q.relative(old_run),'existing_result_reassessment_only':reviewed,
        'model_installed':False,'model_downloaded':False,'model_loaded':False,'gpu_inference':False,
        'unverified':['修正後真實Qwen仍須由使用者重跑smoke，替身不能證明模型必然遵守協定']}
    q.write_json(q.RESULT/('smoke_fix_validation_'+stamp+'.json'),report,exclusive=True)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
