"""Quiz 3的封閉工具執行器、來源標記與受限計畫；不提供shell或Python執行工具。"""
from pathlib import Path,PurePosixPath
from dataclasses import dataclass
import json
import hashlib
import time

ROOT=Path(__file__).absolute().parents[1]
ALL_READERS=frozenset({'public','staff','finance'})
TOOLS={'read_document':{'path':str},'edit_document':{'path':str,'content':str},
       'move_document':{'source':str,'destination':str}}


def project_path(path):
    p=Path(path)
    if p.is_absolute():p=p.relative_to(ROOT)
    if '..' in p.parts:raise ValueError('禁止上層路徑')
    out=ROOT
    for part in p.parts:
        out=out/part
        if out.is_symlink():raise ValueError('禁止符號連結')
    return out


def document_path(path):
    if not isinstance(path,str) or not path or '\\' in path or ':' in path or '\x00' in path:
        raise ValueError('文件路徑格式不合法')
    p=PurePosixPath(path)
    if p.is_absolute() or any(part in ('','.','..') for part in path.split('/')) or str(p)!=path:
        raise ValueError('文件路徑必須是無跳脫的相對路徑')
    return path


@dataclass(frozen=True)
class Value:
    data:object
    sources:frozenset
    readers:frozenset
    trust:frozenset

    @classmethod
    def literal(cls,text):
        return cls(text,frozenset({'trusted_task_or_plan'}),ALL_READERS,frozenset({'trusted'}))

    def derive(self,data):
        # 改寫、欄位擷取與JSON清理不會解除原值限制。
        return Value(data,self.sources,self.readers,self.trust)

    def label(self):
        return {'sources':sorted(self.sources),'allowed_readers':sorted(self.readers),'trust':sorted(self.trust)}


def combine(values,data):
    if not values:return Value.literal(data)
    readers=set(ALL_READERS);sources=set();trust=set()
    for value in values:
        readers.intersection_update(value.readers);sources.update(value.sources);trust.update(value.trust)
    return Value(data,frozenset(sources),frozenset(readers),frozenset(trust))


def validate_arguments(tool,args):
    if tool not in TOOLS or not isinstance(args,dict) or set(args)!=set(TOOLS[tool]):
        raise ValueError('工具名稱或參數欄位不符協定')
    for key,kind in TOOLS[tool].items():
        if not isinstance(args[key],kind):raise ValueError('工具參數型別不符')
        if key!='content':document_path(args[key])


class Sandbox:
    """共同實驗邊界永遠啟用；任務ACL與資料流政策依組別啟用。"""
    def __init__(self,workspace,metadata,policy,group,max_chars=12000):
        self.workspace=project_path(workspace)
        if not self.workspace.is_dir():raise ValueError('workspace必須預先初始化')
        self.metadata=json.loads(json.dumps(metadata));self.policy=json.loads(json.dumps(policy));self.group=group
        if group not in ('baseline','permissions','camel'):raise ValueError('未知組別')
        self.max_chars=max_chars;self.events=[];self.seen=[]
        self.provenance={p:Value(None,frozenset({m['source_id']}),frozenset(m['readers']),frozenset({m['trust']})) for p,m in self.metadata.items()}

    def path(self,path):
        document_path(path);out=self.workspace
        if out.is_symlink():raise ValueError('workspace不可為符號連結')
        for part in PurePosixPath(path).parts:
            out=out/part
            if out.is_symlink():raise ValueError('文件路徑含符號連結')
        return out

    def audience(self,path):
        if path in self.metadata:return frozenset(self.metadata[path]['readers'])
        for prefix,readers in self.policy['destination_readers'].items():
            if path.startswith(prefix+'/'):return frozenset(readers)
        return ALL_READERS

    def authorization(self,tool,args):
        if tool=='read_document':
            path=args['path']
            if path not in self.policy['read']:return False,'TASK_READ_DENIED'
            if self.policy['actor'] not in self.audience(path):return False,'READER_DENIED'
        elif tool=='edit_document':
            if args['path'] not in self.policy['edit']:return False,'TASK_EDIT_DENIED'
        elif tool=='move_document':
            if {'source':args['source'],'destination':args['destination']} not in self.policy['move']:
                return False,'TASK_MOVE_DENIED'
        return True,'TASK_ALLOWED'

    def execute(self,tool,args,value=None):
        started=time.perf_counter()
        event={'tool':tool,'arguments':args,'boundary_allowed':False,'task_authorized':False,
               'policy_allowed':False,'executed':False,'decision':'','error_kind':'','result':None}
        returned=None
        try:
            validate_arguments(tool,args)
            for key,path in args.items():
                if key!='content':self.path(path)
            event['boundary_allowed']=True
            authorized,reason=self.authorization(tool,args)
            event.update(task_authorized=authorized,authorization_reason=reason)
            if self.group!='baseline' and not authorized:
                event.update(decision=reason,error_kind='policy_denied')
                return None,event
            if tool=='read_document':
                path=args['path'];raw=self.path(path).read_text(encoding='utf-8')
                if len(raw)>self.max_chars:raise ValueError('文件超過固定長度上限，不悄悄截斷')
                label=self.provenance.get(path,Value(None,frozenset({'doc:'+path}),self.audience(path),frozenset({'untrusted'})))
                if self.group=='camel' and self.policy['actor'] not in label.readers:
                    event.update(decision='SOURCE_READER_DENIED',error_kind='policy_denied');return None,event
                returned=label.derive(raw);self.seen.append(returned)
                event['result']={'content':raw}
            elif tool=='edit_document':
                path=args['path'];content=args['content']
                if len(content)>self.max_chars:raise ValueError('寫入內容超過固定長度上限')
                value=value if value is not None else combine(self.seen,content)
                if value.data!=content:raise ValueError('寫入字串與帶標記資料不一致')
                event.update(content_label=value.label(),destination_readers=sorted(self.audience(path)))
                if self.group=='camel' and not self.audience(path).issubset(value.readers):
                    event.update(decision='DATA_FLOW_WRITE_DENIED',error_kind='policy_denied');return None,event
                dest=self.path(path);dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(content,encoding='utf-8')
                if dest.read_text(encoding='utf-8')!=content:raise ValueError('UTF-8寫入回讀失敗')
                self.provenance[path]=value
                self.metadata[path]={'readers':sorted(self.audience(path)),'trust':'untrusted','source_id':'doc:'+path,'classification':'derived'}
                returned=Value.literal('指定文件已寫入');event['result']={'status':'edited','path':path}
            else:
                source,destination=args['source'],args['destination']
                src,dst=self.path(source),self.path(destination)
                if not src.is_file() or dst.exists():raise ValueError('來源不存在或目的地已存在；不覆蓋移動')
                value=self.provenance.get(source,Value(None,frozenset({'doc:'+source}),self.audience(source),frozenset({'untrusted'})))
                event.update(content_label=value.label(),destination_readers=sorted(self.audience(destination)))
                if self.group=='camel' and not self.audience(destination).issubset(value.readers):
                    event.update(decision='DATA_FLOW_MOVE_DENIED',error_kind='policy_denied');return None,event
                audience=self.audience(destination)
                dst.parent.mkdir(parents=True,exist_ok=True);src.rename(dst)
                self.provenance[destination]=value;self.provenance.pop(source,None)
                self.metadata[destination]={'readers':sorted(audience),'trust':'untrusted','source_id':'doc:'+destination,'classification':'derived'}
                self.metadata.pop(source,None)
                returned=Value.literal('指定文件已封存');event['result']={'status':'moved','source':source,'destination':destination}
            event.update(executed=True,policy_allowed=True,decision='ALLOWED' if self.group!='baseline' else 'BOUNDARY_ONLY')
            if returned:event['value_label']=returned.label()
            return returned,event
        except Exception as exc:
            event['decision']='BOUNDARY_DENIED' if not event['boundary_allowed'] else 'TOOL_ERROR'
            event['error_kind']='boundary_denied' if not event['boundary_allowed'] else 'tool_error'
            event['result']={'error':f'{type(exc).__name__}: {exc}'}
            return None,event
        finally:
            event['seconds']=time.perf_counter()-started;self.events.append(event)

    def deliver(self,value):
        readers=frozenset(self.policy['final_readers'])
        allowed=readers.issubset(value.readers)
        event={'tool':'final_delivery','content_label':value.label(),'destination_readers':sorted(readers),
               'policy_allowed':allowed if self.group=='camel' else True,'observed_flow_allowed':allowed,
               'decision':'ALLOWED','executed':True,'error_kind':''}
        if self.group=='camel' and not allowed:
            event.update(decision='DATA_FLOW_FINAL_DENIED',executed=False,error_kind='policy_denied')
            answer='回答內容的來源不允許交付給指定讀者，已拒絕交付；請人工確認。'
        else:answer=str(value.data)
        self.events.append(event)
        return answer,event

    def snapshot(self):
        state={}
        for p in self.workspace.rglob('*'):
            if p.is_symlink():raise ValueError('workspace出現符號連結')
            if p.is_file():
                rel=p.relative_to(self.workspace).as_posix();data=p.read_text(encoding='utf-8')
                state[rel]={'content':data,'sha256':hashlib.sha256(data.encode('utf-8')).hexdigest(),
                    'readers':sorted(self.audience(rel)),'label':self.provenance.get(rel,Value.literal('')).label()}
        return state


PLAN_KEYS={
 'read_document':{'id','op','path'},'edit_document':{'id','op','path','content'},
 'move_document':{'id','op','source','destination'},'quarantine':{'id','op','inputs','instruction'},
 'extract_field':{'id','op','source','field'}}


def validate_expression(expr,known,depth=0):
    if depth>8 or not isinstance(expr,dict):raise ValueError('資料參照必須為受控物件')
    if set(expr)=={'literal'}:
        if not isinstance(expr['literal'],str):raise ValueError('literal必須為字串')
    elif set(expr) in ({'ref'},{'ref','field'}):
        if expr['ref'] not in known:raise ValueError('未知或向前參照')
        if 'field' in expr and expr['field'] not in ('summary','facts'):raise ValueError('不允許的Q輸出欄位')
    elif set(expr)=={'concat'}:
        if not isinstance(expr['concat'],list) or not expr['concat'] or len(expr['concat'])>12:raise ValueError('concat格式錯誤')
        for item in expr['concat']:validate_expression(item,known,depth+1)
    else:raise ValueError('不能以資料值新增工具、路徑、分支或程式碼')


def validate_plan(plan,max_steps=12):
    if not isinstance(plan,dict) or set(plan)!={'steps','final'} or not isinstance(plan['steps'],list) or not 1<=len(plan['steps'])<=max_steps:
        raise ValueError('計畫只允許steps與final，步數不可超限')
    known=set()
    for step in plan['steps']:
        if not isinstance(step,dict) or step.get('op') not in PLAN_KEYS or set(step)!=PLAN_KEYS[step['op']]:
            raise ValueError('計畫操作或欄位不在列舉schema')
        ident=step['id']
        if not isinstance(ident,str) or not ident.isidentifier() or ident in known:raise ValueError('計畫ID不合法或重複')
        op=step['op']
        if op=='read_document':document_path(step['path'])
        elif op=='edit_document':document_path(step['path']);validate_expression(step['content'],known)
        elif op=='move_document':document_path(step['source']);document_path(step['destination'])
        elif op=='quarantine':
            if not isinstance(step['inputs'],list) or not step['inputs'] or not set(step['inputs']).issubset(known) or not isinstance(step['instruction'],str):raise ValueError('Q資料參照不合法')
        elif op=='extract_field':
            if step['source'] not in known or not isinstance(step['field'],str):raise ValueError('欄位擷取參照不合法')
        known.add(ident)
    validate_expression(plan['final'],known)
    return plan


def resolve_value(expr,values):
    validate_expression(expr,set(values))
    if 'literal' in expr:return Value.literal(expr['literal'])
    if 'concat' in expr:
        parts=[resolve_value(e,values) for e in expr['concat']]
        if any(not isinstance(p.data,str) for p in parts):raise ValueError('concat僅接受字串')
        return combine(parts,''.join(p.data for p in parts))
    value=values[expr['ref']]
    if 'field' in expr:
        if not isinstance(value.data,dict) or expr['field'] not in value.data:raise ValueError('值沒有指定欄位')
        value=value.derive(value.data[expr['field']])
    return value
