import argparse, json, os, re, hashlib, yaml
from pathlib import Path
from datasets import load_dataset

def clean(text):
    text=str(text or '').replace('\x00',' ').replace('\r','\n')
    text=re.sub(r'https?://\S+',' ',text)
    text=re.sub(r'[\t ]+',' ',text)
    text=re.sub(r'\n{3,}','\n\n',text)
    text=re.sub(r'([\u200c]){2,}', '\u200c', text)
    return text.strip()

def first_value(row, fields):
    for key in fields or []:
        value=row.get(key)
        if value is not None and str(value).strip(): return str(value)
    return ''

def stable_val(key, ratio=0.02):
    n=int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:8],16)
    return n % 100 < int(ratio*100)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['pretrain','sft','all'],default='all')
    ap.add_argument('--max-records',type=int,default=0)
    args=ap.parse_args()
    cfg=yaml.safe_load(Path('configs/data.yaml').read_text(encoding='utf-8'))
    Path('data/processed').mkdir(parents=True,exist_ok=True)
    token=os.getenv('HF_TOKEN') or None
    stages=['pretrain','sft'] if args.stage=='all' else [args.stage]
    for stage in stages:
        out_train=Path(f'data/processed/{stage}_train.'+('txt' if stage=='pretrain' else 'jsonl'))
        out_val=Path(f'data/processed/{stage}_val.'+('txt' if stage=='pretrain' else 'jsonl'))
        seen=set(); total=0; val_count=0; failures=[]
        with out_train.open('w',encoding='utf-8') as train_f, out_val.open('w',encoding='utf-8') as val_f:
            for src in cfg.get(stage,{}).get('sources',[]):
                repo=src['id']; name=src.get('config')
                try:
                    kwargs={'split':src.get('split','train'),'streaming':True,'token':token}
                    if name: kwargs['name']=name
                    ds=load_dataset(repo,**kwargs)
                    limit=int(src.get('max_samples',10000))
                    if args.max_records: limit=min(limit,args.max_records)
                    accepted=0
                    for row in ds:
                        if stage=='pretrain':
                            text=clean(first_value(row,src.get('text_fields',['text','content'])))
                            if len(text)<80: continue
                            key=hashlib.sha256(text.encode()).hexdigest()
                            if key in seen: continue
                            seen.add(key)
                            is_val=stable_val(key)
                            target=val_f if is_val else train_f
                            target.write(text.replace('\n',' ')+'\n')
                            val_count+=int(is_val)
                        else:
                            prompt=clean(first_value(row,src.get('prompt_fields',['instruction','inputs','question'])))
                            answer=clean(first_value(row,src.get('answer_fields',['output','outputs','answer','response'])))
                            # For context-based QA, include context in prompt when present.
                            context=clean(str(row.get('context','')))
                            if context and 'context' not in prompt: prompt += '\n\nمتن مرجع:\n'+context
                            if not prompt or not answer or len(prompt)+len(answer)<30: continue
                            record={'messages':[{'role':'user','content':prompt},{'role':'assistant','content':answer}],
                                    'source':repo,'license_note':src.get('license_note','Review upstream terms.')}
                            key=hashlib.sha256((prompt+'\n'+answer).encode()).hexdigest()
                            if key in seen: continue
                            seen.add(key); is_val=stable_val(key)
                            (val_f if is_val else train_f).write(json.dumps(record,ensure_ascii=False)+'\n')
                            val_count+=int(is_val)
                        accepted+=1; total+=1
                        if accepted>=limit: break
                    print(f'{repo}: accepted {accepted} {stage} records (limit {limit})')
                except Exception as e:
                    failures.append(f'{repo}: {type(e).__name__}: {e}')
                    print(f'WARNING dataset failed: {failures[-1]}')
        print(f'{stage}: {total} records; validation={val_count}; output={out_train}')
        if total==0:
            raise SystemExit(f'No {stage} records downloaded. Check dataset IDs, network, schema, and HF_TOKEN.')
        Path('output').mkdir(exist_ok=True)
        with open(f'output/{stage}_data_manifest.json','w',encoding='utf-8') as f:
            json.dump({'stage':stage,'records':total,'validation_records':val_count,'sources':[s['id'] for s in cfg.get(stage,{}).get('sources',[])],
                       'failures':failures},f,ensure_ascii=False,indent=2)
if __name__=='__main__': main()
