import math, json, torch
from pathlib import Path
from torch.utils.data import DataLoader
from danory.checkpoint import save,load
from danory.data import sft_collate

@torch.no_grad()
def evaluate(model,dataset,stage,batch_size=1,max_batches=20):
    if dataset is None or len(dataset)==0: return None
    collate=(lambda b:sft_collate(b,0)) if stage=='sft' else None
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,collate_fn=collate)
    model.eval(); vals=[]
    for i,(x,y) in enumerate(loader):
        if i>=max_batches: break
        _,loss=model(x,y)
        if torch.isfinite(loss): vals.append(float(loss))
    model.train()
    return sum(vals)/len(vals) if vals else None

def run_train(model,dataset,validation_dataset,train_cfg,model_cfg,stage,target_steps,steps_this_run,checkpoint,
              resume_path=None,source_hash=None,tokenizer_hash=None):
    device=torch.device('cpu'); model.to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=train_cfg['learning_rate'],
        betas=tuple(train_cfg['betas']),weight_decay=train_cfg['weight_decay'])
    start=0
    if resume_path:
        ck=load(resume_path,model,optimizer)
        if ck.get('stage')!=stage: raise RuntimeError(f"Checkpoint stage {ck.get('stage')} cannot resume {stage}")
        start=int(ck.get('step',0)); source_hash=ck.get('source_checkpoint_sha256')
        print(f"Restored {stage} optimizer and model at step {start}")
    batch_size=int(train_cfg['micro_batch_size'])
    collate=(lambda b:sft_collate(b,0)) if stage=='sft' else None
    loader=DataLoader(dataset,batch_size=batch_size,shuffle=True,num_workers=0,collate_fn=collate)
    if len(loader)==0: raise RuntimeError(f'{stage} dataset has no batches')
    it=iter(loader); model.train(); optimizer.zero_grad(set_to_none=True)
    end=min(target_steps,start+steps_this_run)
    if start>=target_steps:
        print(f'{stage} already complete at {start}/{target_steps}'); return start
    accum=int(train_cfg['gradient_accumulation'])
    report=Path('output/reports'); report.mkdir(parents=True,exist_ok=True)
    metrics_path=report/f'{stage}_metrics.jsonl'
    for step in range(start,end):
        try: x,y=next(it)
        except StopIteration: it=iter(loader); x,y=next(it)
        x=x.to(device); y=y.to(device)
        _,loss=model(x,y)
        if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss at {step+1}')
        (loss/accum).backward()
        if (step+1)%accum==0 or step+1==end:
            torch.nn.utils.clip_grad_norm_(model.parameters(),train_cfg['grad_clip'])
            warm=int(train_cfg['warmup_steps'])
            if step<warm: lr=train_cfg['learning_rate']*(step+1)/max(1,warm)
            else:
                pct=min(1.0,(step+1-warm)/max(1,target_steps-warm))
                lr=train_cfg['min_learning_rate']+(train_cfg['learning_rate']-train_cfg['min_learning_rate'])*0.5*(1+math.cos(math.pi*pct))
            for group in optimizer.param_groups: group['lr']=lr
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        if (step+1)%int(train_cfg['log_interval'])==0 or step+1==end:
            print(f'{stage} step={step+1}/{target_steps} train_loss={loss.item():.4f}')
        if (step+1)%int(train_cfg['save_interval'])==0 or step+1==end:
            val_loss=evaluate(model,validation_dataset,stage,batch_size,max_batches=10)
            metric={'stage':stage,'step':step+1,'train_loss':float(loss),'validation_loss':val_loss}
            with metrics_path.open('a',encoding='utf-8') as f: f.write(json.dumps(metric)+'\\n')
            print(f"validation_loss={val_loss}" if val_loss is not None else "validation_loss=unavailable")
            save(checkpoint,model,optimizer,step+1,stage,'main',model_cfg,source_hash,tokenizer_hash)
    return end
