import os,json,shutil,yaml,torch
from pathlib import Path
from tokenizers import Tokenizer
from danory.model import DanoryGPT
from danory.data import PretrainBlocks,SFTBlocks
from danory.trainer import run_train
from danory.checkpoint import load,sha256

torch.set_num_threads(max(1,min(2,os.cpu_count() or 1)))
torch.manual_seed(1337)
mode=os.getenv('DANORY_MODE','from_scratch')
budget=int(os.getenv('DANORY_STEPS_THIS_RUN','100'))
pre_target=int(os.getenv('DANORY_PRETRAIN_STEPS','10000'))
sft_target=int(os.getenv('DANORY_SFT_STEPS','2000'))
force=os.getenv('DANORY_FORCE_RESTART','false').lower()=='true'
Path('output/checkpoints').mkdir(parents=True,exist_ok=True)
Path('output/reports').mkdir(parents=True,exist_ok=True)
model_cfg=yaml.safe_load(Path('configs/model.yaml').read_text())
train_cfg=yaml.safe_load(Path('configs/training.yaml').read_text())
tok_path=Path('output/tokenizer/tokenizer.json')
pre_ck=Path('output/checkpoints/pretrain_latest.pt')
sft_ck=Path('output/checkpoints/sft_latest.pt')
if force:
    shutil.rmtree('output/checkpoints',ignore_errors=True); Path('output/checkpoints').mkdir(parents=True)
if Path('restored').exists():
    for src in Path('restored').rglob('*.pt'):
        target=sft_ck if 'sft' in src.name else pre_ck
        if not target.exists(): shutil.copy2(src,target)
if not tok_path.exists() and mode!='evaluate':
    raise SystemExit('Tokenizer missing. Restore the state artifact or run from_scratch.')
tok=Tokenizer.from_file(str(tok_path)); model_cfg['vocab_size']=tok.get_vocab_size()
model=DanoryGPT(model_cfg)
print(f"Danory GPT v9 | params={model.parameter_count():,} | CPU only")
tok_hash=sha256(tok_path)
if mode=='evaluate':
    cp=sft_ck if sft_ck.exists() else pre_ck
    if not cp.exists(): raise SystemExit('No checkpoint restored.')
    ck=load(cp,model)
    print(f"Loaded {ck.get('stage')} checkpoint at step {ck.get('step')}.")
    raise SystemExit(0)

def datasets(stage):
    if stage=='pretrain':
        return (PretrainBlocks('data/processed/tokens/pretrain_train.pt',model_cfg['max_seq_len']),
                PretrainBlocks('data/processed/tokens/pretrain_val.pt',model_cfg['max_seq_len']))
    return (SFTBlocks('data/processed/tokens/sft_train.pt'),
            SFTBlocks('data/processed/tokens/sft_val.pt'))

def run_stage(stage,remaining,resume=False):
    cp=pre_ck if stage=='pretrain' else sft_ck
    target=pre_target if stage=='pretrain' else sft_target
    train_ds,val_ds=datasets(stage)
    source_hash=None
    if stage=='sft':
        if not pre_ck.exists(): raise SystemExit('SFT requires completed pretraining checkpoint.')
        load(pre_ck,model); source_hash=sha256(pre_ck)
    resume_path=str(cp) if resume and cp.exists() else None
    return run_train(model,train_ds,val_ds,train_cfg,model_cfg,stage,target,remaining,str(cp),
                     resume_path=resume_path,source_hash=source_hash,tokenizer_hash=tok_hash)

if mode=='from_scratch':
    if pre_ck.exists() and not force: raise SystemExit('Checkpoint already exists. Use resume or force_restart=true.')
    run_stage('pretrain',budget,resume=False)
elif mode in ('resume','sft'):
    if sft_ck.exists() and mode=='resume':
        ck=load(sft_ck,model); stage='sft'
    elif pre_ck.exists():
        ck=load(pre_ck,model); stage='pretrain'
    else: raise SystemExit('No checkpoint found. Start with from_scratch.')
    if stage=='pretrain':
        old_step=int(ck.get('step',0))
        done=run_stage('pretrain',budget,resume=True)
        used=done-old_step
        if done>=pre_target:
            remaining=max(0,budget-used)
            if remaining:
                print('Pretraining complete. Automatically starting SFT.')
                run_stage('sft',remaining,resume=sft_ck.exists())
            else: print('Pretraining complete. Next resume execution will start SFT.')
    else:
        run_stage('sft',budget,resume=True)
else:
    raise SystemExit(f'Unsupported mode: {mode}')
state={'mode':mode,'pretrain_target':pre_target,'sft_target':sft_target,
       'pretrain_step':None,'sft_step':None,'parameters':model.parameter_count(),
       'pretrain_checkpoint_sha256':sha256(pre_ck) if pre_ck.exists() else None,
       'sft_checkpoint_sha256':sha256(sft_ck) if sft_ck.exists() else None}
for key,path in [('pretrain_step',pre_ck),('sft_step',sft_ck)]:
    if path.exists(): state[key]=int(torch.load(path,map_location='cpu',weights_only=False).get('step',0))
Path('output/run_state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
