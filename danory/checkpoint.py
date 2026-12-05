import os, hashlib, torch, random
from pathlib import Path

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def save(path, model, optimizer, step, stage, phase, config, source_hash=None, tokenizer_hash=None):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    payload={
        'model':model.state_dict(),
        'optimizer':optimizer.state_dict() if optimizer else None,
        'step':int(step),'stage':stage,'phase':phase,'config':dict(config),
        'source_checkpoint_sha256':source_hash,'tokenizer_sha256':tokenizer_hash,
    }
    torch.save(payload,tmp); os.replace(tmp,path)
    return sha256(path)

def load(path, model, optimizer=None, strict=True):
    ckpt=torch.load(path,map_location='cpu',weights_only=False)
    model.load_state_dict(ckpt['model'],strict=strict)
    if optimizer is not None and ckpt.get('optimizer') is not None:
        optimizer.load_state_dict(ckpt['optimizer'])
    return ckpt
