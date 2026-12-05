import argparse, yaml, torch
from pathlib import Path
from tokenizers import Tokenizer
from danory.model import DanoryGPT
from danory.checkpoint import load

ap=argparse.ArgumentParser()
ap.add_argument('--checkpoint',default='output/checkpoints/sft_latest.pt')
ap.add_argument('--prompt',required=True)
ap.add_argument('--max-new-tokens',type=int,default=120)
ap.add_argument('--temperature',type=float,default=0.8)
ap.add_argument('--top-k',type=int,default=40)
args=ap.parse_args()
torch.set_num_threads(2)
cfg=yaml.safe_load(Path('configs/model.yaml').read_text(encoding='utf-8'))
tok=Tokenizer.from_file('output/tokenizer/tokenizer.json')
cfg['vocab_size']=tok.get_vocab_size()
model=DanoryGPT(cfg)
ck=load(args.checkpoint,model)
model.eval()
ids=tok.encode('<|user|>'+args.prompt+'<|end|><|assistant|>').ids
x=torch.tensor([ids],dtype=torch.long)
eos=tok.token_to_id('<|end|>')
with torch.no_grad():
    for _ in range(args.max_new_tokens):
        logits,_=model(x[:,-cfg['max_seq_len']:])
        next_logits=logits[0,-1]/max(args.temperature,1e-5)
        if args.top_k>0:
            k=min(args.top_k,next_logits.numel())
            vals,idx=torch.topk(next_logits,k)
            probs=torch.softmax(vals,dim=-1)
            token=idx[torch.multinomial(probs,1)]
        else:
            token=torch.multinomial(torch.softmax(next_logits,dim=-1),1)
        x=torch.cat([x,token.view(1,1)],dim=1)
        if int(token)==eos: break
new_ids=x[0,len(ids):].tolist()
print(tok.decode(new_ids,skip_special_tokens=True))
