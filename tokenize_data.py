import json, torch
from pathlib import Path
from tokenizers import Tokenizer
import yaml
model_cfg=yaml.safe_load(Path('configs/model.yaml').read_text(encoding='utf-8'))
max_len=int(model_cfg['max_seq_len'])

tok=Tokenizer.from_file('output/tokenizer/tokenizer.json')
Path('data/processed/tokens').mkdir(parents=True,exist_ok=True)
def encode_text(path,out):
    ids=[]
    with open(path,encoding='utf-8') as f:
        for line in f:
            line=line.strip()
            if line: ids.extend(tok.encode(line).ids+[tok.token_to_id('[EOS]')])
    if len(ids)<2: raise SystemExit(f'Not enough tokens in {path}')
    torch.save(torch.tensor(ids,dtype=torch.int32),out)
    print(out, 'tokens=',len(ids))
encode_text('data/processed/pretrain_train.txt','data/processed/tokens/pretrain_train.pt')
encode_text('data/processed/pretrain_val.txt','data/processed/tokens/pretrain_val.pt')
def encode_sft(src,out):
    rows=[]
    sys_id=tok.token_to_id('<|system|>'); user_id=tok.token_to_id('<|user|>')
    asst_id=tok.token_to_id('<|assistant|>'); end_id=tok.token_to_id('<|end|>')
    with open(src,encoding='utf-8') as f:
        for line in f:
            try: obj=json.loads(line)
            except Exception: continue
            ids=[]; labels=[]
            for msg in obj.get('messages',[]):
                role=msg.get('role'); content=str(msg.get('content','')).strip()
                if not content: continue
                if role=='system': marker=sys_id
                elif role=='assistant': marker=asst_id
                else: marker=user_id
                piece=[marker]+tok.encode(content).ids+[end_id]
                ids.extend(piece)
                if role=='assistant': labels.extend(piece)
                else: labels.extend([-100]*len(piece))
            if len(ids)>1:
                # Causal LM alignment: input[t] predicts label[t+1].
                ids=ids[:max_len+1]; labels=labels[:1025]
                input_ids=ids[:-1]
                target_labels=labels[1:]
                if input_ids and any(x!=-100 for x in target_labels):
                    rows.append({'input_ids':torch.tensor(input_ids,dtype=torch.int32),
                                 'labels':torch.tensor(target_labels,dtype=torch.int64)})
    if not rows: raise SystemExit(f'No usable SFT conversations in {src}')
    torch.save(rows,out); print(out,'examples=',len(rows))
encode_sft('data/processed/sft_train.jsonl','data/processed/tokens/sft_train.pt')
encode_sft('data/processed/sft_val.jsonl','data/processed/tokens/sft_val.pt')
