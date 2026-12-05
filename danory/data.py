import torch
from torch.utils.data import Dataset
class PretrainBlocks(Dataset):
    def __init__(self,path,seq_len):
        self.ids=torch.load(path,map_location='cpu',weights_only=True).long()
        self.seq_len=seq_len; self.n=max(0,(len(self.ids)-1)//seq_len)
    def __len__(self): return self.n
    def __getitem__(self,i):
        s=i*self.seq_len
        return self.ids[s:s+self.seq_len],self.ids[s+1:s+self.seq_len+1]
class SFTBlocks(Dataset):
    def __init__(self,path): self.rows=torch.load(path,map_location='cpu',weights_only=True)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; return r['input_ids'].long(),r['labels'].long()
def sft_collate(batch,pad_id=0):
    maxlen=max(len(x) for x,_ in batch)
    xs=torch.full((len(batch),maxlen),pad_id,dtype=torch.long)
    ys=torch.full((len(batch),maxlen),-100,dtype=torch.long)
    for i,(x,y) in enumerate(batch):
        xs[i,:len(x)]=x; ys[i,:len(y)]=y
    return xs,ys
