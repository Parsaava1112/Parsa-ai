import unittest, torch
from danory.model import DanoryGPT
class ModelTest(unittest.TestCase):
    def test_forward_and_loss(self):
        cfg={'vocab_size':128,'max_seq_len':16,'n_layers':2,'n_heads':4,'n_kv_heads':2,
             'd_model':32,'d_ff':64,'dropout':0.0,'tie_embeddings':True}
        model=DanoryGPT(cfg)
        x=torch.randint(0,128,(2,8)); y=torch.randint(0,128,(2,8))
        logits,loss=model(x,y)
        self.assertEqual(tuple(logits.shape),(2,8,128))
        self.assertTrue(torch.isfinite(loss))
    def test_sft_ignore_mask(self):
        cfg={'vocab_size':128,'n_layers':1,'n_heads':4,'n_kv_heads':2,'d_model':32,'d_ff':64,'tie_embeddings':True}
        model=DanoryGPT(cfg)
        x=torch.randint(0,128,(1,6)); y=torch.tensor([[-100,-100,1,2,3,-100]])
        _,loss=model(x,y)
        self.assertTrue(torch.isfinite(loss))
if __name__=='__main__': unittest.main()
