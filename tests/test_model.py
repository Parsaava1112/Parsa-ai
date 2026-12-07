import unittest
import torch

from danory.model import DanoryGPT, parameter_count_from_config


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "vocab_size": 128,
            "max_seq_len": 16,
            "n_layers": 2,
            "n_heads": 4,
            "n_kv_heads": 2,
            "d_model": 32,
            "d_ff": 64,
            "dropout": 0.0,
            "tie_embeddings": True,
        }

    def test_forward_and_loss(self):
        model = DanoryGPT(self.cfg)
        x = torch.randint(0, 128, (2, 8))
        y = torch.randint(0, 128, (2, 8))
        logits, loss = model(x, y)
        self.assertEqual(tuple(logits.shape), (2, 8, 128))
        self.assertTrue(torch.isfinite(loss))

    def test_sft_ignore_mask(self):
        model = DanoryGPT(self.cfg)
        x = torch.randint(0, 128, (1, 6))
        y = torch.tensor([[-100, -100, 1, 2, 3, -100]])
        _, loss = model(x, y)
        self.assertTrue(torch.isfinite(loss))

    def test_parameter_formula_matches_model(self):
        model = DanoryGPT(self.cfg)
        self.assertEqual(model.parameter_count(), parameter_count_from_config(self.cfg))

    def test_active_profile_exceeds_500m(self):
        import yaml
        from pathlib import Path
        cfg = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
        self.assertGreater(parameter_count_from_config(cfg), 500_000_000)


if __name__ == "__main__":
    unittest.main()
