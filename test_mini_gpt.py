import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from data import BPETokenizer, get_batch
from generate import generate
from mini_gpt import GPTConfig, MiniGPT
from train import compute_loss, get_lr


class MiniGPTTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = BPETokenizer()
        self.tokenizer.train("abababab", vocab_size=258)

    def test_bpe_and_special_tokens(self):
        tok = self.tokenizer
        self.assertEqual(list(tok.merges.items()), [((97, 98), 256), ((256, 256), 257)])
        self.assertEqual(len(tok.vocab), 258)
        self.assertEqual((tok.bos_id, tok.eos_id, tok.vocab_size), (258, 259, 260))
        ids = tok.encode("ababab", add_bos=True, add_eos=True)
        self.assertEqual(ids, [258, 257, 256, 259])
        self.assertEqual(tok.decode(ids), "ababab")

    def test_saved_tokenizer(self):
        restored = BPETokenizer()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "merges.json"
            self.tokenizer.save(path)
            restored.load(path)
        self.assertEqual(
            list(restored.merges.items()), list(self.tokenizer.merges.items())
        )
        for text in ("ababab", "你好，世界！", "🙂", ""):
            with self.subTest(text=text):
                ids = restored.encode(text, add_bos=True, add_eos=True)
                self.assertEqual(
                    ids, self.tokenizer.encode(text, add_bos=True, add_eos=True)
                )
                self.assertEqual(restored.decode(ids), text)

    @torch.no_grad()
    def test_text_forward_and_causality(self):
        tok = self.tokenizer
        config = GPTConfig(vocab_size=tok.vocab_size)
        model = MiniGPT(config).eval()
        ids = tok.encode("ababab", add_bos=True, add_eos=True)
        tokens = torch.tensor([ids], dtype=torch.long)
        logits = model(tokens)
        self.assertEqual(tokens.shape, (1, 4))
        self.assertEqual(logits.shape, (1, 4, 260))
        self.assertTrue(torch.isfinite(logits).all())

        x = tokens[:, :3]
        y = tokens[:, 1:]
        self.assertEqual(x.tolist(), [[258, 257, 256]])
        self.assertEqual(y.tolist(), [[257, 256, 259]])
        self.assertEqual(model(x).shape, (1, 3, 260))

        changed = tokens.clone()
        changed[0, -1] = 97
        torch.testing.assert_close(model(changed)[:, :3], logits[:, :3])

    @torch.no_grad()
    def test_actual_vocab_after_early_stop(self):
        tok = BPETokenizer()
        tok.train("a", vocab_size=300)
        self.assertEqual(tok.vocab_size, 258)
        config = GPTConfig(vocab_size=tok.vocab_size, d_model=24, n_heads=3, n_layers=2)
        model = MiniGPT(config).eval()
        self.assertEqual(len(model.blocks), 2)
        self.assertIsNot(model.blocks[0], model.blocks[1])
        self.assertEqual(model.blocks[0].attention.head_dim, 8)
        self.assertEqual(model.token_embedding.weight.shape, (258, 24))
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)
        batch = [tok.encode(t, add_bos=True, add_eos=True) for t in ("你", "好")]
        self.assertEqual(model(torch.tensor(batch)).shape, (2, 5, 258))

    def test_invalid_config(self):
        for overrides in (
            {"vocab_size": 0},
            {"d_model": 0},
            {"n_heads": 0},
            {"n_layers": -1},
            {"block_size": 0},
            {"d_model": 14, "n_heads": 4},
            {"d_model": 12, "n_heads": 4},
            {"dropout": -0.1},
            {"dropout": 1.0},
            {"dropout": True},
        ):
            with (
                self.subTest(overrides=overrides),
                self.assertRaises((ValueError, TypeError)),
            ):
                GPTConfig(**({"vocab_size": 260} | overrides))

    def test_optimizer_weight_decay_groups_and_lr_schedule(self):
        config = GPTConfig(vocab_size=64, d_model=16, n_heads=2, n_layers=2)
        model = MiniGPT(config)
        optimizer = model.configure_optimizers(lr=1e-3, weight_decay=0.1)
        self.assertEqual(len(optimizer.param_groups), 2)
        decay_group, nodecay_group = optimizer.param_groups
        self.assertEqual(decay_group["weight_decay"], 0.1)
        self.assertEqual(nodecay_group["weight_decay"], 0.0)
        self.assertTrue(all(p.ndim >= 2 for p in decay_group["params"]))
        self.assertTrue(all(p.ndim < 2 for p in nodecay_group["params"]))

        self.assertAlmostEqual(get_lr(50, 1000, 1e-3, 1e-4, 100), 5e-4)
        self.assertAlmostEqual(get_lr(100, 1000, 1e-3, 1e-4, 100), 1e-3)
        self.assertAlmostEqual(get_lr(1000, 1000, 1e-3, 1e-4, 100), 1e-4)

    def test_get_batch_shapes_and_shift(self):
        torch.manual_seed(0)
        data = torch.arange(100, dtype=torch.long)
        x, y = get_batch(data, batch_size=8, block_size=16)
        self.assertEqual(x.shape, (8, 16))
        self.assertEqual(y.shape, (8, 16))
        torch.testing.assert_close(y, x + 1)

        minimal = torch.tensor([10, 20, 30, 40, 50])
        x_min, y_min = get_batch(minimal, batch_size=3, block_size=4)
        self.assertEqual(x_min.tolist(), [[10, 20, 30, 40]] * 3)
        self.assertEqual(y_min.tolist(), [[20, 30, 40, 50]] * 3)

    def test_get_batch_invalid_args(self):
        data = torch.arange(8)
        with self.assertRaises(ValueError):
            get_batch(data, batch_size=2, block_size=8)
        with self.assertRaises(ValueError):
            get_batch(data.reshape(2, 4), batch_size=2, block_size=2)
        with self.assertRaises(ValueError):
            get_batch(data, batch_size=0, block_size=4)
        with self.assertRaises(ValueError):
            get_batch(data, batch_size=2, block_size=0)

    def test_decode_incomplete_utf8_replace(self):
        partial_bytes = list("你".encode()[:2])
        with self.assertRaises(UnicodeDecodeError):
            self.tokenizer.decode(partial_bytes)
        self.assertEqual(
            self.tokenizer.decode(partial_bytes, errors="replace"), "\ufffd"
        )

    def test_generate_shapes_and_modes(self):
        torch.manual_seed(0)
        config = GPTConfig(
            vocab_size=self.tokenizer.vocab_size,
            d_model=16,
            n_heads=2,
            n_layers=2,
            block_size=4,
            dropout=0.1,
        )
        model = MiniGPT(config)
        prompt = torch.tensor([[258, 97, 98]], dtype=torch.long)

        greedy_a = generate(model, prompt, max_new_tokens=6, temperature=0.0)
        greedy_b = generate(model, prompt, max_new_tokens=6, temperature=0.0)
        self.assertEqual(greedy_a.shape, (1, 9))
        torch.testing.assert_close(greedy_a, greedy_b)
        torch.testing.assert_close(greedy_a[:, :3], prompt)

        sampled = generate(model, prompt, max_new_tokens=6, temperature=0.8, top_k=10)
        self.assertEqual(sampled.shape, (1, 9))
        self.assertTrue((sampled >= 0).all() and (sampled < config.vocab_size).all())

    def test_training_step_reduces_loss(self):
        torch.manual_seed(0)
        config = GPTConfig(
            vocab_size=32,
            d_model=16,
            n_heads=2,
            n_layers=2,
            block_size=8,
            dropout=0.0,
        )
        model = MiniGPT(config)
        optimizer = model.configure_optimizers(lr=1e-2, weight_decay=0.0)
        x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        y = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]])

        initial_loss = compute_loss(model, x, y).item()
        for _ in range(25):
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model, x, y)
            loss.backward()
            optimizer.step()
        final_loss = compute_loss(model, x, y).item()
        self.assertLess(final_loss, initial_loss * 0.5)


if __name__ == "__main__":
    unittest.main()
