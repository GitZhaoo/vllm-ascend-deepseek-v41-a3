#!/usr/bin/env python3
"""Offline tests for scripts/bf16/compat/official_bf16.py (no GPU required).

Covers:
  * FP8 dense / FP4 routed-expert / FP8-E8M0 Engram streaming decode to BF16;
  * wrong layout rejection (ValueError);
  * non-BF16 checkpoint passthrough (loader keeps original weights; Engram keeps
    its original loader path);
  * draft vs target model dispatch predicate and routed-expert name parsing.

Run:
    python3 -m unittest discover -s tests/ut/bf16 -v
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "bf16" / "compat"))

import torch as th
import official_bf16 as ob


class ExpertIdTest(unittest.TestCase):
    def test_target_and_mtp_routed_experts(self) -> None:
        self.assertEqual(ob._expert_id("layers.3.ffn.experts.17.w2.weight"), 17)
        self.assertEqual(ob._expert_id("mtp.1.ffn.experts.127.w3.weight"), 127)
        self.assertIsNone(ob._expert_id("layers.3.ffn.experts.17.w2.scale"))
        self.assertIsNone(ob._expert_id("layers.3.ffn.sharded_experts.weight"))
        self.assertIsNone(ob._expert_id("layers.3.ffn.experts.w1.weight"))
        self.assertIsNone(ob._expert_id("mtp.1.ffn.experts.127.w4.weight"))

    def test_draft_predicate_uses_model_attribute_only(self) -> None:
        class Draft:
            draft_id_to_target_id = {}

        class Target:
            pass

        self.assertFalse(ob._is_draft_model(Target()))
        self.assertFalse(ob._is_draft_model(object()))
        self.assertFalse(ob._is_draft_model(Target))
        self.assertFalse(ob._is_draft_model(Draft))
        self.assertFalse(ob._is_draft_model(NS(draft_id_to_target_id={})))

    def test_constants_and_engram_regex(self) -> None:
        self.assertEqual(len(ob.FP4_VALUES), 16)
        self.assertEqual(ob.FP4_VALUES[0], 0.0)
        self.assertEqual(ob.FP4_VALUES[4], 2.0)
        self.assertEqual(ob.FP4_VALUES[-1], -6.0)
        self.assertIn("head.weight", ob.DRAFT_EXTRAS)
        self.assertIsNotNone(ob.ENGRAM.fullmatch("layers.0.engram.embed.weight"))
        self.assertIsNone(ob.ENGRAM.fullmatch("layers.0.ffn.experts.1.w1.weight"))


class DecodeTest(unittest.TestCase):
    def test_fp8_dense_scales_to_bf16(self) -> None:
        w = th.ones((64, 32), dtype=th.float8_e4m3fn)
        s = th.full((2, 1), 2.0, dtype=th.float8_e8m0fnu)
        out = ob.decode(w, s, "fp8")
        self.assertEqual(tuple(out.shape), (64, 32))
        self.assertIs(out.dtype, th.bfloat16)
        self.assertEqual(out[0, 0].item(), 2.0)
        self.assertEqual(out[63, 31].item(), 2.0)

    def test_fp8_engram_scales_to_bf16(self) -> None:
        w = th.ones((64, 32), dtype=th.float8_e4m3fn)
        s = th.full((64, 1), 2.0, dtype=th.float8_e8m0fnu)
        out = ob.decode(w, s, "engram")
        self.assertEqual(tuple(out.shape), (64, 32))
        self.assertEqual(out[0, 0].item(), 2.0)
        self.assertEqual(out[63, 31].item(), 2.0)

    def test_fp4_expert_nibbles_to_bf16(self) -> None:
        w = th.full((64, 16), 68, dtype=th.int8)
        s = th.full((64, 1), 1.0, dtype=th.float8_e8m0fnu)
        out = ob.decode(w, s, "fp4")
        self.assertEqual(tuple(out.shape), (64, 32))
        self.assertEqual(out[0, :4].tolist(), [2.0, 2.0, 2.0, 2.0])
        self.assertEqual(out[63, -1].item(), 2.0)

    def test_bad_layouts_raise(self) -> None:
        w = th.ones((64, 32), dtype=th.float8_e4m3fn)
        s = th.full((2, 1), 2.0, dtype=th.float8_e8m0fnu)
        with self.assertRaises(ValueError):
            ob.decode(w, s, "fp8-bogus")
        with self.assertRaises(ValueError):
            ob.decode(w, th.full((1, 1), 1.0, dtype=th.float8_e8m0fnu), "fp8")
        with self.assertRaises(ValueError):
            ob.decode(th.ones((64, 31), dtype=th.float8_e4m3fn), s, "fp8")
        with self.assertRaises(ValueError):
            ob.decode(th.ones((64, 16), dtype=th.int8), th.full((1, 1), 1.0, dtype=th.float8_e8m0fnu), "fp4")


class PassthroughTest(unittest.TestCase):
    def test_loader_passthrough_when_model_is_not_the_bf16_view(self) -> None:
        original_calls = []

        class Loader:
            def get_all_weights(self, model_config, model):
                original_calls.append(model_config.model)
                yield "original.weights", None

        module = NS(DefaultModelLoader=Loader)
        ob.patch_loader(module)
        with patch.dict(os.environ, {"BF16_VIEW": "/tmp/bf16-view-a"}):
            mc = NS(model="/tmp/other-checkpoint-b")
            out = list(module.DefaultModelLoader.get_all_weights(None, mc, object()))
        self.assertEqual(out, [("original.weights", None)])
        self.assertEqual(original_calls, ["/tmp/other-checkpoint-b"])

    def test_loader_passthrough_without_bf16_view(self) -> None:
        class Loader:
            def get_all_weights(self, model_config, model):
                yield "original.weights", None

        module = NS(DefaultModelLoader=Loader)
        ob.patch_loader(module)
        with patch.dict(os.environ, {"BF16_VIEW": ""}):
            out = list(module.DefaultModelLoader.get_all_weights(None, NS(model="/anywhere"), object()))
        self.assertEqual(out, [("original.weights", None)])

    def test_engram_dtype_and_non_bf16_load_passthrough(self) -> None:
        seen = []

        class Slice:
            def get_dtype(self):
                return th.float8_e4m3fn

        class FakeSF:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get_slice(self, key):
                return Slice()

        class Embedding:
            weight = NS(dtype=th.float16)

            def _checkpoint_index(self, root, key):
                return {key: "x.safetensors"}

            def _load_into_storage(self, root, key, chunk_rows):
                seen.append((root, key, chunk_rows))
                return "original-loader"

        module = NS(
            engram_storage_dtype=lambda root, layer: (th.float8_e4m3fn if layer == 0 else th.float16),
            AscendParallelEngramEmbedding=Embedding,
        )
        ob.patch_engram(module)
        self.assertIs(module.engram_storage_dtype("r", 0), th.bfloat16)
        self.assertIs(module.engram_storage_dtype("r", 1), th.float16)
        with patch.object(ob, "safe_open", lambda *a, **k: FakeSF()):
            emb = Embedding()
            out = emb._load_into_storage(Path("/tmp"), "layers.0.engram.embed.weight", 8)
        self.assertEqual(out, "original-loader")
        self.assertEqual(seen, [(Path("/tmp"), "layers.0.engram.embed.weight", 8)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
