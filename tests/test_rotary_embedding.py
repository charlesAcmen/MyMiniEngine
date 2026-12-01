"""Independent FP32 RoPE references at low-precision position boundaries."""

from __future__ import annotations

import unittest

import torch

from miniengine.model import RotaryEmbedding


class RotaryEmbeddingPrecisionTests(unittest.TestCase):
    @staticmethod
    def _reference(positions, head_dim, theta, dtype):
        # Build from original integer positions and architecture scalars, never
        # from the module's already-cast inverse-frequency buffer or tables.
        powers = torch.arange(0, head_dim, 2, dtype=torch.float32,
                              device=positions.device) / head_dim
        frequencies = torch.pow(theta, -powers)
        angles = positions.float().unsqueeze(-1) * frequencies
        angles = torch.cat([angles, angles], dim=-1).unsqueeze(2)
        return angles.cos().to(dtype), angles.sin().to(dtype)

    def _check_boundaries(self, device):
        positions = torch.tensor(
            [[255, 256, 257, 258, 2048, 2049, 4097]], device=device
        )
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            with self.subTest(device=device, dtype=dtype):
                rotary = RotaryEmbedding(128, theta=1_000_000.0).to(
                    device=device, dtype=dtype
                )
                cos, sin = rotary(positions, 4098)
                expected_cos, expected_sin = self._reference(
                    positions, 128, 1_000_000.0, dtype
                )
                self.assertEqual(cos.dtype, dtype)
                self.assertEqual(sin.dtype, dtype)
                # FP32 pow and reciprocal can differ by a few ulps; evaluate
                # the full table against a separately built reference.
                torch.testing.assert_close(cos.float(), expected_cos.float(),
                                           rtol=0, atol=0.004)
                torch.testing.assert_close(sin.float(), expected_sin.float(),
                                           rtol=0, atol=0.004)
                self.assertFalse(torch.equal(cos[:, 1], cos[:, 2]))
                self.assertFalse(torch.equal(sin[:, 1], sin[:, 2]))
                self.assertFalse(torch.equal(cos[:, 4], cos[:, 5]))
                self.assertFalse(torch.equal(sin[:, 4], sin[:, 5]))

    def test_low_precision_positions_match_independent_fp32_reference(self):
        self._check_boundaries("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_low_precision_positions_match_independent_fp32_reference(self):
        self._check_boundaries("cuda")

    def test_growing_cache_preserves_existing_rows_and_reuses_storage(self):
        rotary = RotaryEmbedding(128, theta=1_000_000.0).to(torch.bfloat16)
        positions = torch.tensor([[255, 256, 257]])
        cos, sin = rotary(positions, 258)
        cos_pointer = rotary._cos.data_ptr()
        sin_pointer = rotary._sin.data_ptr()
        repeated_cos, repeated_sin = rotary(positions, 258)
        self.assertEqual(rotary._cos.data_ptr(), cos_pointer)
        self.assertEqual(rotary._sin.data_ptr(), sin_pointer)
        torch.testing.assert_close(repeated_cos, cos, rtol=0, atol=0)
        torch.testing.assert_close(repeated_sin, sin, rtol=0, atol=0)
        grown_cos, grown_sin = rotary(positions, 4098)
        torch.testing.assert_close(grown_cos, cos, rtol=0, atol=0)
        torch.testing.assert_close(grown_sin, sin, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
