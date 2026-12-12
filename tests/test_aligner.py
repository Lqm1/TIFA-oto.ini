import json
import math
import pathlib
import struct
import sys
import tempfile
import unittest
import wave

import yaml

from src.aligner import (
    TIFA_DIR,
    AlignmentItem,
    AlignmentResult,
    align_voicebank,
    build_alignment,
    export_htk,
    load_models,
    resolve_model_paths,
)
from src.g2p import build_dictionary


def _write_fake_model_dir(
    directory: pathlib.Path,
    *,
    kind: str,
    checkpoint_name: str = "model.pt",
) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    ckpt = directory / checkpoint_name
    ckpt.write_bytes(b"fake")
    (directory / "config.yaml").write_text(
        "model: {}\ninference: {}\n", encoding="utf-8"
    )
    vocab = {"symbols": {"ja/a": 3}} if kind == "fa" else {"events": ["AP", "EP", "GS"]}
    (directory / "vocabulary.json").write_text(json.dumps(vocab), encoding="utf-8")
    return ckpt


def _write_sine_wav(path: pathlib.Path, duration: float = 1.0, sr: int = 48000) -> None:
    count = int(duration * sr)
    frames = bytearray()
    for i in range(count):
        sample = int(8000 * math.sin(2 * math.pi * 440 * i / sr))
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(bytes(frames))


class AlignerUnitTest(unittest.TestCase):
    def test_resolve_model_paths_direct_and_extracted_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            direct_dir = root / "direct"
            fa_ckpt = _write_fake_model_dir(direct_dir, kind="fa")
            ved_ckpt = _write_fake_model_dir(direct_dir / "ved", kind="ved")
            self.assertEqual(resolve_model_paths(direct_dir), (fa_ckpt, ved_ckpt))

            extracted_dir = root / "extracted"
            sub_fa = _write_fake_model_dir(extracted_dir / "TIFA-1.0", kind="fa")
            sub_ved = _write_fake_model_dir(extracted_dir / "VED-2026.10", kind="ved")
            self.assertEqual(resolve_model_paths(extracted_dir), (sub_fa, sub_ved))

            self.assertEqual(
                resolve_model_paths(
                    root / "empty",
                    model_path=sub_fa.parent,
                    ved_model_path=sub_ved,
                ),
                (sub_fa, sub_ved),
            )

    def test_resolve_model_paths_errors_on_missing_or_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError):
                resolve_model_paths(empty)

            ambiguous = root / "ambiguous"
            _write_fake_model_dir(ambiguous / "TIFA-1.0", kind="fa")
            _write_fake_model_dir(ambiguous / "TIFA-1.0-ST", kind="fa")
            with self.assertRaisesRegex(ValueError, "Multiple TIFA models"):
                resolve_model_paths(ambiguous)

    def test_build_alignment_gaps_explicit_breaks_and_events(self):
        wav_path = pathlib.Path("sample.wav")
        result = build_alignment(
            wav_path=wav_path,
            duration=2.0,
            timestep=0.01,
            spans=[
                (20, 30),  # AP
                (35, 50),  # a
                (55, 65),  # k (< 0.1s gap -> merge with preceding a)
                (65, 80),  # a
                (82, 95),  # sa (explicit break -> keep 0.02s SP)
                (95, 110),  # a
                (110, 120),  # ta (0ms explicit break -> BND)
                (120, 140),  # a
                (160, 180),  # N (>= 0.1s gap -> SP)
            ],
            phonemes=[
                "AP",
                "ja/a",
                "ja/k",
                "ja/a",
                "ja/s",
                "ja/a",
                "ja/t",
                "ja/a",
                "ja/N",
            ],
            word_ids=[1, 2, 3, 3, 4, 4, 5, 5, 6],
            texts=["AP", "あ", "か", "さ", "た", "ん"],
            explicit_breaks=frozenset({2, 3}),
        )
        self.assertEqual(
            result.word_seq,
            ["SP", "AP", "SP", "あ", "か", "SP", "さ", "BND", "た", "SP", "ん", "SP"],
        )
        self.assertEqual(
            result.phone_seq,
            [
                "SP",
                "AP",
                "SP",
                "a",
                "k",
                "a",
                "SP",
                "s",
                "a",
                "t",
                "a",
                "SP",
                "N",
                "SP",
            ],
        )
        # Leading SP and gap before AP remain intact.
        for actual, expected in zip(
            result.word_times,
            [
                (0.0, 0.2),
                (0.2, 0.3),
                (0.3, 0.35),
                # "あ" extends to "か"'s start (0.55), without moving "か".
                (0.35, 0.55),
                (0.55, 0.8),
                # Explicit break keeps small 0.02s gap as SP, "さ" stays intact, 0ms gap as BND.
                (0.8, 0.82),
                (0.82, 1.1),
                (1.1, 1.1),
                (1.1, 1.4),
                (1.4, 1.6),
                (1.6, 1.8),
                (1.8, 2.0),
            ],
            strict=True,
        ):
            self.assertAlmostEqual(actual[0], expected[0], places=6)
            self.assertAlmostEqual(actual[1], expected[1], places=6)

    def test_build_alignment_skipped_phones_and_words(self):
        wav_path = pathlib.Path("skip.wav")
        # Skipped single phone inside multi-phone word is retained; skipped whole word causes break.
        partial = build_alignment(
            wav_path=wav_path,
            duration=1.0,
            timestep=0.01,
            spans=[(10, 30), (30, 30), (30, 30), (30, 30), (30, 50)],
            phonemes=["ja/a", "ja/k", "ja/a", "ja/s", "ja/a"],
            word_ids=[1, 2, 2, 3, 3],
            texts=["あ", "か", "さ"],
            explicit_breaks=frozenset(),
        )
        self.assertEqual(partial.word_seq, ["SP", "あ", "BND", "さ", "SP"])
        self.assertEqual(partial.phone_seq, ["SP", "a", "s", "a", "SP"])
        self.assertEqual(partial.phone_times[2], (0.3, 0.3))

        # All words skipped -> single SP covering whole recording.
        empty = build_alignment(
            wav_path=wav_path,
            duration=1.0,
            timestep=0.01,
            spans=[(10, 10)],
            phonemes=["ja/a"],
            word_ids=[1],
            texts=["あ"],
            explicit_breaks=frozenset(),
        )
        self.assertEqual(empty.word_seq, ["SP"])
        self.assertEqual(empty.word_times, [(0.0, 1.0)])
        self.assertEqual(empty.phone_seq, ["SP"])
        self.assertEqual(empty.phone_times, [(0.0, 1.0)])

    def test_export_htk_writes_100ns_labels_and_omits_zero_width_phones(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = pathlib.Path(tmp) / "test.wav"
            result = AlignmentResult(
                wav_path=wav_path,
                duration=0.5,
                phone_seq=["SP", "s", "a", "SP"],
                phone_times=[(0.0, 0.1), (0.1, 0.1), (0.1, 0.4), (0.4, 0.5)],
                word_seq=["SP", "さ", "SP"],
                word_times=[(0.0, 0.1), (0.1, 0.4), (0.4, 0.5)],
            )
            export_htk([result])

            phone_lab = (pathlib.Path(tmp) / "htk" / "phones" / "test.lab").read_text(
                encoding="utf-8"
            )
            word_lab = (pathlib.Path(tmp) / "htk" / "words" / "test.lab").read_text(
                encoding="utf-8"
            )
            self.assertEqual(
                phone_lab,
                "0 1000000 SP\n1000000 4000000 a\n4000000 5000000 SP\n",
            )
            self.assertEqual(
                word_lab,
                "0 1000000 SP\n1000000 4000000 さ\n4000000 5000000 SP\n",
            )


class AlignerIntegrationTest(unittest.TestCase):
    def test_end_to_end_tiny_tifa_alignment_and_htk_export(self):
        tifa_path = str(TIFA_DIR)
        if tifa_path not in sys.path:
            sys.path.append(tifa_path)

        import torch
        from inference.backend import ForcedAlignmentInferenceModel
        from lib.config.schema import ConfigurationScope, InferenceConfig, ModelConfig

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            model_dir = root / "model"
            model_dir.mkdir()

            config_data = {
                "model": {
                    "arch": "ForcedAlignmentModel",
                    "max_vocab_size": 32,
                    "in_dim": 80,
                    "embedding_dim": 16,
                    "out_dim": 16,
                    "backbone": {
                        "cls": "modules.backbones.jebf.JEBFBackbone",
                        "kwargs": {
                            "dim": 16,
                            "num_layers": 1,
                            "num_heads": 2,
                            "head_dim": 8,
                            "attn_type": "joint",
                            "ffn_type": "glu",
                            "qk_norm": True,
                            "use_rope": True,
                        },
                    },
                },
                "inference": {
                    "features": {
                        "audio_sample_rate": 48000,
                        "hop_size": 480,
                        "fft_size": 2048,
                        "win_size": 2048,
                        "spectrogram": {
                            "type": "mel",
                            "num_bins": 80,
                            "fmin": 0.0,
                            "fmax": 8000.0,
                        },
                    }
                },
            }
            (model_dir / "config.yaml").write_text(
                yaml.safe_dump(config_data), encoding="utf-8"
            )
            vocab_data = {
                "symbols": {
                    "ja/N": 3,
                    "ja/a": 4,
                    "ja/cl": 5,
                    "ja/i": 6,
                    "ja/k": 7,
                    "ja/ky": 8,
                }
            }
            (model_dir / "vocabulary.json").write_text(
                json.dumps(vocab_data), encoding="utf-8"
            )

            model_cfg = ModelConfig.model_validate(
                config_data["model"], scope=ConfigurationScope.FA
            )
            inf_cfg = InferenceConfig.model_validate(
                config_data["inference"], scope=ConfigurationScope.FA
            )
            tiny_backend = ForcedAlignmentInferenceModel(model_cfg, inf_cfg)
            torch.save(
                {"state_dict": tiny_backend.state_dict()}, model_dir / "model.pt"
            )

            wav_path = root / "voicebank" / "_あきゃ_ん.wav"
            wav_path.parent.mkdir()
            _write_sine_wav(wav_path, duration=1.0, sr=48000)

            resolved_fa, resolved_ved = resolve_model_paths(root, model_path=model_dir)
            self.assertIsNone(resolved_ved)
            backend, vocabulary, ved, ved_tokens = load_models(resolved_fa)
            self.assertIsNone(ved)
            self.assertEqual(ved_tokens, {})

            dictionary = build_dictionary(["あ", "きゃ", "ん"], vocabulary)
            items = [AlignmentItem(wav_path, ["あ", "きゃ", "ん"], frozenset({2}))]
            results = align_voicebank(backend, vocabulary, items, dictionary)
            self.assertEqual(len(results), 1)
            export_htk(results)

            self.assertTrue(
                (wav_path.parent / "htk" / "phones" / "_あきゃ_ん.lab").is_file()
            )
            self.assertTrue(
                (wav_path.parent / "htk" / "words" / "_あきゃ_ん.lab").is_file()
            )
