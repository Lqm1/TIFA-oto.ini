"""Run TIFA forced alignment and export HTK labels."""

from __future__ import annotations

import json
import pathlib
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from inference.backend import InferenceBackend
    from inference.module import VoiceEventInferenceModule
    from lib.vocabulary import Vocabulary

SOURCE_DIR = pathlib.Path(__file__).resolve().parent
TIFA_DIR = SOURCE_DIR / "TIFA"
VOICE_EVENTS = frozenset({"AP", "EP", "GS"})
MIN_SP_LENGTH = 0.1


@dataclass(frozen=True, slots=True)
class AlignmentItem:
    """Input transcription for one voicebank WAV file."""

    wav_path: pathlib.Path
    speech_tokens: list[str]
    explicit_breaks: frozenset[int]


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    """Aligned phone and word tiers in seconds for one recording."""

    wav_path: pathlib.Path
    duration: float
    phone_seq: list[str]
    phone_times: list[tuple[float, float]]
    word_seq: list[str]
    word_times: list[tuple[float, float]]


@dataclass
class _AlignedWord:
    label: str
    phones: list[tuple[str, tuple[float, float]]]
    is_event: bool
    break_before: bool

    @property
    def start(self) -> float:
        return self.phones[0][1][0]

    @property
    def end(self) -> float:
        return self.phones[-1][1][1]


def _ensure_tifa_on_path() -> None:
    # TIFA uses absolute imports from its own source tree.
    tifa_path = str(TIFA_DIR)
    if tifa_path not in sys.path:
        sys.path.append(tifa_path)


def _checkpoint_file_in_dir(directory: pathlib.Path) -> pathlib.Path | None:
    if not directory.is_dir():
        return None
    default_model = directory / "model.pt"
    if default_model.is_file():
        return default_model
    candidates = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix in {".pt", ".ckpt"}
    )
    return candidates[0] if len(candidates) == 1 else None


def _vocab_kind(directory: pathlib.Path) -> Literal["fa", "ved"] | None:
    config_path = directory / "config.yaml"
    vocab_path = directory / "vocabulary.json"
    if not (config_path.is_file() and vocab_path.is_file()):
        return None
    try:
        data = json.loads(vocab_path.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if isinstance(data.get("symbols"), dict):
        return "fa"
    if isinstance(data.get("events"), list):
        return "ved"
    return None


def _resolve_explicit_path(
    path: pathlib.Path, expected_kind: Literal["fa", "ved"]
) -> pathlib.Path:
    if path.is_dir():
        checkpoint = _checkpoint_file_in_dir(path)
        if checkpoint is None:
            raise FileNotFoundError(f"No model checkpoint found in {path}.")
        model_dir = path
    else:
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        checkpoint = path
        model_dir = path.parent

    if (
        not (model_dir / "config.yaml").is_file()
        or not (model_dir / "vocabulary.json").is_file()
    ):
        raise FileNotFoundError(
            f"config.yaml and vocabulary.json must exist alongside {checkpoint}."
        )
    if _vocab_kind(model_dir) != expected_kind:
        kind_label = "FA" if expected_kind == "fa" else "VED"
        raise ValueError(
            f"{model_dir / 'vocabulary.json'} is not a valid {kind_label} vocabulary."
        )
    return checkpoint


def _scan_model_subdirs(
    ckpt_dir: pathlib.Path, kind: Literal["fa", "ved"]
) -> list[pathlib.Path]:
    if not ckpt_dir.is_dir():
        return []
    matches: list[pathlib.Path] = []
    for subdir in sorted(ckpt_dir.iterdir()):
        if not subdir.is_dir() or _vocab_kind(subdir) != kind:
            continue
        checkpoint = _checkpoint_file_in_dir(subdir)
        if checkpoint is not None:
            matches.append(checkpoint)
    return matches


def resolve_model_paths(
    ckpt_dir: pathlib.Path,
    model_path: pathlib.Path | None = None,
    ved_model_path: pathlib.Path | None = None,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Locate the TIFA forced-alignment checkpoint and optional VED checkpoint."""
    if model_path is not None:
        resolved_fa = _resolve_explicit_path(model_path, "fa")
    elif (
        _vocab_kind(ckpt_dir) == "fa"
        and (direct := _checkpoint_file_in_dir(ckpt_dir)) is not None
    ):
        resolved_fa = direct
    else:
        fa_candidates = _scan_model_subdirs(ckpt_dir, "fa")
        if len(fa_candidates) == 1:
            resolved_fa = fa_candidates[0]
        elif len(fa_candidates) > 1:
            dirs = ", ".join(str(path.parent) for path in fa_candidates)
            raise ValueError(
                f"Multiple TIFA models found in {ckpt_dir}: {dirs}. Specify one with --model."
            )
        else:
            raise FileNotFoundError(
                f"No TIFA model found in {ckpt_dir}. "
                f"Place model.pt, config.yaml, and vocabulary.json in {ckpt_dir} or pass --model."
            )

    if ved_model_path is not None:
        resolved_ved: pathlib.Path | None = _resolve_explicit_path(
            ved_model_path, "ved"
        )
    else:
        ved_dir = ckpt_dir / "ved"
        if (
            _vocab_kind(ved_dir) == "ved"
            and (direct_ved := _checkpoint_file_in_dir(ved_dir)) is not None
        ):
            resolved_ved = direct_ved
        else:
            ved_candidates = _scan_model_subdirs(ckpt_dir, "ved")
            if len(ved_candidates) == 1:
                resolved_ved = ved_candidates[0]
            elif len(ved_candidates) > 1:
                dirs = ", ".join(str(path.parent) for path in ved_candidates)
                raise ValueError(
                    f"Multiple VED models found in {ckpt_dir}: {dirs}. "
                    "Specify one with --ved-model."
                )
            else:
                resolved_ved = None

    return resolved_fa, resolved_ved


def load_models(
    model_path: pathlib.Path,
    ved_model_path: pathlib.Path | None = None,
    *,
    explicit_ved: bool = False,
    warn: Callable[[str], None] | None = None,
) -> tuple[
    InferenceBackend,
    Vocabulary,
    VoiceEventInferenceModule | None,
    dict[str, int],
]:
    """Load the TIFA FA model and optional VED model."""
    _ensure_tifa_on_path()

    from inference.api import load_inference_model, load_voice_event_detector
    from inference.module import VoiceEventInferenceModule
    from lib.config.schema import ConfigurationScope
    from lib.vocabulary import NUM_RESERVED_TOKENS

    backend, vocabulary, _ = load_inference_model(
        model_path, scope=ConfigurationScope.FA
    )
    ved: VoiceEventInferenceModule | None = None
    ved_event_tokens: dict[str, int] = {}

    if ved_model_path is not None:
        detector, events, ved_config = load_voice_event_detector(ved_model_path)
        supported_tokens: dict[str, int] = {}
        for event in events:
            token = vocabulary.encode(event, None)
            if token is not None and token >= NUM_RESERVED_TOKENS:
                supported_tokens[event] = token
        if not supported_tokens:
            if explicit_ved:
                raise ValueError(
                    "The FA model vocabulary does not support any events from the specified VED model."
                )
            if warn is not None:
                warn(
                    "Skipping VED model: the FA model vocabulary does not support any VED events."
                )
        else:
            if ved_config.features is None:
                raise ValueError("VED model configuration is missing feature settings.")
            ved = VoiceEventInferenceModule(detector, events, ved_config.features)
            ved_event_tokens = supported_tokens

    return backend, vocabulary, ved, ved_event_tokens


def build_alignment(
    wav_path: pathlib.Path,
    duration: float,
    timestep: float,
    spans: Sequence[tuple[int | float, int | float]],
    phonemes: Sequence[str],
    word_ids: Sequence[int],
    texts: Sequence[str],
    explicit_breaks: frozenset[int],
    language: str = "ja",
) -> AlignmentResult:
    """Convert raw TIFA frame spans into post-processed second-unit intervals."""
    prefix = f"{language}/"
    grouped_words: list[
        tuple[str, list[tuple[str, tuple[float, float]]], bool, int | None]
    ] = []
    speech_index = 0

    current_word_id: int | None = None
    current_phones: list[tuple[str, tuple[float, float]]] = []

    def flush_word(word_id: int, phones: list[tuple[str, tuple[float, float]]]) -> None:
        nonlocal speech_index
        label = texts[word_id - 1]
        is_event = label in VOICE_EVENTS and len(phones) == 1 and phones[0][0] == label
        word_speech_index: int | None = None
        if not is_event:
            word_speech_index = speech_index
            speech_index += 1
        grouped_words.append((label, phones, is_event, word_speech_index))

    for raw_phone, (start_frame, end_frame), word_id in zip(
        phonemes, spans, word_ids, strict=True
    ):
        phone = raw_phone.removeprefix(prefix)
        start = max(0.0, min(float(start_frame) * timestep, duration))
        end = max(start, min(float(end_frame) * timestep, duration))
        if word_id != current_word_id:
            if current_word_id is not None:
                flush_word(current_word_id, current_phones)
            current_word_id = word_id
            current_phones = []
        current_phones.append((phone, (start, end)))

    if current_word_id is not None:
        flush_word(current_word_id, current_phones)

    kept: list[_AlignedWord] = []
    pending_break = False
    for label, word_phones, is_event, word_speech_index in grouped_words:
        if word_phones[-1][1][1] <= word_phones[0][1][0]:
            if not is_event:
                pending_break = True
            continue
        break_before = pending_break or (
            not is_event
            and word_speech_index is not None
            and word_speech_index in explicit_breaks
        )
        kept.append(_AlignedWord(label, list(word_phones), is_event, break_before))
        pending_break = False

    if not kept:
        full_span = (0.0, duration)
        return AlignmentResult(
            wav_path=wav_path,
            duration=duration,
            phone_seq=["SP"],
            phone_times=[full_span],
            word_seq=["SP"],
            word_times=[full_span],
        )

    for idx in range(len(kept) - 1):
        prev_word = kept[idx]
        curr_word = kept[idx + 1]
        if prev_word.is_event or curr_word.is_event or curr_word.break_before:
            continue
        gap = curr_word.start - prev_word.end
        if 0.0 < gap < MIN_SP_LENGTH:
            last_ph, (last_start, _) = prev_word.phones[-1]
            prev_word.phones[-1] = (last_ph, (last_start, curr_word.start))

    phone_seq: list[str] = []
    phone_times: list[tuple[float, float]] = []
    word_seq: list[str] = []
    word_times: list[tuple[float, float]] = []

    first_start = kept[0].start
    if first_start > 0.0:
        lead_span = (0.0, first_start)
        phone_seq.append("SP")
        phone_times.append(lead_span)
        word_seq.append("SP")
        word_times.append(lead_span)

    for idx, word in enumerate(kept):
        if idx > 0:
            prev = kept[idx - 1]
            if word.start > prev.end:
                gap_span = (prev.end, word.start)
                phone_seq.append("SP")
                phone_times.append(gap_span)
                word_seq.append("SP")
                word_times.append(gap_span)
            elif word.break_before and not prev.is_event and not word.is_event:
                word_seq.append("BND")
                word_times.append((prev.end, prev.end))

        for phone, span in word.phones:
            phone_seq.append(phone)
            phone_times.append(span)
        word_seq.append(word.label)
        word_times.append((word.start, word.end))

    last_end = kept[-1].end
    if last_end < duration:
        tail_span = (last_end, duration)
        phone_seq.append("SP")
        phone_times.append(tail_span)
        word_seq.append("SP")
        word_times.append(tail_span)

    return AlignmentResult(
        wav_path=wav_path,
        duration=duration,
        phone_seq=phone_seq,
        phone_times=phone_times,
        word_seq=word_seq,
        word_times=word_times,
    )


def align_voicebank(
    backend: InferenceBackend,
    vocabulary: Vocabulary,
    items: Sequence[AlignmentItem],
    dictionary: Mapping[str, Sequence[str]],
    *,
    ved: VoiceEventInferenceModule | None = None,
    ved_event_tokens: dict[str, int] | None = None,
    language: str = "ja",
) -> list[AlignmentResult]:
    """Run TIFA inference on all voicebank items and return alignments in input order."""
    if not items:
        return []

    _ensure_tifa_on_path()

    import librosa
    import torch
    import torch.nn.functional as F
    import torch.utils.data
    from g2pflow import G2PGroup, G2PReading, G2PWord
    from inference.api import run_inference
    from lib.audio import load_audio
    from lib.g2p_encoding import encode_paths
    from lightning.pytorch.callbacks import Callback
    from training.data import collate_nd

    stop_symbols = set(ved.events) if ved is not None else set()

    @dataclass(frozen=True)
    class _EncodedItem:
        identifier: str
        item: AlignmentItem
        tensors: dict[str, torch.Tensor]
        lexicon: list[list[dict[str, Any]]]
        texts: list[str]

    def _pad_short_waveform(waveform: torch.Tensor, spec_fn: Any) -> torch.Tensor:
        win_size = int(getattr(spec_fn, "win_size", 0))
        hop_size = int(getattr(spec_fn, "hop_size", 0))
        min_samples = (win_size - hop_size + 1) // 2 + 1
        if waveform.numel() < min_samples:
            target = max(win_size, min_samples)
            return F.pad(waveform, (0, target - waveform.numel()))
        return waveform

    encoded_items: list[_EncodedItem] = []
    for item in items:
        g2p_words = [
            G2PWord(
                text=kana,
                language=language,
                readings=[
                    G2PReading(
                        paths=[
                            [
                                G2PGroup(
                                    script=kana,
                                    phonemes=list(dictionary[kana]),
                                )
                            ]
                        ]
                    )
                ],
            )
            for kana in item.speech_tokens
        ]
        data, lexicon, texts = encode_paths(
            g2p_words,
            vocabulary,
            oov_handling="raise",
            languages=[language],
            stop_symbols=stop_symbols,
        )
        encoded_items.append(
            _EncodedItem(
                identifier=item.wav_path.name,
                item=item,
                tensors={key: torch.from_numpy(value) for key, value in data.items()},
                lexicon=lexicon,
                texts=texts,
            )
        )

    class _VoicebankDataset(torch.utils.data.Dataset[dict[str, Any]]):
        def __init__(self, entries: Sequence[_EncodedItem]):
            self.entries = list(entries)

        def __len__(self) -> int:
            return len(self.entries)

        def __getitem__(self, index: int) -> dict[str, Any]:
            entry = self.entries[index]
            audio, sr = load_audio(entry.item.wav_path)
            if audio.size == 0:
                raise ValueError(f"Audio file is empty: {entry.item.wav_path}")

            fa_audio = (
                audio
                if sr == backend.sample_rate
                else librosa.resample(audio, orig_sr=sr, target_sr=backend.sample_rate)
            )
            fa_waveform = torch.from_numpy(fa_audio).float()
            duration = len(fa_waveform) / backend.sample_rate
            fa_spec_fn = getattr(backend, "spec_fn", None)
            if fa_spec_fn is not None:
                fa_waveform = _pad_short_waveform(fa_waveform, fa_spec_fn)

            sample: dict[str, Any] = {
                "skip": False,
                "identifier": entry.identifier,
                "warning": "",
                "waveform": fa_waveform,
                "duration": duration,
                **entry.tensors,
                "lexicon": entry.lexicon,
                "texts": entry.texts,
            }
            if ved is not None:
                ved_sr = ved.spec_fn.sample_rate
                ved_audio = (
                    audio
                    if sr == ved_sr
                    else librosa.resample(audio, orig_sr=sr, target_sr=ved_sr)
                )
                ved_waveform = _pad_short_waveform(
                    torch.from_numpy(ved_audio).float(), ved.spec_fn
                )
                sample["ved_waveform"] = ved_waveform
            return sample

        @staticmethod
        def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "warning": [],
                "identifier": [sample["identifier"] for sample in batch],
                **{
                    key: collate_nd([sample[key] for sample in batch], pad_value=0.0)
                    for key in ("waveform", "ved_waveform")
                    if key in batch[0]
                },
                "duration": torch.tensor(
                    [sample["duration"] for sample in batch], dtype=torch.float32
                ),
                **{
                    key: collate_nd([sample[key] for sample in batch], ndim=ndim)
                    for key, ndim in (
                        ("paths", 2),
                        ("words", 1),
                        ("groups", 2),
                        ("candidates", 2),
                    )
                },
                "lexicon": [sample["lexicon"] for sample in batch],
                "texts": [sample["texts"] for sample in batch],
            }

    class _AlignmentCollector(Callback):
        def __init__(self, entries: Sequence[_EncodedItem]):
            super().__init__()
            self._entries = {entry.identifier: entry.item for entry in entries}
            self.results: dict[str, AlignmentResult] = {}

        def on_predict_batch_end(
            self,
            trainer: Any,
            pl_module: Any,
            outputs: Any,
            batch: Any,
            batch_idx: int,
            dataloader_idx: int = 0,
        ) -> None:
            if not outputs or "duration" not in batch:
                return
            durations = dict(
                zip(
                    batch["identifier"],
                    batch["duration"].detach().cpu().tolist(),
                    strict=True,
                )
            )
            for result in outputs:
                identifier = result["identifier"]
                item = self._entries[identifier]
                self.results[identifier] = build_alignment(
                    wav_path=item.wav_path,
                    duration=float(durations[identifier]),
                    timestep=backend.timestep,
                    spans=result["spans"].detach().cpu().tolist(),
                    phonemes=result["phonemes"],
                    word_ids=result["words"].detach().cpu().tolist(),
                    texts=result["texts"],
                    explicit_breaks=item.explicit_breaks,
                    language=language,
                )

    dataset = _VoicebankDataset(encoded_items)
    collector = _AlignmentCollector(encoded_items)
    with torch.inference_mode():
        run_inference(
            backend=backend,
            dataset=dataset,
            callbacks=[collector],
            batch_size=1,
            num_workers=0,
            precision="32-true",
            mode="predict",
            score_unit="none",
            skip_penalty=0.5,
            ved=ved,
            ved_event_tokens=ved_event_tokens,
        )

    return [collector.results[entry.identifier] for entry in encoded_items]


def export_htk(predictions: Sequence[AlignmentResult]) -> None:
    """Write HTK phone and word label files matching SOFA's htk layout."""
    for prediction in predictions:
        phone_lines = "".join(
            f"{round(start * 10_000_000)} {round(end * 10_000_000)} {phone}\n"
            for phone, (start, end) in zip(
                prediction.phone_seq, prediction.phone_times, strict=True
            )
            if end > start
        )
        phone_path = (
            prediction.wav_path.parent
            / "htk"
            / "phones"
            / prediction.wav_path.with_suffix(".lab").name
        )
        phone_path.parent.mkdir(parents=True, exist_ok=True)
        phone_path.write_text(phone_lines, encoding="utf-8")

        word_lines = "".join(
            f"{round(start * 10_000_000)} {round(end * 10_000_000)} {word}\n"
            for word, (start, end) in zip(
                prediction.word_seq, prediction.word_times, strict=True
            )
        )
        word_path = (
            prediction.wav_path.parent
            / "htk"
            / "words"
            / prediction.wav_path.with_suffix(".lab").name
        )
        word_path.parent.mkdir(parents=True, exist_ok=True)
        word_path.write_text(word_lines, encoding="utf-8")
