import pathlib
import tomllib
from collections import Counter
from math import isfinite
from typing import Literal, Protocol, cast

import click
import tqdm
import utaupy

from oto_generation import (
    Phrase,
    VoicebankFormat,
    aligned_phrases,
    estimate_bpm,
    generate_timings,
    milliseconds,
)

SOURCE_DIR = pathlib.Path(__file__).resolve().parent


class OtoEntry(Protocol):
    """The fields accepted by utaupy's Oto serializer."""

    filename: str
    alias: str
    offset: float
    overlap: float
    preutterance: float
    consonant: float
    cutoff: float


def positive_bpm(value: str) -> float:
    try:
        bpm = float(value)
    except ValueError as error:
        raise click.BadParameter("Enter a positive BPM.") from error
    if not isfinite(bpm) or bpm <= 0 or not isfinite(60_000 / bpm):
        raise click.BadParameter("Enter a positive BPM.")
    return bpm


with (SOURCE_DIR.parent / "pyproject.toml").open("rb") as f:
    pyproject = tomllib.load(f)


@click.command()
@click.version_option(version=pyproject["project"]["version"])
@click.argument("voicebank_dir_str", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--model",
    "model_path",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=None,
    help="Path to a TIFA checkpoint file or model directory.",
)
@click.option(
    "--ved-model",
    "ved_model_path",
    type=click.Path(exists=True, path_type=pathlib.Path),
    default=None,
    help="Path to a TIFA VED checkpoint file or model directory.",
)
def main(
    voicebank_dir_str: str,
    model_path: pathlib.Path | None,
    ved_model_path: pathlib.Path | None,
):
    print(
        f"TIFA oto.ini {pyproject['project']['version']} - Use TIFA to estimate oto.ini."
    )
    print()

    voicebank_dir = pathlib.Path(voicebank_dir_str)
    voicebank_wav_files = sorted(voicebank_dir.glob("*.wav"))
    if len(voicebank_wav_files) == 0:
        raise click.ClickException("No WAV files found in the specified folder.")

    from aligner import (
        AlignmentItem,
        align_voicebank,
        export_htk,
        load_models,
        resolve_model_paths,
    )
    from g2p import (
        build_dictionary,
        split_transcription_tokens,
        transcription_from_filename,
        transcription_tokens,
    )

    format_ = click.prompt(
        "Output format",
        type=click.Choice[VoicebankFormat | Literal["labels"]](
            ("cv", "cvvc", "vcv", "labels"),
            case_sensitive=False,
        ),
        default="vcv",
    )
    suffix = ""
    limit = None
    if format_ != "labels":
        suffix = input("Alias suffix (leave blank for none): ")
        if "," in suffix:
            raise click.ClickException("The alias suffix cannot contain a comma.")
        if click.confirm("Number duplicate aliases?"):
            limit = click.prompt(
                "Maximum entries per alias",
                type=click.IntRange(min=1),
                default=100,
            )

    print()
    print("Phase 1: Preparing TIFA transcriptions...")
    print()

    graphemes: list[str] = []
    items: list[AlignmentItem] = []
    for wav_path in tqdm.tqdm(voicebank_wav_files):
        transcription = wav_path.with_suffix(".lab")
        try:
            with transcription.open("x", encoding="utf-8") as file:
                file.write(transcription_from_filename(wav_path.stem))
        except FileExistsError:
            pass
        try:
            tokens = transcription_tokens(transcription.read_text(encoding="utf-8-sig"))
        except ValueError as error:
            raise click.ClickException(f"{transcription.name}: {error}") from error
        speech_tokens, explicit_breaks = split_transcription_tokens(tokens)
        if not speech_tokens:
            raise click.ClickException(
                f"No kana in {transcription.name}. Edit the input .lab file."
            )
        graphemes.extend(speech_tokens)
        items.append(AlignmentItem(wav_path, speech_tokens, explicit_breaks))

    print()
    print("Phase 1: Done.")
    print()
    print("Phase 2: Generating label files...")
    print()

    try:
        resolved_model, resolved_ved = resolve_model_paths(
            SOURCE_DIR / "ckpt", model_path, ved_model_path
        )
        backend, vocabulary, ved, ved_event_tokens = load_models(
            resolved_model,
            resolved_ved,
            explicit_ved=ved_model_path is not None,
            warn=lambda msg: click.echo(msg, err=True),
        )
        dictionary = build_dictionary(graphemes, vocabulary)
        predictions = align_voicebank(
            backend,
            vocabulary,
            items,
            dictionary,
            ved=ved,
            ved_event_tokens=ved_event_tokens,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise click.ClickException(str(error)) from error

    export_htk(predictions)

    print()
    print("Phase 2: Done.")
    if format_ == "labels":
        return
    print()
    print("Phase 3: Generating oto.ini file...")
    print()

    recordings: list[tuple[str, list[Phrase]]] = []
    for prediction in predictions:
        try:
            if not isfinite(prediction.duration) or prediction.duration <= 0:
                raise ValueError("Invalid recording duration.")
            phrases = aligned_phrases(
                milliseconds(
                    prediction.phone_seq, prediction.phone_times, prediction.duration
                ),
                milliseconds(
                    prediction.word_seq, prediction.word_times, prediction.duration
                ),
                dictionary,
                prediction.duration * 1000,
            )
        except ValueError as error:
            click.echo(f"Skipping {prediction.wav_path.name}: {error}", err=True)
            continue
        recordings.append((prediction.wav_path.name, phrases))

    bpm = 120.0
    if recordings and format_ != "cv":
        estimate = estimate_bpm(phrases for _, phrases in recordings)
        if estimate is None:
            click.echo("Could not estimate recording BPM. Defaulting to 120.")
        bpm = click.prompt(
            "Recording BPM", value_proc=positive_bpm, default=str(estimate or 120)
        )

    otoini = utaupy.otoini.OtoIni()
    occurrences: Counter[str] = Counter()
    for filename, phrases in tqdm.tqdm(recordings):
        timings = list(generate_timings(phrases, format_, bpm))
        if not timings:
            click.echo(f"Skipping {filename}: no usable vowel intervals.", err=True)
        for timing in timings:
            alias = timing.alias
            occurrences[alias] += 1
            count = occurrences[alias]
            if limit is not None and count > limit:
                continue
            if limit is not None and count > 1:
                alias += str(count)
            oto = utaupy.otoini.Oto()
            entry = cast("OtoEntry", oto)
            entry.filename = filename
            entry.alias = alias + suffix
            entry.offset = timing.offset
            entry.preutterance = timing.preutterance
            entry.overlap = timing.overlap
            entry.consonant = timing.consonant
            entry.cutoff = timing.cutoff
            otoini.append(oto)

    if not otoini:
        raise click.ClickException("No usable oto.ini entries were generated.")
    try:
        # Encode before opening the output so unsupported aliases cannot truncate it.
        output = "".join(f"{oto}\r\n" for oto in otoini).encode("cp932")
    except UnicodeEncodeError as error:
        raise click.ClickException(
            f"oto.ini contains characters unsupported by CP932: {error}"
        ) from error
    (voicebank_dir / "oto-TIFAEstimation.ini").write_bytes(output)

    print()
    print("Phase 3: Done.")


if __name__ == "__main__":
    main()
