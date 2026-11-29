"""Command line entry point, over the same engine the web UI uses."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import audio, jobs, lrc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stt2lrc",
        description="Turn one audio file into a .lrc, or add romaji to a .lrc you already have.",
    )
    parser.add_argument(
        "audio", type=Path, nargs="?", help="the song (mp3, m4a, flac, wav, wv, dsf, ...)"
    )
    parser.add_argument(
        "-l", "--lyrics", type=Path,
        help="a lyric file to align instead of transcribing (plain text, lrc or srt)",
    )
    parser.add_argument(
        "--romaji", type=Path, metavar="LRC",
        help="fill missing romaji into a .lrc that already has timestamps (no audio needed)",
    )
    parser.add_argument(
        "--replace", action="store_true",
        help="with --romaji, rewrite romaji lines the file already has",
    )
    parser.add_argument(
        "-o", "--out", type=Path, help="output .lrc path (default: alongside the input)"
    )
    parser.add_argument(
        "--lang", choices=("ja", "en", "auto"), default="auto",
        help="force a language instead of detecting it (default: auto)",
    )
    parser.add_argument(
        "--stdout", action="store_true", help="print the .lrc instead of writing it"
    )
    parser.add_argument(
        "--json", action="store_true", help="print the job as JSON, rows included"
    )
    parser.add_argument("--keep-rows", type=Path, help="also save the rows as JSON")
    parser.add_argument(
        "--workdir", type=Path, default=Path(os.environ.get("STT2LRC_WORK", "./work")),
        help="scratch and cache directory (default: ./work)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.romaji is not None:
        return _romaji_mode(args)

    if args.audio is None:
        return _die("give me a song, or use --romaji on a lyric file")
    if not args.audio.is_file():
        return _die(f"no such file: {args.audio}")
    if args.audio.suffix.lower() not in audio.AUDIO_SUFFIXES:
        return _die(f"{args.audio.suffix or 'no extension'} is not an audio format we handle")
    if args.lyrics is not None and not args.lyrics.is_file():
        return _die(f"no such lyric file: {args.lyrics}")

    try:
        info = audio.probe(args.audio)
    except audio.DecodeError as error:
        return _die(str(error))
    print(
        f"{args.audio.name}  {info.duration / 60:.1f} min  {info.codec}  "
        f"{info.sample_rate} Hz  {info.channels} ch",
        file=sys.stderr,
    )

    engine = jobs.Engine(args.workdir)
    job = engine.submit(
        jobs.Job(
            source=args.audio,
            mode=jobs.Mode.ALIGN if args.lyrics else jobs.Mode.TRANSCRIBE,
            lyrics_path=args.lyrics,
            language=None if args.lang == "auto" else args.lang,
            title=args.audio.stem,
        )
    )
    return _finish(args, job, engine, fallback=args.audio.with_suffix(".lrc"))


def _romaji_mode(args: argparse.Namespace) -> int:
    """Add the missing romaji to a lyric file that already has timestamps."""
    path: Path = args.romaji
    if not path.is_file():
        return _die(f"no such lyric file: {path}")
    if path.suffix.lower() not in (".lrc", ".txt", ".srt", ".text"):
        return _die(f"{path.suffix or 'no extension'} is not a lyric file")

    engine = jobs.Engine(args.workdir)
    job = engine.submit(
        jobs.Job(
            mode=jobs.Mode.ROMAJI,
            lyrics_path=path,
            title=path.stem,
            replace_romaji=args.replace,
        )
    )
    if args.lyrics is not None:
        print("note: --lyrics is ignored with --romaji", file=sys.stderr)
    return _finish(args, job, engine, fallback=path.with_suffix(".romaji.lrc"))


def _finish(args: argparse.Namespace, job: jobs.Job, engine: jobs.Engine, *, fallback: Path) -> int:
    """Wait for the job, report it the same way for every mode, write the result."""
    last = ""
    try:
        while job.stage not in {jobs.Stage.DONE, jobs.Stage.FAILED}:
            current = f"{job.stage.value} {job.progress}%"
            if current != last:
                print(f"\r{current:<24}", end="", file=sys.stderr, flush=True)
                last = current
            _sleep()
    except KeyboardInterrupt:
        return _die("interrupted", code=130)

    print("\r" + " " * 24 + "\r", end="", file=sys.stderr)
    if job.stage is jobs.Stage.FAILED:
        return _die(job.error)

    for warning in job.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    problems = lrc.validate(job.rows)
    if problems:
        print(f"note: {len(problems)} format problem(s), first: {problems[0]}", file=sys.stderr)
    if job.detected_language:
        print(
            f"language: {job.detected_language} ({job.language_probability:.0%})",
            file=sys.stderr,
        )
    if job.note:
        print(job.note, file=sys.stderr)

    if args.json:
        print(json.dumps(job.as_dict(), ensure_ascii=False, indent=2))
    elif args.stdout:
        print(job.output)
    else:
        target = args.out or fallback
        target.write_bytes(job.output.encode("utf-8"))
        print(f"{len(job.rows)} lines -> {target}", file=sys.stderr)

    if args.keep_rows:
        args.keep_rows.write_text(json.dumps(job.as_dict(), ensure_ascii=False, indent=2))
    return 0


def _sleep(job: jobs.Job | None = None) -> None:
    import time

    time.sleep(0.25)


def _die(message: str, code: int = 2) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
