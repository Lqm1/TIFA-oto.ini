# TIFA Oto.ini

[![Python Version](https://img.shields.io/badge/python-3.14-blue.svg)](https://docs.python.org/3.14/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

**TIFA Oto.ini** は、UTAU音源からグラフェム抽出およびg2p変換（PyOpenJTalk利用）を行い、[TIFA](https://github.com/openvpi/TIFA) モジュールによるラベル推定を経て、oto.iniファイルの生成を自動化するツールです。

[English README](README_EN.md)

## 目次

- [概要](#概要)
- [機能](#機能)
- [ディレクトリ構造](#ディレクトリ構造)
- [前提条件](#前提条件)
- [インストール方法](#インストール方法)
- [使用方法](#使用方法)
- [注意事項](#注意事項)
- [貢献](#貢献)
- [ライセンス](#ライセンス)
- [連絡先](#連絡先)

## 概要

TIFA Oto.iniは、UTAU音源ファイル名からグラフェム（仮名）を抽出し、**PyOpenJTalk** によるg2p変換を実施します。その後、**TIFA** モジュールがラベル推定を行い、最終的にoto.iniファイル（例: `oto-TIFAEstimation.ini`）を生成します。なお、PyOpenJTalkはg2p変換のみに特化しており、ラベル推定はTIFAが担当します。

## 機能

- **グラフェム抽出:**  
  音声ファイル名から対象のグラフェムを抽出し、TIFA の入力用 `.lab` を生成します。

- **g2p変換 (PyOpenJTalk):**  
  抽出されたテキストから、PyOpenJTalkを利用して音素列を生成します。  
  ※ PyOpenJTalkはg2p変換のみを実施します。

- **ラベル推定 (TIFA):**  
  PyOpenJTalkで得られた音素列およびモデルの語彙を基に、TIFAがラベル推定を行います。VED モデルを併用すると `AP`・`EP`・`GS` の音声イベント検出にも対応します。

- **oto.ini生成:**  
  推定した音素境界から、日本語の単独音（CV）・CVVC・連続音（VCV）の原音設定を生成します。

## ディレクトリ構造

```
Directory structure:
└── TIFA-oto.ini/
    ├── README.md
    ├── README_EN.md
    ├── LICENSE
    ├── pyproject.toml
    ├── uv.lock
    └── src/
        ├── aligner.py
        ├── g2p.py
        ├── main.py
        ├── oto_generation.py
        ├── TIFA/
        ├── tifa-runtime/
        │   └── pyproject.toml
        └── ckpt/
            └── .gitkeep
```

## 前提条件

- **OS** Windows x64
- **uv** 必須です。Python 3.14 と仮想環境は uv が管理します。[uv のインストール手順](https://docs.astral.sh/uv/getting-started/installation/)
- **Git** TIFA サブモジュールを含めてクローンするために使用します。

## インストール方法

uv が未導入の場合は、PowerShell でインストールします。

```powershell
winget install --id astral-sh.uv --exact
```

1. サブモジュールと一緒にリポジトリをクローンします。

   ```powershell
   git clone --recurse-submodules https://github.com/Lqm1/TIFA-oto.ini
   cd TIFA-oto.ini
   ```

2. [uv.lock](uv.lock) で固定した依存パッケージをインストールします。

   ```powershell
   uv sync --locked --no-dev
   ```

3. [TIFA Releases](https://github.com/openvpi/TIFA/releases) から日本語に対応した学習済みモデル（`TIFA-1.0` または `TIFA-1.0-ST`）を取得し、`model.pt`・`config.yaml`・`vocabulary.json` を `src/ckpt/`（直接または展開したフォルダ `src/ckpt/TIFA-1.0/` 等）に配置します。`TIFA-1.0-ST` と併用して `AP`・`EP`・`GS` を検出したい場合は、必要に応じて `VED-2026.10` を `src/ckpt/ved/`（または展開したフォルダとして `src/ckpt/` 配下）に配置してください。

## 使用方法

リポジトリのルートで、対象の UTAU 音源が入ったディレクトリを `uv run` に渡します。

```powershell
uv run --locked --no-dev src/main.py "音源ディレクトリのパス"
```

別の場所にあるモデルを使う場合は、`--model` や `--ved-model` でチェックポイントまたはモデルディレクトリを明示的に指定できます。

実行時、以下のフェーズに分かれた処理が実行されます：

- **Phase 1:**
  WAV と同じ名前の `.lab` がない場合は、ファイル名から仮名を抽出して生成します。

- **Phase 2:**
  `.lab` の仮名列を PyOpenJTalk で音素列へ変換し、TIFA（および任意の VED モデル）で強制アライメントを実行して、推定した HTK ラベルを `htk/phones` と `htk/words` に出力します。

- **Phase 3:**
  推定結果から `oto-TIFAEstimation.ini` を CP932（Windows の Shift_JIS）で生成します。確認後、利用する場合は `oto.ini` として保存してください。

実行時に `cv`、`cvvc`、`vcv`（既定値）から形式を選びます。サフィックスと重複エイリアスへの番号付けも指定できます。番号付けを有効にすると、音源フォルダ全体で同じエイリアスを数え、`か_A4`、`か2_A4` のように番号をサフィックスの前に付けます。エイリアスごとに指定件数まで出力します。

| 形式 | エイリアスの例 | 先行発声の位置 |
| --- | --- | --- |
| CV | `か` | 母音の開始 |
| CVVC | `か`、`a k`、`a い`、`i R` | CV・VV は母音の開始、VC は次の子音の開始、語尾は母音の終了 |
| VCV | `- あ`、`a か`、`a R` | 母音の開始。語尾は母音の終了 |

CVVC と VCV では収録 BPM の推定値が表示されます。Enter で採用するか、収録時の BPM を入力してください。推定値を得られない場合の既定値は 120 です。
HTK ラベルだけを生成する場合は `labels` を選びます。

## 注意事項

- **入力ファイル:**  
  `か.wav`、`_あかさたな.wav` のように、発音を仮名でファイル名に含めてください。仮名列の間のアンダースコアや空白はフレーズを区切ります。

- **入力用 .lab:**
  WAV と同じディレクトリにある同名の `.lab` を編集して、推定する仮名列を指定できます。UTF-8 の1行に、仮名を半角スペースで区切って記入します。フレーズ境界は `きゃ SP あ` のように `SP` で指定します。TIFA / VED が検出した無音や音声イベント（`AP`・`EP`・`GS`）でもフレーズを区切り、VCV では次の音を `- あ` のようなフレーズ先頭として扱います。入力用 `.lab` は再実行時にも読み込まれます。

## 貢献

バグ報告、機能追加の提案、プルリクエストなど、どなたからの貢献も歓迎します。まずは [Issue](https://github.com/Lqm1/TIFA-oto.ini/issues) をご利用ください。

リポジトリのルートで開発用の依存をインストールし、Ruff のリントと書式チェック、ty の型チェックを実行します。

```powershell
uv sync --locked
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check
uv run --locked -m unittest discover -s tests
```

書式を修正するには `uv run --locked ruff format` を実行します。チェック対象はこのリポジトリのコードです。

VS Code を使う場合は、`uv sync --locked` の後でリポジトリのルートを開き、推奨される Python・Ruff・ty 拡張機能をインストールします。Python ファイルは保存時に Ruff で整形され、ty が型をチェックします。別の Python が選択済みの場合は、`Python: Select Interpreter` で `.venv` を選択してください。

アプリの直接依存は [pyproject.toml](pyproject.toml)、TIFA の推論に必要な依存は [src/tifa-runtime/pyproject.toml](src/tifa-runtime/pyproject.toml) に記述します。依存関係を更新するときは `uv lock --upgrade` で再解決し、`uv sync --locked` で確認します。

## ライセンス

本プロジェクトは [GPL-3.0 License](https://www.gnu.org/licenses/gpl-3.0) のもとで公開されています。

## 連絡先

ご質問やご提案は、[info@lami.zip](mailto:info@lami.zip) までお気軽にご連絡ください。
