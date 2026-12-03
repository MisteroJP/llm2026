# LLM講座 最終コンペティション 推論・学習コード

日本語 Wikipedia 約100万チャンク（`bumbuboon/llm-course-final-2026`）から根拠を検索し、短答式質問に対して回答文字列と根拠 `chunk_id` を JSON 形式で出力する RAG システムの推論・学習コード一式です。

- **最終提出モデル**: [`OkamotoJP/llm2-qwen35-mix-soup-80-20`](https://huggingface.co/OkamotoJP/llm2-qwen35-mix-soup-80-20)
- **ベースモデル**: `Qwen/Qwen3.5-0.8B`（revision `2fc06364715b967f1860aea9cf38778875588b17`）
- **実行環境**: Google Colab T4 GPU（ランタイム 2026.07、`torch==2.11.0`, `vllm==0.26.0`）

## リポジトリ構成

| ファイル | 種別 | 内容 |
|---|---|---|
| `rag_submit_final.ipynb` | 推論コード | 最終提出用エンドツーエンド推論ノートブック（4検索 RRF 150候補 + Ruri リランカー + 2-hop 記事名リンク `after_seed` + 未収録先頭チャンク補完 `lead_fix` + `mix_soup_80_20` + 例文なし形式制約プロンプト `v6_clean`） |
| `rag_sft_01_data_exp07.ipynb` | 学習データ構築 | 4検索＋`lead_fix` 検索分布に揃えた SFT データ構築（`auto-wiki-qa`・`JEMHopQA` 合成型・合成2ホップ `synth_compo`、Hop-2 優先ラベル化・和暦括弧正規化） |
| `rag_sft_02_train_exp07.ipynb` | モデル学習 | `Qwen/Qwen3.5-0.8B` からの 6モデル学習（LoRA base 2seed + LoRA ax 2seed + Full-FT base 2seed）および重み平均・vLLM 互換リパック（`mix_exp07` 構築） |
| `rag_sft_03_merge_soup_80_20.ipynb` | モデル統合 | 親モデル A（`mix2324x28`, 重み `0.80`）と親モデル B（`mix_exp07`, 重み `0.20`）の線形重み平均による最終モデル `mix_soup_80_20` の構築 |

## 公開モデル一覧（Hugging Face Hub）

すべての派生モデルおよび構成モデルは、公式ベースモデル `Qwen/Qwen3.5-0.8B` から追加学習・重み統合して公開しています。

| 役割 | Repo ID | Revision |
|---|---|---|
| **最終提出モデル（80:20 Soup）** | `OkamotoJP/llm2-qwen35-mix-soup-80-20` | `8729aa0ec55c236d2074450758bbd7e021209645`（※推論実行時 `0d16b0d330aaa05e11318859de815873fefc3a08` と重み同一） |
| 親モデル A（重み 0.80） | `OkamotoJP/llm2-qwen35-mix2324x28` | `c091d55878c23eb26aa1fe53ba5017be717dc171` |
| 親モデル B（重み 0.20・6モデル平均） | `OkamotoJP/llm2-qwen35-mix-exp07` | `e892435fa174ed9460764df6d6fccb5eca105ce9` |
| `mix_exp07` 構成モデル（LoRA base s42, 0.125） | `OkamotoJP/llm2-qwen35-exp07-lora-base-s42` | `ab6c3676a9d26c53157addaa859370d06cebf577` |
| `mix_exp07` 構成モデル（LoRA base s43, 0.125） | `OkamotoJP/llm2-qwen35-exp07-lora-base-s43` | `ec7f7e77a3b4cf146e4f6bf06993e181d022f8f3` |
| `mix_exp07` 構成モデル（LoRA ax s42, 0.125） | `OkamotoJP/llm2-qwen35-exp07-lora-ax-s42` | `6f5bc68e4df61c368f7fa268d2de05b0f70e4adb` |
| `mix_exp07` 構成モデル（LoRA ax s43, 0.125） | `OkamotoJP/llm2-qwen35-exp07-lora-ax-s43` | `dec9e0f61e7018e684be12cfed2d063228e77fc3` |
| `mix_exp07` 構成モデル（Full-FT base s42, 0.250） | `OkamotoJP/llm2-qwen35-exp07-full-base-s42` | `0c5025c2819c6500ebae5e68ff839465050ba348` |
| `mix_exp07` 構成モデル（Full-FT base s43, 0.250） | `OkamotoJP/llm2-qwen35-exp07-full-base-s43` | `34532c6f816d162829ab6e746fe99de5613d606d` |

## 再現手順

### 1. 推論の実行（`submission.json` 生成）
1. Google Colab で **T4 GPU / ランタイム 2026.07** を選択し、`rag_submit_final.ipynb` を開く。
2. Colab シークレットに Read 権限の Hugging Face トークンを `HF_READ_TOKEN` として設定する（`bumbuboon/llm-course-final-2026` の利用条件に事前同意が必要）。
3. `[step0.1 setup-install]` を実行後、**セッションを再起動**し、`[step1.1 config]` から `[step8.1 generation]` まで順番に実行する。

### 2. 学習・モデル統合の再現
1. `rag_sft_01_data_exp07.ipynb`（L4 / A100 推奨）で検索分布準拠 SFT データ（`base` 1,690件 / `ax` 2,576件）を構築する。
2. `rag_sft_02_train_exp07.ipynb`（L4 / A100 推奨）で 6モデル（LoRA 4本 + Full-FT 2本）を学習し、重み平均・vLLM 互換リパックを行う（`mix_exp07_vllm`）。
3. `rag_sft_03_merge_soup_80_20.ipynb`（CPU で実行可）で `mix2324x28`（0.80）と `mix_exp07`（0.20）を重み平均し、`mix_soup_80_20` を生成する。

## ルール準拠事項
- 使用モデルはコンペ規定の許可モデル（`Qwen/Qwen3.5-0.8B`、`cl-nagoya/ruri-v3-310m`、`BAAI/bge-m3`、`Qwen/Qwen3-Embedding-0.6B`、`cl-nagoya/ruri-v3-reranker-310m`）およびその派生モデルのみです。
- 外部 API・配布外コーパスは一切使用せず、プロンプトには例文を含めていません。
- 配布データセット（ゲート付きデータ）や評価用中間ファイルは本リポジトリに含めていません。
