# MiniMax H3 Ref2VA 検証ツール（M1 Max 64GB）

MiniMax H3 Ref2VA を M1 Max 64GB で検証したときの、リクエスト作成・実行・計測のスクリプトと、参照用の画像・音声です。

- 対応するZennの記事:
  - [M1 Max 64GBのMacでMiniMax H3 Ref2VAを動かす：環境構築と最初の1本](https://zenn.dev/hiyori_akane/articles/mac-minimax-h3-ref2va-setup)
  - [M1 Max 64GBでMiniMax H3 Ref2VAの参照を12ファイルまで増やしてみた](https://zenn.dev/hiyori_akane/articles/mac-minimax-h3-ref2va-12-references)
  - [MiniMax H3 Ref2VAをM1 Max 64GBで比較：MLXとComfyUIの速度と品質](https://zenn.dev/hiyori_akane/articles/mac-minimax-h3-mlx-vs-comfyui)
- 元の配布: note で配布していたファイル（GitHub に移しました）
- ライセンス: スクリプトと、同梱の参照画像・音声（作者が自作したもの）は MIT License（`LICENSE`）です。モデルはこのリポジトリに含みません。

> 含めていないもの: `.venv/`、キャッシュ、macOS のメタデータ。README 内のユーザー名は `<ユーザー名>` に置き換えています。

---

# MiniMax H3 Ref2VA on M1 Max 64GB — 検証手順とコマンド全記録

**検証期間**: 2026-08-13 〜 2026-08-19
**ホスト**: MacBook Pro M1 Max / 64GB Unified Memory / macOS 26 (ビルド 26A5388g)
**High Power Mode**: 無効のまま実施（性能への影響は未定量）

結果レポートは `~/mmh3-logs/` にある。本書は**再現手順とコマンド**を記録したもの。

---

## 0. 先に読むべき「ハマりどころ」

この検証では、**エラーが出ないまま間違った条件で測定していた**ケースが2度あり、
どちらも結論の撤回に至った。同じ轍を踏まないよう最初に挙げる。

| # | 罠 | 症状 | 正解 |
|---|---|---|---|
| 1 | 動画参照のフレーム数 | 16枚渡しても無言で5枚(0.2秒)に切り詰められる | **17k+5**（5, 22, 39, 56...）で渡す。24fpsの連続フレーム |
| 2 | ComfyUIのAutogrow入力 | 入れ子辞書は**受理されるが参照が破棄される** | ドット区切り `ref_images.ref_image_0` |
| 3 | SDXLへのi2i解像度 | 608×352(0.21MP)を直接入れると抽象ノイズに破綻 | 1216×704(0.86MP)に上げて変換し戻す |
| 4 | fp8量子化モデル | `RuntimeError: Undefined type Float8_e4m3fn` | Apple Siliconではbf16を使う |
| 5 | Ref2VAパックのturbo LoRA | 「missing turbo_lora」で400 | FL2VAパックから `turbo_lora.safetensors` をコピー |
| 6 | メモリ計測 | `ps`/`footprint` はMLXのMetal常駐を捕捉しない(7.9MB表示) | APIの `bytes_resident` と `top` のPhysMemを使う |
| 7 | **turboを外すと画質が落ちる** | 手が溶ける・異物が出る。しかも1.8倍遅い | turbo LoRAは4step専用の蒸留重み。**外さない** |
| 8 | **高解像度・長尺でスワップ地獄** | ステップ時間が1つおきに6倍に振れ、終わらない | 64GBの天井は 0.2MP/56f/12ファイル。負荷を4倍以上上げない |

罠7・8の詳細と実測データは `~/mmh3-logs/LIMITS-and-turbo.md`。

### 罠1・2の検出方法（覚えておくと早い）

```bash
# 罠1: MLXのデバッグログでフレーム数を確認する
grep "reference video" ~/mmh3-logs/gateC-server-debug.log
#   → "5f, latent 2x22x38"  なら切り詰められている
#   → "56f, latent 17x22x38" なら正しい

# 罠2: 存在しないノードIDを指定してリンク解決の有無を判定する
#   拒否される = リンクとして解決されている（正しい形式）
#   受理される = 解決されていない（参照が捨てられる）
```

---

## 1. 環境構築

### 1.1 事前確認

```bash
sw_vers                                    # macOS 26系
sysctl -n machdep.cpu.brand_string         # Apple M1 Max
sysctl -n hw.memsize | awk '{print $1/1024/1024/1024" GB"}'
df -h ~                                    # 100GB以上の空き
sysctl vm.swapusage                        # 開始時スワップを記録
pmset -g batt                              # AC接続を確認
```

### 1.2 MLX側（mlx-serve）

```bash
brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve
brew trust ddalcu/mlx-serve                # サードパーティtapのため必須
brew install mlx-serve
mlx-serve --version                        # 26.8.2以降であること

# モデル取得（各38GB）
mlx-serve pull gabrielrocco/MiniMax-H3-Ref2VA-MLX-Serve-4bit
mlx-serve pull ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit

# 罠5: Ref2VAパックにturbo LoRAが同梱されていないのでコピーする
cp ~/.mlx-serve/models/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-4bit/turbo_lora.safetensors \
   ~/.mlx-serve/models/gabrielrocco/MiniMax-H3-Ref2VA-MLX-Serve-4bit/

du -sh ~/.mlx-serve/models/*/*/            # 実サイズを記録
```

### 1.3 作業用venv

```bash
mkdir -p ~/mmh3 ~/mmh3-logs
cd ~/mmh3 && uv venv .venv
uv pip install --python .venv/bin/python numpy pillow
```

### 1.4 ComfyUI側（隔離環境・比較アーム用）

MLX環境を壊さないよう完全に分離する。

```bash
mkdir -p ~/src/minimaxh3 && cd ~/src/minimaxh3
git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI && uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision torchaudio torchsde
uv pip install --python .venv/bin/python -r requirements.txt
```

モデル取得（**bf16を使う。罠4によりfp8はApple Siliconで動作しない**）:

```bash
cd ~/src/minimaxh3/ComfyUI/models
BASE=https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main

# 拡散モデル 各40.2GB（FL2VA=t2v/i2v用, Ref2VA=r2v用）
curl -sL -C - --retry 10 --retry-delay 5 --retry-all-errors \
  "$BASE/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors" \
  -o diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors
curl -sL -C - --retry 10 --retry-delay 5 --retry-all-errors \
  "$BASE/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors" \
  -o diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors

# テキストエンコーダ 15.7GB
curl -sL -C - --retry 10 --retry-delay 5 --retry-all-errors \
  "$BASE/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
  -o text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors

# VAEはMLX側からコピーで済む（同一ファイル）
cp ~/.mlx-serve/models/gabrielrocco/MiniMax-H3-Ref2VA-MLX-Serve-4bit/video_vae.safetensors \
   vae/minimax_h3_video_vae_fp16.safetensors
cp ~/.mlx-serve/models/gabrielrocco/MiniMax-H3-Ref2VA-MLX-Serve-4bit/audio_vae.safetensors \
   vae/minimax_h3_audio_vae_fp32.safetensors
```

**必ずサイズ検証すること**（回線が不安定で途中終了しても curl は exit 0 を返すことがある）:

```bash
stat -f%z diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors  # 40225724176
```

---

## 2. MLX側の検証

### 2.1 サーバ起動

```bash
mlx-serve --model ~/.mlx-serve/models/gabrielrocco/MiniMax-H3-Ref2VA-MLX-Serve-4bit \
  --serve --host 127.0.0.1 --port 11234 --log-level debug \
  > ~/mmh3-logs/gateC-server-debug.log 2>&1 &

curl -s http://127.0.0.1:11234/v1/models | jq   # capabilities に "video"
```

### 2.2 API仕様（公式ドキュメントに無いので strings で解明した）

```bash
strings $(which mlx-serve) | grep -iE "ref_images|ref_videos|ref_audios"
```

判明した仕様:

| 項目 | 内容 |
|---|---|
| エンドポイント | `POST /v1/video/generations`（起動バナーには非表示） |
| 参照フィールド | `ref_images`(base64 PNG/JPEG配列, 最大9) / `ref_videos`(`{"frames":[...]}`配列, 最大3) / `ref_audios`(base64 WAV配列, 最大3)、合計12まで |
| フレーム数 | `num_frames`（`frames`でも`length`でもない）、17k+5にスナップ |
| 解像度 | 32の倍数必須 |
| レスポンス | **フラットなJSON**（ネストなし）: `{frames, height, width, fps, format:"rgb8", data, audio_sample_rate, audio_channels, audio_format, audio_data}` |

**未知フィールドは400にならず無言で無視される**ため、フィールド名の探索は
デバッグログの `N vision` トークン数で確認する必要がある。

### 2.3 リクエスト生成と実行

```bash
cd ~/mmh3
# 参照構成を指定してリクエストJSONを組み立てる
.venv/bin/python build_req.py --images 3 --out /tmp/req.json
.venv/bin/python build_req.py --images 6 --videos 3 --audios 3 --out /tmp/req.json
.venv/bin/python build_req.py --audio-file a1_kyuukei.wav --out /tmp/req.json

# メモリ監視を並走させて実行
nohup zsh ~/mmh3/watch.sh LABEL > /dev/null 2>&1 &
START=$(date +%s)
curl -s -X POST http://127.0.0.1:11234/v1/video/generations \
  -H "Content-Type: application/json" --data-binary @/tmp/req.json \
  -o ~/mmh3-logs/out.json -w "HTTP:%{http_code}\n" --max-time 1800
echo "ELAPSED: $(( $(date +%s) - START ))s"

# レスポンスはmp4ではないので自前でmuxする
.venv/bin/python mux.py ~/mmh3-logs/out.json ~/mmh3-logs/out.mp4
```

### 2.4 動画参照を作る（罠1に注意）

```bash
# 24fpsで56フレーム連続 = 実時間2.33秒。17k+5に合致する
mkdir -p ~/mmh3/refs/video_live56
ffmpeg -y -i SOURCE.MOV \
  -vf "fps=24,scale=608:352:force_original_aspect_ratio=decrease,pad=608:352:(ow-iw)/2:(oh-ih)/2" \
  -frames:v 56 ~/mmh3/refs/video_live56/frame_%03d.png

# 動きの激しい区間を選びたい場合は事前にスキャンする（run_r8.sh 参照）
```

---

## 3. ComfyUI側の検証

### 3.1 起動

```bash
cd ~/src/minimaxh3/ComfyUI
.venv/bin/python main.py --listen 127.0.0.1 --port 8001 > ~/mmh3-logs/comfyui.log 2>&1 &
until curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/system_stats | grep -q 200; do sleep 3; done
```

MLXと同時稼働はメモリ的に厳しいので、片方を止めてから起動する:

```bash
pkill -f "mlx-serve --model"
```

### 3.2 参照素材の配置

```bash
IN=~/src/minimaxh3/ComfyUI/input
i=1; for n in ref1_front_bust ref2_3q_left ref3_3q_right ref4_profile \
              ref5_fullbody_front ref6_fullbody_3q ref7_face_closeup \
              ref8_back ref9_outfit_detail; do
  cp ~/mmh3/refs/$n.png $IN/cr_ref$i.png; i=$((i+1)); done
c=1; for f in ~/mmh3/refs/video_live56hi/frame_*.png; do
  cp "$f" $IN/cr_v56_$(printf %03d $c).png; c=$((c+1)); done
cp ~/mmh3/refs/audio/a1_kyuukei.wav $IN/cr_a1.wav
```

### 3.3 実行（罠2に注意）

```bash
cd ~/mmh3
.venv/bin/python comfy_r2v.py img1     # 画像1枚
.venv/bin/python comfy_r2v.py vid56    # 画像1+動画56f
.venv/bin/python comfy_r2v.py full12   # 12ファイル上限
zsh run_comfy_all.sh                   # 全8ケース（数時間かかる）
```

参照は**ドット区切りキー**で渡す（`comfy_r2v.py` に実装済み）:

```python
"ref_images.ref_image_0": ["100", 0],
"ref_videos.ref_video_0": ["200", 0],
"ref_audios.ref_audio_0": ["300", 0],
```

動画参照は `LoadImage` × N を `ImageBatch` で連結して作る（56フレームでノード126個）。

### 3.4 参照が本当に届いているかの確認

```bash
# 下限未満(4フレーム)を渡す。届いていればValueErrorになる（約2分で判明）
cd ~/mmh3 && .venv/bin/python -c "
import comfy_r2v as m
m.run(prefix='probe_4f', images=['cr_ref1.png'],
      video_dirs=[[f'cr_v5_{i:02d}.png' for i in (1,2,3,4)]])"
# 期待: ValueError: MiniMax H3 reference videos need at least 5 frames
```

---

## 4. 参照素材の作成（ComfyUI + SDXL）

Comfy Desktop（ポート8000）側を使う。H3用の隔離環境とは別。

```bash
cd "/Applications/ComfyUI.app/Contents/Resources"
/Users/<ユーザー名>/ComfyUI/.venv/bin/python3 -s ComfyUI/main.py \
  --base-directory ~/ComfyUI --user-directory ~/ComfyUI/user \
  --database-url sqlite:////Users/<ユーザー名>/ComfyUI/user/comfyui.db \
  --port 8000 --listen 127.0.0.1 \
  --force-fp32 --fp32-unet --fp32-vae --fp32-text-enc \
  --extra-model-paths-config "$HOME/Library/Application Support/Comfy Desktop/shared_model_paths.yaml" \
  > ~/mmh3-logs/comfyui-sdxl.log 2>&1 &
```

```bash
cd ~/mmh3/refs
../.venv/bin/python gen_refs.py            # 参照画像9枚（seed固定、カメラのみ変数）
../.venv/bin/python gen_refs_retry2.py     # 位置ベース強調で角度を出し直す

cd ~/mmh3
.venv/bin/python i2i_anime.py --calibrate  # denoise校正（罠3のため1216×704で実行）
.venv/bin/python i2i_anime.py --denoise 0.45
.venv/bin/python t2i_action.py --only 3    # アクション連番の生成
```

---

## 5. 解析

```bash
# フレーム抽出
mkdir -p /tmp/an && ffmpeg -y -i OUT.mp4 -vf "scale=152:88" /tmp/an/%03d.png

# 動き・背景情報量・ズームの定量化
cd ~/mmh3 && .venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
from PIL import Image
fr=[np.asarray(Image.open(f).convert("L"),dtype=np.float32)
    for f in sorted(Path("/tmp/an").glob("*.png"))]
d=[np.abs(fr[i+1]-fr[i]).mean() for i in range(len(fr)-1)]
bg=[]
for f in fr:
    s=np.hstack([f[:,:f.shape[1]//4], f[:,-f.shape[1]//4:]])
    gy,gx=np.gradient(s); bg.append(np.sqrt(gx**2+gy**2).mean())
print(f"動き {np.mean(d):.3f}  背景 {np.mean(bg):.3f}")
PY

# 出力が本当に違うかはMD5で確認する（"効いているつもり"を防ぐ最重要チェック）
ffmpeg -y -i OUT.mp4 -vf "select=eq(n\,20)" -vframes 1 -f image2pipe -vcodec png - 2>/dev/null | md5 -q
```

---

## 6. ファイル一覧

### スクリプト

| ファイル | 用途 |
|---|---|
| `mux.py` | MLXのレスポンスJSON（生フレーム+PCM）→ mp4 |
| `build_req.py` | 参照構成を指定してMLXリクエストJSONを組み立て |
| `watch.sh` | メモリ/スワップの監視（生成と並走させる） |
| `comfy_r2v.py` | ComfyUI r2vワークフローの実行（ドット区切りキー実装済み） |
| `run_comfy_all.sh` | ComfyUI全8ケースの連続実行 |
| `run_r5.sh` | 音声参照3種の連続実行 |
| `run_r8.sh` | 動画参照のドメイン比較（実写 vs アニメ変換） |
| `gateE_t2v.py` / `gateE_i2v.py` | ComfyUIのFL2VA（t2v/i2v）実行 |
| `i2i_anime.py` | 実写フレーム → アニメ調変換（1216×704で実行） |
| `t2i_action.py` | アクション連番のt2i生成 |
| `refs/gen_refs*.py` | 参照画像9枚の生成（retry版は角度改善の試行） |

### 参照素材

| ディレクトリ | 内容 |
|---|---|
| `refs/ref1〜9_*.png` | 参照画像9枚（正面/斜め/横/全身/顔/後ろ/衣装） |
| `refs/audio/` | 音声参照3種（PCM16 WAV） |
| `refs/video_live5/` | 実写5フレーム（**罠1により実質使用不可**） |
| `refs/video_live56/` | 実写56フレーム（冒頭2.33秒） |
| `refs/video_live56hi/` | 実写56フレーム（最も動きの激しい区間） |
| `refs/video_anime5/` | アニメ変換5フレーム |
| `refs/video_t2i5/` | t2i生成5フレーム |

---

## 7. 実測サマリ（詳細は `~/mmh3-logs/verification-report.md`）

608×352 / 56frames / seed 20260813 固定。

| 参照構成 | MLX (4bit turbo 4step) | ComfyUI (bf16 20step) | 倍率 |
|---|---:|---:|---:|
| 画像1 | 148秒 | 1208秒 | 8.2× |
| 画像3 | 180秒 | 1493秒 | 8.3× |
| 画像9 | 312秒 | 2882秒 | 9.2× |
| 画像1+動画56f | 375秒 | 3138秒 | 8.4× |
| 音声1のみ | 137秒 | 1157秒 | 8.4× |
| 12ファイル上限（動画56f） | 1657秒 | 9335秒 | 5.6× |
| **スワップ増分** | **0**（全ケース） | **+8〜10GB**（全ケース） | |
| **最小空きメモリ** | 62〜483MB | 14〜15MB | |

※ 12ファイル上限のMLX値は R-12（動画56f）。R-7（423秒）は動画が5フレームに
潰れており ComfyUI full12 と条件が違うため、速度比較には使えない。

- Ref2VAパック実サイズ 38GB / ロード後常駐 17.32GB
- 64GB機で参照12ファイルまでスワップ増分ゼロで完走する
- 動画参照は 5f→56f で出力の動きが増加（MLX 5.8倍 / ComfyUI 1.9倍）
- ただし**56フレームの動画参照は画像参照を上書きし、出力が参照動画そのものになる**

## 8. ライセンス

MiniMax H3 Community License。日本は適用地域内でローカル実行可。

- 年商2,000万ドル未満は商用可、超過時は書面許諾
- UI上の帰属表示義務あり
- **V.3: H3およびその出力を他のAIモデルの改善に使うことを全地域で禁止**（LoRA学習・蒸留は不可）
