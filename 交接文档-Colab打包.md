# Colab 翻唱 + 语音合成工作流 —— 打包交接文档

> 生成时间：2026-12-01
> 打包位置：`C:\Users\栖梦\Documents\deepseek-harness\default-workspace\colab-cover\`
> 压缩包：`C:\Users\栖梦\Documents\deepseek-harness\default-workspace\colab-cover.zip`

---

## 0. 这段是给接手 Agent 的定位

**用户想做的事**：把本地 Windows 上跑得通的「AI 翻唱 + TTS」流水线搬到 Google Colab（T4 16 GB），打包上传到 Google Drive，长期复用。

**本包已完成**：把本地的 Windows 专用脚本改写成 Linux 可跑的版本，按「一个任务一个 notebook」拆开，并加了从本地导出素材的工具。

**本包未完成**：
- 没有在真实 Colab 环境跑过（本机网络连不上 GitHub / HuggingFace 直连，也没法开 Colab）
- 没有实际上传 Drive
- 没有验证 RVC 在 Linux 上能加载 `dafeiyu.pth`（本机没有 Linux 环境）

**接手后第一步应该是**：在 Colab 里跑 `1_setup.ipynb`，看模型是否齐全、`qwen-tts` 与 `rvc` 能否 import。**跑不通大概率是 RVC 的 fairseq 依赖问题**（见第 7 节）。

---

## 1. 文件清单与职责

| 文件 | 行数/大小 | 职责 | 来源 |
|---|---:|---|---|
| `pipeline.py` | 376 行 / 14.2 KB | **总入口**。翻唱 S1→S6 + TTS 分支 | 改写自本地 `E:\AI-Song\sing\sing.py` |
| `lib/rvc_infer.py` | 189 行 / 7.8 KB | RVC 换声。惰性加载 + 音色缓存 | 改写自本地 `E:\AI-Song\rvc\ams_bridge_rvc.py` |
| `lib/tts_synth.py` | 275 行 / 9.5 KB | Qwen3-TTS。克隆 + 情绪 + 音色特征缓存 | **新写**（本地是 voxd HTTP 服务） |
| `lib/mix.py` | 2.3 KB | 混音入口（原样复制） | `E:\dsh-cover-pipeline\runtime\mix.py` |
| `lib/mix_master.py` | 23.2 KB | 混音母带链实现（原样复制） | 同上目录 |
| `lib/verify_mix.py` | 7.1 KB | S6 五项技术验收（原样复制） | 同上目录 |
| `lib/vocals_only.py` | 4.7 KB | 清唱母带（原样复制） | `E:\AI-Song\sing\vocals_only.py` |
| `export_for_colab.py` | 172 行 / 6.1 KB | **从本地 Windows 挑出可移植素材**，生成待上传目录 | **新写** |
| `1_setup.ipynb` | 6 cells | 挂 Drive、装依赖、查模型 | **新写** |
| `2_cover.ipynb` | 6 cells | 翻唱 | **新写** |
| `3_tts.ipynb` | 6 cells | TTS | **新写** |
| `README.md` | 4.8 KB | 给人看的快速说明 | **新写** |

**已完成语法验证**：4 个 `.py` 全部 `py_compile` 通过，3 个 `.ipynb` JSON 合法。

---

## 2. 架构：为什么拆成三个 notebook

```
用户点「全部运行」→ 超过 12 小时或空闲 90 分钟 → Colab 断开 → /content 全丢
```

所以按**任务边界**切分，每个都能在 5 分钟内跑完：

| Notebook | 阶段 | T4 实测预估 | 断连风险 |
|---|---|---:|---|
| `1_setup` | 挂载 + 装依赖 + 查模型 | 5 分钟（一次性）| 低 |
| `2_cover` | S1→S6 全流程 | 2~4 分钟/首 | 低 |
| `3_tts` | 单次合成（10~30 秒音频）| 10~30 秒 | 极低 |

**关键设计：模型从 Drive 软链接，中间产物放 `/content`（本地盘快）**

```python
# 2_cover.ipynb 里的做法
os.symlink(f'{BASE}/models', '/content/work/models')   # Drive → 本地软链
# 产物最后再 copy 回 Drive
```

⚠️ **Drive 的 IO 极慢（几十 MB/s 且不稳定）**，直接在 Drive 上跑 Python 会慢到无法接受。软链接能吃到本地盘速度。

---

## 3. 翻唱流水线（S1–S6）细节

### 3.1 与本地版的差异表

| 项目 | 本地（Windows, 8 GB）| Colab（Linux T4, 16 GB）| 改动原因 |
|---|---|---|---|
| 路径 | `E:\AI-Song\...` 硬编码 | `COVER_BASE` 环境变量 | Linux 无盘符 |
| 换声 Python | `runtime/python.exe` | `sys.executable` | Windows 编译版不能在 Linux 跑 |
| FFmpeg | `env/ffmpeg.exe` | `shutil.which('ffmpeg')` | 同上 |
| 精度 | 由 RVC 自选 | 强制 fp16 | **T4 是 Turing 7.5，不支持 bf16** |
| 注意力 | 由库自选 | 强制 `sdpa` | **T4 不支持 flash-attn（需 Ampere+）** |
| TTS 模型 | 0.6B | **1.7B** | 16 GB 显存吃得下，质量更好 |

### 3.2 六阶段与产物

| 阶段 | 做什么 | 输入 → 输出 | 工具 | 关键参数 |
|---|---|---|---|---|
| **S1** | 人声/伴奏分离 | 源曲 → `sep/mix/vocals.wav` + `instrumental.wav` | MSST `inference.py` | `--model_type mel_band_roformer` `--extract_instrumental` |
| **S2** | 主唱/和声分离 | vocals → `kara/vocals/{vocals,instrumental}.wav` | 同上，换 karaoke 配置 | `--config_path config_karaoke_frazer_becruily.yaml` |
| **S3** | 整曲移调 | 源曲 → `src_shift.wav` | pedalboard `PitchShift` | 仅 `abs(key % 12) > 0` 时做 |
| **S4** | 换声 | lead → `lead_conv.wav` | RVC `VC.vc_single` | `--pitch` `--f0 rmvpe` `--index-rate 0.75` `--protect 0.33` |
| **S5** | 混音母带 | inst+lead+harm → `master.wav` | `lib/mix.py` | `--profile standard` `--target -14` |
| **S6** | 技术验收 | master → `master.verify.json` | `lib/verify_mix.py` | 五项指标 |

### 3.3 S1 的一个必踩坑（已在代码里修好）

```python
# MSST 是按【目录】分离的（--input_folder），不是按文件
# 目录里同时有整首和片段时 → 两个都分离
# 而下游固定读 sep/song/vocals.wav → "只唱副歌"实际唱了整首
# 本地实测：副歌定位 62.8s，成品却是 258s
```

**修法（`pipeline.py` 的 `分离()` 函数）**：每次给一个干净的 `sep_in/` 目录，只放一个文件。

### 3.4 S5 的真实参数（和直觉不符，容易写错）

```bash
# ❌ 我最初以为是 --inst/--lead/--harm
# ✅ 实际是：
python lib/mix.py \
  --mix-dir <lib目录> \
  --out master.wav \
  --profile standard \
  --target -14 \
  --set inst=xxx.wav --set lead=xxx.wav --set harm=xxx.wav
```

**`mix.py` 的硬约束**：

```python
if set(tracks) != {'inst', 'lead', 'harm'}:
    p.error('exact inst/lead/harm inputs are required')
# 三轨必须齐全，少一路直接报错
# 而且必须：同 44.1kHz、非空、彼此长度差 < 30ms
```

**所以 `pipeline.py` 里加了 `造静音轨()`** —— 没有和声时造一条等长全零轨顶替。

---

## 4. TTS 部分（`lib/tts_synth.py`）

### 4.1 为什么要新写

本地是 `voxd`（FastAPI 服务，:8765）+ `qwen_tts` 库。**Colab 上没必要起服务**，直接调库更简单，也方便用大模型。

### 4.2 模型选型

| 模型 | 参数量 | fp16 显存 | 下载量（HF）| 推荐度 |
|---|---:|---:|---:|---|
| `Qwen3-TTS-12Hz-0.6B-Base` | 0.6B | ~2 GB | 780k | 本地在用 |
| **`Qwen3-TTS-12Hz-1.7B-Base`** | 1.7B | **~5 GB** | **3.45M** | ★ **Colab 用这个** |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | 1.7B | ~5 GB | 1.69M | 需要内置音色时用 |

**1.7B-Base 的下载量是 0.6B 的 4.4 倍**，说明它才是主力模型。

### 4.3 从本地移植过来的两个关键修复

**① 音色特征缓存（解决长文本中段换声）**

```python
# 问题：voxd 会把长文本按句切成多段，每段各调一次 generate_voice_clone
#      每次调用都重新从参考音频提音色 → 段间音色会有细微差异 → 拼起来"中间换人"
# 修法：用 create_voice_clone_prompt 提取一次并缓存，后面每段复用同一个 prompt
提示 = model.create_voice_clone_prompt(ref_audio=..., ref_text=..., x_vector_only_mode=False)
# 之后每段传 voice_clone_prompt=提示
```

**② 采样约束（压住累积漂移）**

```python
do_sample=True, temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.1
```

### 4.4 情绪通道

`--emotion` 只认这 12 个词（与本地 voxd 的 `TAG_INSTRUCT` 完全对齐）：

```
笑 开心 兴奋 温柔 小声 敷衍 不耐烦 认真 惊讶 叹气 难过 平静
```

白名单外的词会被**静默丢弃**（返回 `None`），所以脚本里先过滤再拼 instruct。

---

## 5. 素材清单（从本地导出）

`export_for_colab.py` 只挑**平台无关**的东西。跑一次 `--run` 会拷 2.99 GB 到 `colab-upload/`。

### 5.1 必需（2.99 GB）

| 目标路径 | 来源 | 大小 |
|---|---|---:|
| `models/MelBandRoformer_kim.ckpt` | `E:\AI-Song\01_人声分离_MSST-GUI\pretrain\` | 871 MB |
| `models/bs_roformer_karaoke_frazer_becruily.ckpt` | 同上 | 195 MB |
| `models/dafeiyu.pth` | `E:\AI-Song\rvc\runtime\assets\weights\` | 55 MB |
| `rvc/assets/pretrained_v2/` | `E:\AI-Song\rvc\runtime\assets\` | 1242 MB |
| `rvc/assets/rmvpe/` | 同上 | 518 MB |
| `rvc/assets/hubert/` | 同上 | 181 MB |
| `rvc/configs/` + `rvc/infer/` | 同上（只挑 `.py`）| 63 个文件，很小 |
| `msst/inference.py` + `msst/utils/` + `msst/configs/` | `E:\AI-Song\01_人声分离_MSST-GUI\` | 7 个 `.py` |

### 5.2 不用传的（Linux 上重装更快）

```
❌ 所有 runtime/python.exe、pythonw.exe
❌ 所有 *.dll、*.pyd
❌ 所有 env/ 目录（Windows venv）
❌ __pycache__
```

**理由**：这些是 Windows 编译产物，在 Linux 上完全无法使用，白占 Drive 空间。

### 5.3 可选（TTS）

| 目标路径 | 来源 | 大小 |
|---|---|---:|
| `voicepack/nene/01.wav` | `D:\surfcore\state\voice-packs\voice-local\voicepack\nene\` | 438 KB |
| `voicepack/nene/voice.json` | 同上 `voices/nene-qwen3/` | 0.4 KB |
| `models/Qwen3-TTS-12Hz-1.7B-Base/` | **建议在 Colab 里直接下**（3.4 GB）| — |

**为什么建议 Colab 里下**：从本地上传 3.4 GB 到 Drive 要很久，而 Colab 配 `HF_ENDPOINT=https://hf-mirror.com` 下载很快。

### 5.4 原始参考音（宁宁音色来源）

```
来源：HuggingFace 数据集 MomoyamaSawa/GPT-SoVITS_KusanagiNene
参考音：README.assets/tmpo1ftlmcz.wav（9.34 秒中文）
配套文字：大家好，我是宁宁。我中文还不是很熟练，但是希望大家能喜欢我的声音，喵喵喵！
数据集本体：MomoyamaSawa/Voice-KusanagiNene（3890 个 mp3 + 1743 条带文字稿）
本地路径：C:\Users\栖梦\Documents\deepseek-harness\default-workspace\_nene_samples\
```

⚠️ **`ref_text` 必须与参考音频逐字对应**，错了克隆效果会崩。

---

## 6. 目录结构（Drive 上应该长这样）

```
Drive/AI-Song/
├── models/
│   ├── MelBandRoformer_kim.ckpt
│   ├── bs_roformer_karaoke_frazer_becruily.ckpt
│   ├── dafeiyu.pth
│   └── Qwen3-TTS-12Hz-1.7B-Base/          ← 可选
├── rvc/
│   ├── configs/  infer/                   ← 纯 .py
│   ├── assets/weights/dafeiyu.pth
│   ├── assets/indices/                    ← .index（可选）
│   ├── assets/hubert/  rmvpe/  pretrained_v2/
│   └── .env                               ← 见 7.2
├── msst/
│   ├── inference.py
│   ├── utils/
│   └── configs/
├── lib/                                   ← 本包提供的脚本
├── voicepack/nene/                        ← TTS 参考音
├── in/                                    ← 用户丢原始歌
└── out/                                   ← 产物
```

---

## 7. 已知风险与未验证项（**接手重点看这里**）

### 7.1 🔴 RVC 在 Linux 上的 fairseq 依赖

**这是最大的不确定项。**

RVC 的 `infer/modules/vc/modules.py` 会 import `fairseq`（用于 HuBERT 特征提取）。而：

```
· fairseq 官方已停止维护，最后版本 0.12.2（2022）
· 不支持 Python 3.12（Colab 默认版本）
· 需要 numpy<2，与新版 librosa 冲突
```

`1_setup.ipynb` 里已经给出规避方案（`pip install "numpy<2"` + `faiss-cpu`），但**没在真实 Colab 验证过**。

**如果失败，备选方案**：

| 方案 | 做法 | 代价 |
|---|---|---|
| A | 降级到 Python 3.10（`!apt install python3.10` 或换 Colab 运行时）| 要重装整个环境 |
| B | 用 [rvc-python](https://github.com/daswer123/rvc-python) 替代手写 `rvc_infer.py` | 接口不同，要改 `pipeline.py` |
| C | 换声仍留本地，Colab 只跑分离 | 失去"全上云"的意义 |

### 7.2 🟡 RVC 的 `.env` 路径假设

`rvc_infer.py` 会读 `RVC_ROOT/.env`，里面写的是**相对路径**（`assets/weights` 等）。Linux 上必须保证：

```
rvc/.env 存在
rvc/assets/weights/  rvc/assets/indices/  rvc/assets/rmvpe/  都在
```

否则 `os.walk(os.getenv("index_root"))` 会拿到 `None`，报：

```
TypeError: expected str, bytes or os.PathLike object, not NoneType
```

**脚本里已加了兜底 `os.environ.setdefault(...)`，但建议显式准备 `.env`。**

### 7.3 🟡 `vc_single` 的返回格式

`rvc_infer.py` 假设返回 `(info, (sr, audio_int16))`：

```python
if isinstance(opt, tuple) and len(opt) == 2:
    sr, audio = opt
```

**版本不同可能返回 bytes（需 soundfile 读）或直接是文件路径。** 如果报「换声返回格式异常」，看 `modules.py` 第 146 行的实际 `return`。

### 7.4 🟡 副歌定位算法是新写的

`pipeline.py` 的 `副歌定位()` 是我按本地思路重写的（人声频段能量 × 平滑），**没有和本地 `qq_sing.py` 的 `find_chorus` 做数值对比**。

如果副歌找得不准，最稳的做法是手动指定 `--start`（但当前 `pipeline.py` 没有这个参数，需要加）。

### 7.5 🟡 MSST 的 `--model_type`

`pipeline.py` 里写的是 `mel_band_roformer`，但 MSST 的 `settings.py` 里 `--model_type` 默认是 `mdx23c`，合法值需要确认。

**验证方法**：

```bash
cd /content/work/msst && python inference.py --help | grep -A2 model_type
```

### 7.6 🔴 完全未验证的

- [ ] 真实 Colab 上跑通 S1
- [ ] 真实 Colab 上跑通 S4（换声）
- [ ] `qwen-tts` 1.7B 在 T4 上加载（显存是否够）
- [ ] Drive 软链接在 Colab 上的行为（Colab 允许 symlink，但要确认 Drive 挂载点权限）
- [ ] `mix.py` 在 Linux 上的 44.1kHz 断言
- [ ] 上传 2.99 GB 到 Drive 的实际耗时

---

## 8. 接手后建议的执行顺序

```
① 跑 1_setup.ipynb
   └─ 只做「挂载 + 装依赖 + 查模型」，先确认：
      · torch.cuda 可用，显存 15.x GB
      · qwen_tts 能 import
      · fairseq 能 import（这是 RVC 的前置）
   
② 如果 fairseq 装不上
   └─ 立刻决定走 7.1 的备选方案（A/B/C），不要硬啃

③ 跑 3_tts.ipynb（最简单）
   └─ TTS 不依赖 RVC，先验证这条路通
   └─ 用 0.6B 试（小，快），通了再换 1.7B

④ 跑 2_cover.ipynb 的「只分离」模式
   └─ python pipeline.py --song x.mp3 --out w1 --no-karaoke
   └─ 确认 S1 出 vocals.wav + instrumental.wav

⑤ 跑完整翻唱
   └─ python pipeline.py --song x.mp3 --model dafeiyu.pth --out w2 --chorus

⑥ 修 7.3 / 7.4 / 7.5 里发现的问题
```

---

## 9. 给接手 Agent 的注意事项

**用户偏好（从历史对话总结）**：

1. **不要问太多确认**。这个用户喜欢直接给结果，不喜欢被反复询问"要不要这样做"。
2. **报错要自己先查**。他会说「你先查一下」而不是「帮我查」。
3. **技术判断要诚实**。他说过「别硬编」，做不到就说做不到。
4. **文档要能自己看懂**。他会把文档直接丢给另一个 agent，不需要解释背景。

**技术约束**：

- 本地是 **Windows + RTX 4060 Laptop 8 GB + 15.6 GB 内存**
- Colab 是 **Linux + T4 16 GB**
- 两边的模型文件通用，**但 Python 环境、二进制依赖、路径都不通用**
- 用户有 **sing-box + v2rayN + xray** 三个代理，但**当前出口节点不通**（GitHub 连不上）

**代码位置**（如果接手 Agent 能访问本机）：

```
本地翻唱流水线：E:\AI-Song\sing\sing.py, qq_sing.py
本地 RVC 换声：E:\AI-Song\rvc\ams_bridge_rvc.py
本地混音链：E:\dsh-cover-pipeline\runtime\{mix,mix_master,verify_mix}.py
本地 TTS 服务：D:\surfcore\state\voice-packs\voice-local\voxd\
本地音色库：D:\surfcore\state\voice-packs\voice-local\{voices,voicepack}\
```

---

## 10. 快速验证命令（接手后可直接跑）

```bash
# 语法
python -m py_compile pipeline.py lib/*.py

# 看导出清单（不拷文件）
python export_for_colab.py

# 真拷（2.99 GB）
python export_for_colab.py --run --with-tts

# 在本机模拟跑（会因缺 Linux 依赖失败，但能看报错）
python pipeline.py --help
```

---

**文档结束。**
