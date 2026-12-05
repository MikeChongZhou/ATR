# 本地会议录音

这是一个以 Windows 为原有实现、正在增加 macOS 支持的本地托盘录音工具。Mac 版安装、构建、权限和当前限制见 [跨平台说明](CROSS_PLATFORM.md)。程序启动后默认显示英文界面，只显示托盘图标，右键图标可以打开菜单：

- 🔴 Start Recording / ◼ Stop Recording
- Text Window
- Offline Transcript
- System Settings
- Take a screenshot
- Auto Screenshot: On / Auto Screenshot: Off
- About
- Exit

## 多语言转写和翻译（1.0.14）

实时录音和 Offline Transcript 支持选择英文（en）、中文（zh）、西班牙语（es）、葡萄牙语（pt）及自动检测（auto）。西语、葡语和自动检测使用多语言 Whisper，默认 small；可在 System Settings 的对应语言页选择 medium、large-v3 或 base。它们共用同一模型目录，无需按语言重复下载。现有中英模型配置保持不变；中英专用 Zipformer / Paraformer 和当前 SenseVoice 不出现在这些新语言选项中。自动检测按音频分段判断语言，短片段或频繁切换语言仍可能识别错误。

实时 Recording & Text 和 Offline Transcript 的转写框下方均提供 Translation / 翻译区：选择目标语言，点击 Translate / 翻译，即可翻译上方全部文字；Offline 也可直接粘贴文字。实时录音期间可以点击翻译，处理点击时已有文字；也可勾选 Auto translate / 自动翻译，后台按顺序翻译新增转录并追加译文，原文持续更新。跟随音频分段出结果，延迟取决于分段长度和模型速度。切换目标语言会重新翻译全文；取消会关闭自动翻译；新录音会清空上一场译文。支持英文、简体中文、西班牙语和葡萄牙语。翻译复用 System Settings > Summary 中配置的模型与 API；默认本地运行，若用户配置远程 API，原文会发送给该 API。无需单独下载翻译模型。长文本逐段处理，不走纪要压缩；输出超限会报错。可保存译文；取消会在当前模型请求完成后停止，已完成内容保留。

实时窗口可选择翻译方式：
- **Independent model / 独立模型**：复用 Summary 中的 Qwen 服务，支持四种目标语言，翻译转录文字。
- **Reuse Whisper / 复用转录模型**：仅适用于多语言 Whisper small / medium / large-v3 等；目标语言固定英文。开启 Auto translate 后，对后续送入的音频分段，先转录再由同一已加载实例执行语音翻译，不加载 Qwen。已有文字不能通过此模式补译；可切回独立模型翻译全文。共享模型仍增加推理时间，可能延后转录出字。英文模型页现在也可选择多语言 Whisper；默认英文 .en 模型保持不变。Zipformer / Paraformer / 当前 SenseVoice、Whisper .en / distil / turbo 不支持此模式。切换方式或关闭自动翻译后，旧任务译文会被丢弃。选择的翻译方式会保存；每次启动自动翻译默认关闭。

现有 Qwen3 4B 可用于翻译，但本地短句试译曾出现葡语星期和截止时间误译；人名、日期、数字及重要内容应核对。0.6B / 0.8B 等小模型的翻译质量尚未验证。专用 TranslateGemma 4B 是后续评测候选，当前未内置。

## 功能

- 点击 🔴 Start Recording 开始录音；录音后同一菜单项变为 ◼ Stop Recording，再点击即可停止录音。
- 不再提供单独的 Stop Recording 菜单项；点击托盘图标本身也不会开始或停止录音。
- 录音采样率为 48000 Hz，单声道，输出格式为 MP3。
- 扬声器默认录制 Windows 默认扬声器的本地回放声音。
- 麦克风会先检测是否有其他 app 正在使用默认麦克风；只有检测到其他 app 正在使用麦克风时，本程序才会打开麦克风录音。
- 麦克风音频会和扬声器音频做轻量相关性比较；如果麦克风音频高度类似扬声器漏音，就不会混入 MP3，也不会标为 `Me`。
- 通过漏音过滤的麦克风音频会混入 MP3，并在实时转录中标为 `Me`；扬声器音频在实时转录中标为 `Others`。
- 点击 ◼ Stop Recording 或 Exit 会停止录音线程并关闭本程序打开的麦克风录音。
- 录音时底层每 0.05 秒读取一次声卡音频，内部拼成 0.5 秒音频块再送给 MP3 编码和实时转写。
- 录音采集线程会尽量提高优先级；实时转写、会议纪要和自动截屏线程会降低优先级，减少对录音采集的影响。
- 录音开始时会在程序或 exe 同级目录的 `output` 目录下创建 `.mp3.partial` 和 `.txt.partial` 文件。
- 录音期间 MP3 会边录边编码，但按当前语言的 slice 周期批量写入 `.mp3.partial`；例如 slice 为 15 秒时，大约每 15 秒写一次。
- 实时转写文本也按当前语言的 slice 周期刷新 `.txt.partial`；停止录音和写入会议纪要时会强制写入最新文本。
- 录音期间不再生成临时 WAV 或 speaker WAV 文件。
- 点击 ◼ Stop Recording 后会停止录音和转写，把 `.partial` 文件改名为正式 `.mp3` 和 `.txt` 文件，并弹出保存路径通知；不再弹出保存位置选择框。
- MP3 和文本文件默认使用开始录音时的年月日时分作为文件名，例如 `20260912_1056.mp3` 和 `20260912_1056.txt`。
- 点击 Text Window 会打开实时转写窗口；没有录音时窗口内容为空。
- 文本窗口底部提供复制按钮，可以把窗口里的文本复制到剪贴板。
- 点击 Offline Transcript 打开离线转写窗口。该窗口可以导入音频文件，选择 English / Chinese、切片时长、重叠时长、beam size、Whisper engine、VAD、`condition_on_previous_text`、最低音量阈值、中文简繁转换、是否播放每个转写片段、是否记录每段转写耗时和初始提示词，然后点击 Start 开始离线转写。
- 离线转写窗口提供 Audio 按钮行：Import、Play、Pause、Stop、-15s、+15s；Transcript 按钮行：Start、Pause、Stop、Save As、Generate Minutes。
- 离线转写会分别显示音频播放进度条和转写进度条，并显示已处理时长、开始时间、完成时间和总用时；Generate Minutes 会对当前离线转写文本生成会议纪要并追加到文本窗口；Save As 会把已经完成转写进度对应的音频片段和当前转写文本一起保存，默认文件名使用 `YYYYMMDD_HHMM`；窗口关闭时会停止离线播放和离线转写子进程。
- 勾选 Offline Transcript 的 `Log chunk timing` 后，每个转写片段完成时会在文本窗口和 `local_meeting_recorder.log` 中记录音频时间段、Whisper 耗时、RTF 和实时积压估算，便于判断当前参数是否会越转越慢。
- 离线转写和实时录音互斥：实时录音中不能启动离线转写；离线转写正在运行时不能开始实时录音。
- 离线转写复用实时转写的 Whisper 子进程和切片处理方式，便于用离线文件测试实时转写参数。
- 点击 System Settings 可以调整实时转写参数和自动截屏间隔，包括转写采样率、Whisper device / compute type / CPU threads / workers、VAD、VAD 静音时长、最低 RMS、实时转写输入队列大小、音频采集块、录音读取间隔、录音内部拼块、Auto Screenshot 间隔秒数，以及 English / Chinese 各自的模型预设、模型名、模型目录、语言、切片长度、重叠时长、beam size、`condition_on_previous_text`、基础 prompt 和简繁转换设置。选择模型预设时，如果本地模型目录不存在，可以直接下载并显示进度。
- 点击 Start Recording 后会先选择本次转录语言、是否开启 Auto Screenshot，并可以输入本次辅助识别 prompt；该 prompt 会按语言保存，下次开始实时转录时自动带出，用户可以修改或继续沿用。
- 实时转写使用 `faster-whisper`：English 使用英文蒸馏模型 `distil-small.en`，每 5 秒处理一次，实时 `beam_size` 为 5，`condition_on_previous_text=True`；中文使用多语言模型 `small` 并固定 `language="zh"`，每 10 秒处理一次，实时 `beam_size` 为 5，`condition_on_previous_text=True`，并加入简体中文和中文标点提示词；后台复核转写当前暂时关闭。
- 中文模式会在转写结果返回后尝试使用 OpenCC 做繁体转简体；如果尚未安装 `opencc-python-reimplemented`，程序仍可运行，但不会强制繁转简。
- 会议纪要使用 System Settings 的 Summary 页配置的本地 LLM；如果本地 LLM 未启用、不可用或超时，程序不会再生成低质量规则版会议纪要。录音停止并保存 MP3/TXT 后，会议纪要会进入后台任务，不会阻塞 Stop Recording 和保存通知。
- 开始录音时会在程序或 exe 同级目录下创建一次 `screen\YYYYMMDD_HHMM\` 目录，同一次录音期间的手动和自动截图都保存到这个目录，截图文件名为 `YYYYMMDD_HHMMSS.jpg`。
- 没有录音时，手动 Take a screenshot 会按当前年月日时分创建一个截图目录并保存截图。
- 点击 Auto Screenshot: Off 会开启自动截屏，菜单文字变为 Auto Screenshot: On；开启后会立即截屏一次，之后每 30 秒截屏一次，不再缩小图片或比对画面变化；再次点击会关闭自动截屏。
- 点击 Stop Recording 时 Auto Screenshot 也会自动停止。
- 程序不再自动判断会议是否结束；录音结束由用户点击 ◼ Stop Recording、Exit，或 Windows 睡眠/关机通知触发。
- Windows 进入睡眠、待机或关机前，如果程序收到系统通知，会尽快停止录音和转写，把当前 partial 文件收成正式 MP3 和文本文件并保存到 `output` 目录。
- About 窗口说明本软件为开源软件，遵循自由使用原则，显示当前版本号，并提供 English / 中文 界面切换。

注意：录音和文本会持续写入 `.partial` 文件。正常停止、Exit、系统睡眠/关机通知都会把 partial 文件改名为正式文件；如果程序崩溃、被任务管理器强制结束或电脑直接断电，`output` 目录里仍可能保留 `.partial` 文件，可作为抢救数据使用。

如果 Stop Recording 没有正常恢复到 Start Recording，程序会把 Stop 流程的每一步写入程序或 exe 同级目录的 `local_meeting_recorder.log`，包括各线程 join 耗时、转写子进程关闭、partial 文件改名和状态恢复。

## 安装和运行

建议使用 Python 3.10 或更高版本。

```powershell
python -m pip install -r requirements.txt
python main.py
```

如果希望隐藏命令行窗口，可以双击 `run.bat`。

## 生成 exe

```powershell
.\build_exe.ps1
```

生成的程序位于：

```text
dist\LocalMeetingRecorder\LocalMeetingRecorder.exe
```

## Whisper 模型

第一次运行实时转写时，模型可能需要下载，耗时取决于网络和电脑性能。也可以在 System Settings 的 English / Chinese 页选择 `Model preset`；选择预设后，如果本地模型不存在，程序会下载到程序或 exe 同级目录的 `models` 目录，并显示下载进度。

也可以手动下载模型到项目目录：

```powershell
python -m pip install -U "huggingface_hub[cli]"
hf download Systran/faster-distil-whisper-small.en --local-dir .\models\faster-distil-whisper-small.en
hf download Systran/faster-whisper-small --local-dir .\models\faster-whisper-small
```

English 默认预设为 `Systran/faster-distil-whisper-small.en`，本地目录为 `models\faster-distil-whisper-small.en`；也可以选择 English small、medium、base，或手工配置自定义模型名和目录。

中文默认预设为 `Systran/faster-whisper-small`，本地目录为 `models\faster-whisper-small`；也可以选择 multilingual medium、large-v3、base，或手工配置自定义模型名和目录。

## 会议结束提醒

System Settings → Common 可开启或关闭 `Meeting end reminder`，并设置持续无人声时长（默认 180 秒）、其他软件释放麦克风且无人声的时长（默认 60 秒），以及选择继续后的提醒间隔（默认 600 秒，时长最小 30 秒）。独立 VAD 检测线程不依赖转录结果；音频缺失不会当作无人声。纯收听会议不会仅因为没有麦克风占用而触发提醒。

疑似会议结束时提供“停止并保存”“继续录制”“10 分钟后再提醒”。关闭提示等同继续，不会自动停止录音。设置在下一次开始录音时生效。

## 本地 LLM 会议纪要

双击系统托盘图标可打开主界面，标签依次为 Recording & Text、Summary Queue、Offline Transcript、System Settings、Screenshot、About。关闭主界面后程序仍在托盘运行，退出请使用托盘菜单的 Exit。

Summary Queue 显示所有已入队会议的状态和进度，托盘菜单显示待总结数量，点击可直接打开队列。等待资源且尚未开始的任务为 0%；进度按完成的转录分段和最终合并计算，只有纪要成功写入文本文件才显示 100% 并减少待总结数量。单个分段生成过程中百分比保持不变，不按耗时估算。失败任务保留在队列中，可点击 Retry，且不会阻塞后续会议。

队列按最新任务在上排列。一屏容量根据队列窗口高度和记录高度计算；新增任务将超出一屏时，移除最早的两条已完成或无语音跳过的记录（不足两条则移除已有的合格记录）。只清理队列历史，不删除录音、转录或纪要文件，不清理等待、转录中、运行中或失败的任务。窗口尚未显示时暂按每屏五条处理。

停止实时录音后，会议会立即显示为“等待转录完成，0%”，计入待总结数量；后台转录和最终文本保存完成后，同一条任务才会进入资源等待和总结流程。没有识别到文字时显示无需总结，不再计入待总结数量。若退出程序中断了转录，重启后会提示重新导入录音进行离线转录，不会自动总结不完整文本。

队列和已完成分段保存在 `output/summary_queue.json`，重新启动程序后会恢复未完成任务。离线转录的 Generate Minutes 也进入同一队列，文本和最终纪要保存在 `output` 中；转录模型仍在工作时，纪要保持等待。

最终会议纪要使用本机 OpenAI-compatible API。默认配置为托管 llama.cpp，并使用 `lmstudio-community/Qwen3-1.7B-GGUF:Q4_K_M`。录音和转写保存完成后，程序会在后台启动或复用 llama server 生成会议纪要，并写回同一个 txt 文件。

长转写文本会自动分段总结：程序先按 `Chunk chars` 把 transcript 切成多个 chunk，逐段生成 chunk summary，然后再把 chunk summaries 合并成最终会议纪要。`Final merge max chars` 控制最后合并阶段最多送入多少字符，`Max output tokens` 控制每次 LLM 调用的最大输出长度。

如果使用 `-c 4096 -np 1` 启动 llama.cpp，建议把 `Chunk chars` 设置在 `5000-7000` 之间；如果使用 `-c 8192`，可以适当提高到 `9000-12000`。

托管模式会根据 Summary 设置自动启动 llama。Summary 页可以选择 LLM model preset；如果选择的模型本地尚未下载，可以点击 `Download LLM model` 下载到程序或 exe 同级目录的 `models\llm` 目录。下载完成后程序优先用本地 GGUF 文件启动；如果没有本地文件，则用 `llama -hf` 按模型引用启动。

`Managed llama server (auto setup)` 默认开启。需要生成纪要时，如果程序目录和 PATH 中都没有 llama 服务，会自动从 llama.cpp 官方 GitHub 发布下载适合 Windows 架构的 CPU 运行包，校验官方 SHA256 后安装到 exe 同级的 `llm` 目录。下载、校验和加载状态显示在 Summary Queue 中；下载失败可点击 Retry 重试。模型仍通过 `Download LLM model` 单独选择和下载。显式配置的服务程序或模型路径失效时会显示具体路径错误；清空服务程序路径可恢复自动安装。服务输出保存在 exe 同级的 `llama_server.log`，服务提前退出与启动超时会显示不同的诊断信息。

```text
Managed llama server: on
llama executable: 留空时自动查找 .\llm\llama.exe、.\llm\llama-server.exe 或 PATH 里的 llama
llama model ref: lmstudio-community/Qwen3-1.7B-GGUF:Q4_K_M
llama local model path: 下载完成后自动填写；为空时使用 llama model ref
llama context: 4096
llama slots: 1
```

如果开始新的录音、检测到其他 app 正在使用麦克风，或者 CPU/内存超过 Summary 页的暂停阈值，程序会停止托管的 llama 进程并暂停会议纪要；等电脑空闲后再恢复。

如果希望手动运行 llama.cpp，可以关闭 `Managed llama server`，然后启动：

```powershell
winget install llama.cpp
llama serve -hf lmstudio-community/Qwen3-1.7B-GGUF:Q4_K_M --host 127.0.0.1 --port 8080 -c 4096 -np 1
```

对应设置：

```text
OpenAI-compatible URL: http://127.0.0.1:8080/v1/chat/completions
Model: lmstudio-community/Qwen3-1.7B-GGUF:Q4_K_M
```

如果使用 Ollama：

```powershell
ollama run hf.co/lmstudio-community/Qwen3-1.7B-GGUF:Q4_K_M
```

对应设置：

```text
OpenAI-compatible URL: http://127.0.0.1:11434/v1/chat/completions
Model: hf.co/lmstudio-community/Qwen3-1.7B-GGUF:Q4_K_M
```


## 1.0.12 additions

- Meeting name and app are detected before recording and can be edited. Saved
  audio, text and screenshot folders include the meeting name. Detection is best
  effort; select the right window if several meeting apps are open.
- First launch offers to open model settings without downloading (updated in
  1.0.13). Model downloads/preparation are started explicitly by the user.
- System Settings → English / Chinese model presets now include Zipformer small
  bilingual, SenseVoice Small INT8, and streaming Paraformer bilingual INT8.
  Select a preset, download it, then save settings. The selected language's model
  is used for both recording and Offline Transcript. These three CPU backends
  process audio windows; Whisper-only decoding controls do not apply to them.

See [CROSS_PLATFORM.md](CROSS_PLATFORM.md) for limitations and validation.


## 1.0.13 model settings update

- Summary presets add Qwen3.5 0.8B Q4_0; Qwen3 0.6B Q8_0 remains available.
- The first launch asks whether to inspect model settings. Yes opens System
  Settings → Summary; No continues normally. Neither answer downloads a model.
  This one-time answer is remembered independently of model settings.
- New English/Chinese recording and offline transcription defaults use 30-second
  slices with 2-second overlap. Previously saved custom values are preserved;
  Defaults restores the new values.


## 1.0.14 multilingual transcription and translation

- Recording and Offline add Spanish, Portuguese and automatic detection with multilingual Whisper presets. Existing model selections are preserved.
- Offline and Recording & Text gain translation panels with target language, cancellation and text export, using the configured Summary model.
- Live automatic translation processes new transcript text in order. Alternatively, reuse the already loaded multilingual Whisper instance for English speech translation of subsequent audio chunks. Unsupported ASR engines and English-only models are rejected.
- Switching translation backend or target discards stale results; translation failure preserves original transcription.
- Validation: 87 tests passed locally; an existing Chinese recording verified that one Whisper instance produces both the original and English translation. Translation quality is not scored.
