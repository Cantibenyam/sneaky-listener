# Local Meeting Notes

Local Russian transcription and draft Obsidian notes on Windows. Record a microphone or computer output (Zoom/Google Meet), or process an existing audio/text file. No cloud inference or account required.

## Requirements

- Windows x64, Python 3.10 x64 (`py -3.10`), Microsoft Visual C++ runtime.
- NVIDIA GPU and compatible driver for GPU ASR; tested on an RTX 4070 Laptop with 8 GB VRAM and 32 GB RAM. Other hardware is not validated.
- Several GB of downloads and additional disk space for models, environments and recordings.

## Setup and launch

From the repository folder in PowerShell:

```powershell
.\setup.cmd --small-only   # Base environment, Qwen and Whisper small
.\setup-gigaam.cmd        # Separate GigaAM CUDA environment and model
.\notes.cmd               # Interactive Russian menu
```

Setup explicitly downloads pinned artifacts; normal inference uses local files. Optional: `setup-gpu.cmd` installs full Whisper large-v3 GPU. `setup-gigaam.cmd --check` checks installed GigaAM assets without downloads or inference.

Menu: **1** microphone, **2** audio file, **3** UTF-8 text, **4** input devices, **5** computer audio, **6** output devices. Choose the output actually carrying your meeting audio. ASR profiles: **3/Enter** GigaAM-v4 RNN-T CUDA (trial default), **1** Whisper large-v3 CUDA, **2** Whisper small CPU. GPU errors do not silently fall back to CPU.

After confirming, wait for **ЗАПИСЬ**. Press **Ctrl+C once** to stop, finish transcription and generate notes; wait for **Готово**. A second Ctrl+C cancels processing. Closing the terminal does not guarantee finalization.

```powershell
.\notes.cmd audio "C:\Recordings\meeting.wav" --asr-profile gigaam-v4-gpu
.\notes.cmd text "examples\обсуждение.txt" --device cpu
.\notes.cmd --help
```

## Output and privacy

Open `Vault` as an existing vault in Obsidian; it is created locally as needed. Each session gets a new folder under `Vault/Разговоры/`, with the transcript, linked draft notes and metadata. Live capture also preserves a recovery WAV and incremental transcript. Failed/cancelled sessions retain an incomplete marker rather than finished notes.

**Get recording consent.** Computer-audio mode captures all sound on the selected output, including notifications; it does not mix in your microphone unless that sound is already routed to the output. Data is not encrypted at rest. Preserve original file inputs separately. No OS-level native-network audit is claimed.

## Limitations

- GigaAM keeps native streaming context and flushes the final word; timestamps are approximate. Whisper live profiles use independent chunks. No speaker identification.
- Recognition accuracy is experimental, not established by a GPU smoke test. Verify important words against the audio.
- Notes use Qwen2.5-1.5B **on CPU** after ASR exits. Summaries can omit context or invent claims; citations are not proof of fidelity. Long conversations receive per-part drafts, not a guaranteed global synthesis.
- Hardware capture, manual Windows Ctrl+C, sustained meetings and representative speech quality need validation on your setup. Recording is bounded by duration, queue and disk limits, not a real-time guarantee.

## Development

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use synthetic inputs/mocks, not real capture. Git excludes Vault contents, audio, models, environments, caches and local evidence. Locks pin upstream versions, URLs and SHA256s. One reviewed BSD-licensed pure-Python ANTLR wheel is included because it has no upstream wheel; all other dependencies download during setup. Dependency notices are in `licenses/`; model/runtime terms, including NVIDIA's proprietary terms, still apply.
