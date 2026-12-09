"""Native zero-driver macOS live audio capture via CoreAudio Process Tap (macOS 14.2+).

Captures audio directly from the running FL Studio (`OsxFL`) process in isolation
(no BlackHole, no virtual audio driver, no system notification bleed!) or global
macOS system audio when FL Studio is not running.

Compiles a tiny cached Objective-C helper binary on first use with `/usr/bin/clang`
against `CoreAudio.framework`, `AudioToolbox.framework`, and `Foundation.framework`,
respecting `FLMCP_CACHE_DIR` / `T9_ROOT` caches.
"""

from __future__ import annotations

import hashlib
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Minimal ARC Objective-C CoreAudio Process Tap CLI helper.
# Usage: flmcp_coreaudio_tap <seconds> <output_wav> [pid]
#   pid > 0  -> isolated stereo mixdown of that process (e.g. OsxFL)
#   pid == 0 -> stereo global system audio tap
_TAP_OBJC_SOURCE = r"""
#import <Foundation/Foundation.h>
#import <CoreAudio/CoreAudio.h>
#import <CoreAudio/AudioHardwareTapping.h>
#import <CoreAudio/CATapDescription.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <stdatomic.h>

typedef struct {
    FILE *fp;
    uint32_t channels;
    uint32_t sample_rate;
    uint64_t max_frames;
    _Atomic uint64_t written_frames;
    _Atomic int done;
    _Atomic int non_zero;
} TapState;

static OSStatus tap_io_proc(
    AudioObjectID inDevice,
    const AudioTimeStamp *inNow,
    const AudioBufferList *inInputData,
    const AudioTimeStamp *inInputTime,
    AudioBufferList *outOutputData,
    const AudioTimeStamp *inOutputTime,
    void *inClientData
) {
    (void)inDevice; (void)inNow; (void)inInputTime; (void)outOutputData; (void)inOutputTime;
    TapState *st = (TapState *)inClientData;
    if (!st || atomic_load(&st->done) || !inInputData || inInputData->mNumberBuffers == 0) {
        return noErr;
    }

    uint64_t cur = atomic_load(&st->written_frames);
    if (cur >= st->max_frames) {
        atomic_store(&st->done, 1);
        return noErr;
    }

    const AudioBuffer *buf0 = &inInputData->mBuffers[0];
    if (!buf0->mData || buf0->mDataByteSize == 0) {
        return noErr;
    }

    uint32_t nbufs = inInputData->mNumberBuffers;
    uint32_t ch = st->channels;
    if (nbufs == 1 && buf0->mNumberChannels >= ch) {
        uint32_t src_ch = buf0->mNumberChannels;
        uint32_t frames = buf0->mDataByteSize / (sizeof(float) * src_ch);
        if (frames == 0) return noErr;
        if (cur + frames > st->max_frames) frames = (uint32_t)(st->max_frames - cur);
        const float *src = (const float *)buf0->mData;
        if (src_ch == ch) {
            for (uint32_t i = 0; i < frames * ch; i++) {
                if (src[i] != 0.0f) { atomic_store(&st->non_zero, 1); break; }
            }
            fwrite(src, sizeof(float) * ch, frames, st->fp);
        } else {
            float frame[2];
            for (uint32_t f = 0; f < frames; f++) {
                frame[0] = src[f * src_ch];
                frame[1] = (ch > 1 && src_ch > 1) ? src[f * src_ch + 1] : frame[0];
                if (frame[0] != 0.0f || (ch > 1 && frame[1] != 0.0f)) atomic_store(&st->non_zero, 1);
                fwrite(frame, sizeof(float), ch, st->fp);
            }
        }
        atomic_fetch_add(&st->written_frames, frames);
    } else if (nbufs >= 2) {
        // Non-interleaved float buffers (one buffer per channel).
        uint32_t frames = buf0->mDataByteSize / sizeof(float);
        if (frames == 0) return noErr;
        if (cur + frames > st->max_frames) frames = (uint32_t)(st->max_frames - cur);
        const float *left = (const float *)inInputData->mBuffers[0].mData;
        const float *right = (const float *)inInputData->mBuffers[1].mData;
        float pair[2];
        for (uint32_t f = 0; f < frames; f++) {
            pair[0] = left ? left[f] : 0.0f;
            pair[1] = right ? right[f] : pair[0];
            if (pair[0] != 0.0f || pair[1] != 0.0f) atomic_store(&st->non_zero, 1);
            fwrite(pair, sizeof(float), 2, st->fp);
        }
        atomic_fetch_add(&st->written_frames, frames);
    }

    if (atomic_load(&st->written_frames) >= st->max_frames) {
        atomic_store(&st->done, 1);
    }
    return noErr;
}

static void write_wav_header(FILE *fp, uint32_t sr, uint32_t ch, uint32_t frames) {
    uint32_t block_align = ch * 4;
    uint32_t byte_rate = sr * block_align;
    uint32_t data_size = frames * block_align;
    uint32_t riff_size = 4 + 24 + 12 + 8 + data_size;
    uint16_t fmt_tag = 3; // WAVE_FORMAT_IEEE_FLOAT
    uint16_t bits = 32;
    uint32_t fmt_size = 16;
    uint32_t fact_size = 4;

    fseek(fp, 0, SEEK_SET);
    fwrite("RIFF", 1, 4, fp); fwrite(&riff_size, 4, 1, fp); fwrite("WAVE", 1, 4, fp);
    fwrite("fmt ", 1, 4, fp); fwrite(&fmt_size, 4, 1, fp);
    fwrite(&fmt_tag, 2, 1, fp); fwrite(&ch, 2, 1, fp);
    fwrite(&sr, 4, 1, fp); fwrite(&byte_rate, 4, 1, fp);
    fwrite(&block_align, 2, 1, fp); fwrite(&bits, 2, 1, fp);
    fwrite("fact", 1, 4, fp); fwrite(&fact_size, 4, 1, fp); fwrite(&frames, 4, 1, fp);
    fwrite("data", 1, 4, fp); fwrite(&data_size, 4, 1, fp);
}

static AudioObjectID find_process_object(pid_t pid) {
    AudioObjectID obj = kAudioObjectUnknown;
    UInt32 size = sizeof(obj);
    AudioObjectPropertyAddress addr = {
        kAudioHardwarePropertyTranslatePIDToProcessObject,
        kAudioObjectPropertyScopeGlobal,
        kAudioObjectPropertyElementMain
    };
    OSStatus err = AudioObjectGetPropertyData(
        kAudioObjectSystemObject, &addr, sizeof(pid), &pid, &size, &obj
    );
    return (err == noErr) ? obj : kAudioObjectUnknown;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <seconds> <output_wav> [pid]\n", argv[0]);
            return 2;
        }
        double seconds = atof(argv[1]);
        const char *out_path = argv[2];
        pid_t target_pid = (argc >= 4) ? (pid_t)atoi(argv[3]) : 0;
        if (seconds < 0.2 || seconds > 60.0) {
            fprintf(stderr, "Invalid duration: %f\n", seconds);
            return 2;
        }

        CATapDescription *desc = nil;
        int isolated = 0;
        if (target_pid > 0) {
            AudioObjectID procObj = find_process_object(target_pid);
            if (procObj != kAudioObjectUnknown) {
                desc = [[CATapDescription alloc] initStereoMixdownOfProcesses:@[@(procObj)]];
                isolated = 1;
            }
        }
        if (!desc) {
            desc = [[CATapDescription alloc] initStereoGlobalTapButExcludeProcesses:@[]];
        }
        desc.privateTap = YES;
        desc.muteBehavior = CATapUnmuted;

        AudioObjectID tapID = kAudioObjectUnknown;
        OSStatus err = AudioHardwareCreateProcessTap(desc, &tapID);
        if (err != noErr || tapID == kAudioObjectUnknown) {
            fprintf(stderr, "AudioHardwareCreateProcessTap failed (OSStatus=%d). Allow System Audio Recording permission if prompted.\n", (int)err);
            return 10;
        }

        // Query tap stream format and UUID.
        AudioStreamBasicDescription asbd;
        memset(&asbd, 0, sizeof(asbd));
        UInt32 asbdSize = sizeof(asbd);
        AudioObjectPropertyAddress fmtAddr = { kAudioTapPropertyFormat, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
        AudioObjectGetPropertyData(tapID, &fmtAddr, 0, NULL, &asbdSize, &asbd);
        uint32_t sr = (asbd.mSampleRate >= 8000.0) ? (uint32_t)(asbd.mSampleRate + 0.5) : 48000;
        uint32_t ch = (asbd.mChannelsPerFrame == 1) ? 1 : 2;

        CFStringRef tapUID = NULL;
        UInt32 uidSize = sizeof(tapUID);
        AudioObjectPropertyAddress uidAddr = { kAudioTapPropertyUID, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
        err = AudioObjectGetPropertyData(tapID, &uidAddr, 0, NULL, &uidSize, &tapUID);
        if (err != noErr || !tapUID) {
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "Failed to query tap UID (OSStatus=%d)\n", (int)err);
            return 11;
        }
        NSString *uidStr = (__bridge_transfer NSString *)tapUID;
        NSString *aggUID = [NSString stringWithFormat:@"com.flmcp.tap.%d.%llu", getpid(), (unsigned long long)arc4random()];

        NSDictionary *aggDesc = @{
            @(kAudioAggregateDeviceNameKey): @"fLMCP Process Tap",
            @(kAudioAggregateDeviceUIDKey): aggUID,
            @(kAudioAggregateDeviceIsPrivateKey): @YES,
            @(kAudioAggregateDeviceIsStackedKey): @NO,
            @(kAudioAggregateDeviceTapAutoStartKey): @YES,
            @(kAudioAggregateDeviceTapListKey): @[
                @{
                    @(kAudioSubTapUIDKey): uidStr,
                    @(kAudioSubTapDriftCompensationKey): @YES,
                }
            ],
        };

        AudioObjectID aggID = kAudioObjectUnknown;
        err = AudioHardwareCreateAggregateDevice((__bridge CFDictionaryRef)aggDesc, &aggID);
        if (err != noErr || aggID == kAudioObjectUnknown) {
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "AudioHardwareCreateAggregateDevice failed (OSStatus=%d)\n", (int)err);
            return 12;
        }

        FILE *fp = fopen(out_path, "wb");
        if (!fp) {
            AudioHardwareDestroyAggregateDevice(aggID);
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "Cannot open output WAV: %s\n", out_path);
            return 13;
        }
        write_wav_header(fp, sr, ch, 0);

        TapState state;
        memset(&state, 0, sizeof(state));
        state.fp = fp;
        state.channels = ch;
        state.sample_rate = sr;
        state.max_frames = (uint64_t)(seconds * (double)sr + 0.5);

        AudioDeviceIOProcID ioProcID = NULL;
        err = AudioDeviceCreateIOProcID(aggID, tap_io_proc, &state, &ioProcID);
        if (err == noErr) {
            err = AudioDeviceStart(aggID, ioProcID);
        }
        if (err != noErr) {
            if (ioProcID) AudioDeviceDestroyIOProcID(aggID, ioProcID);
            fclose(fp);
            AudioHardwareDestroyAggregateDevice(aggID);
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "AudioDeviceStart failed (OSStatus=%d)\n", (int)err);
            return 14;
        }

        double waited = 0.0;
        double limit = seconds + 2.0;
        while (!atomic_load(&state.done) && waited < limit) {
            usleep(20000);
            waited += 0.02;
        }

        AudioDeviceStop(aggID, ioProcID);
        AudioDeviceDestroyIOProcID(aggID, ioProcID);
        AudioHardwareDestroyAggregateDevice(aggID);
        AudioHardwareDestroyProcessTap(tapID);

        uint32_t final_frames = (uint32_t)atomic_load(&state.written_frames);
        if (final_frames == 0) {
            // Pad silence frames if macOS delivered zero callbacks during silent output.
            uint32_t pad = (uint32_t)state.max_frames;
            float zeros[1024] = {0};
            uint32_t rem = pad * ch;
            while (rem > 0) {
                uint32_t chunk = rem > 1024 ? 1024 : rem;
                fwrite(zeros, sizeof(float), chunk, fp);
                rem -= chunk;
            }
            final_frames = pad;
        }
        write_wav_header(fp, sr, ch, final_frames);
        fclose(fp);

        printf("{\"ok\":true,\"sample_rate\":%u,\"channels\":%u,\"captured_frames\":%u,\"isolated_pid\":%d,\"silent_capture\":%s}\n",
               sr, ch, final_frames, isolated ? (int)target_pid : 0,
               atomic_load(&state.non_zero) ? "false" : "true");
        return 0;
    }
}
"""


def _macos_version_tuple() -> tuple[int, int]:
    if sys.platform != "darwin":
        return (0, 0)
    ver = platform.mac_ver()[0]
    parts = [int(p) for p in ver.split(".") if p.isdigit()]
    if not parts:
        return (0, 0)
    return (parts[0], parts[1] if len(parts) > 1 else 0)


def _tap_cache_dir() -> Path:
    override = os.environ.get("FLMCP_CACHE_DIR")
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    t9_root = os.environ.get("T9_ROOT")
    if t9_root:
        cand = Path(t9_root) / "caches" / "flmcp"
        if cand.parent.is_dir():
            return cand
    return Path.home() / "Library" / "Caches" / "flmcp"


def coreaudio_tap_available() -> bool:
    """Return True on macOS 14.2+ when `/usr/bin/clang` (or `clang` on PATH) is available."""
    if sys.platform != "darwin":
        return False
    if _macos_version_tuple() < (14, 2):
        return False
    return bool(shutil.which("clang"))


def _ensure_tap_binary() -> Path:
    clang = shutil.which("clang")
    if not clang:
        raise RuntimeError(
            "CoreAudio Process Tap requires Xcode Command Line Tools (`clang`). "
            "Run `xcode-select --install` or use backend='input' with BlackHole."
        )
    digest = hashlib.sha256(_TAP_OBJC_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache = _tap_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"flmcp_coreaudio_tap_{digest}"
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary

    with tempfile.TemporaryDirectory(dir=str(cache), prefix=".build-tap-") as td:
        src = Path(td) / "tap.m"
        tmp_bin = Path(td) / "tap_bin"
        src.write_text(_TAP_OBJC_SOURCE, encoding="utf-8")
        res = subprocess.run(
            [
                clang, "-O2", "-fobjc-arc",
                "-framework", "CoreAudio",
                "-framework", "AudioToolbox",
                "-framework", "Foundation",
                str(src), "-o", str(tmp_bin),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if res.returncode != 0 or not tmp_bin.is_file():
            raise RuntimeError(f"Failed to compile CoreAudio Process Tap helper: {(res.stderr or res.stdout).strip()[:400]}")
        os.replace(tmp_bin, binary)
    return binary


def _find_fl_macos_pid() -> int:
    if sys.platform != "darwin":
        return 0
    try:
        res = subprocess.run(["pgrep", "-x", "OsxFL"], capture_output=True, text=True, timeout=3, check=False)
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                return int(line)
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 0


def capture_coreaudio_tap(
    seconds: float,
    output_path: str | Path,
    *,
    target_pid: int | None = None,
) -> dict[str, Any]:
    """Capture live macOS audio via CoreAudio Process Tap (isolating `OsxFL` when running, else global tap)."""
    if not coreaudio_tap_available():
        raise RuntimeError("CoreAudio Process Tap requires macOS 14.2+ with clang installed.")
    if not math.isfinite(seconds) or not 0.2 <= seconds <= 60.0:
        raise ValueError("seconds must be finite and between 0.2 and 60.0")

    binary = _ensure_tap_binary()
    pid = _find_fl_macos_pid() if target_pid is None else int(target_pid)
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        res = subprocess.run(
            [str(binary), f"{seconds:.3f}", str(out), str(max(0, pid))],
            capture_output=True,
            text=True,
            timeout=seconds + 15.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "CoreAudio Process Tap timed out — check for a macOS 'System Audio Recording Only' permission prompt."
        ) from exc
    if res.returncode != 0 or not out.is_file():
        err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
        raise RuntimeError(
            f"CoreAudio Process Tap failed: {err}. "
            "Check System Settings > Privacy & Security > System Audio Recording Only "
            "(x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture)."
        )

    import json
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("CoreAudio Process Tap helper exited 0 without returning metadata JSON.")
    try:
        meta = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"CoreAudio Process Tap helper returned invalid JSON: {lines[-1][:200]}") from exc
    sr = int(meta["sample_rate"])
    ch = int(meta["channels"])
    frames = int(meta["captured_frames"])
    iso_pid = int(meta.get("isolated_pid") or 0)
    return {
        "ok": True,
        "backend": "coreaudio_tap",
        "device": f"CoreAudio Process Tap (OsxFL pid {iso_pid})" if iso_pid > 0 else "CoreAudio Global System Tap",
        "isolated_pid": iso_pid or None,
        "path": str(out),
        "sample_rate": sr,
        "channels": ch,
        "seconds": round(frames / sr, 3) if sr > 0 else round(seconds, 3),
        "captured_frames": frames,
        "silent_capture": bool(meta.get("silent_capture", False)),
    }
