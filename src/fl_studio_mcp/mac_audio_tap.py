"""Native zero-driver macOS live audio capture via CoreAudio Process Tap (macOS 14.2+).

Captures audio directly from the running FL Studio (`OsxFL`) process in isolation
(no BlackHole, no virtual audio driver, no system notification bleed!) or global
macOS system audio when FL Studio is not running.

Compiles a tiny cached Objective-C helper binary on first use with `clang`
against `CoreAudio.framework`, `AudioToolbox.framework`, and `Foundation.framework`,
respecting `FLMCP_CACHE_DIR` / `T9_ROOT` caches.

Real-time safety: `tap_io_proc` copies samples strictly into a pre-allocated
memory buffer (zero stdio/filesystem I/O on CoreAudio's RT thread); the WAV
file is written cleanly on the main thread after `AudioDeviceStop` finishes.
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
# Usage: flmcp_coreaudio_tap <seconds> <output_wav> [pid] [strict_fl_only]
#   pid > 0  -> isolated stereo mixdown of that process (e.g. OsxFL)
#   pid == 0 -> stereo global system audio tap
#   strict_fl_only == 1 -> fail (exit 17) instead of falling back to global tap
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
    float *pcm;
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
    if (!st || !st->pcm || atomic_load(&st->done) || !inInputData || inInputData->mNumberBuffers == 0) {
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
    float *dst = st->pcm + (cur * ch);

    if (nbufs == 1) {
        uint32_t src_ch = buf0->mNumberChannels ? buf0->mNumberChannels : 1;
        uint32_t frames = buf0->mDataByteSize / (uint32_t)(sizeof(float) * src_ch);
        if (frames == 0) return noErr;
        if (cur + frames > st->max_frames) frames = (uint32_t)(st->max_frames - cur);
        const float *src = (const float *)buf0->mData;
        if (src_ch == ch) {
            memcpy(dst, src, (size_t)frames * ch * sizeof(float));
            if (!atomic_load(&st->non_zero)) {
                for (uint32_t i = 0; i < frames * ch; i++) {
                    if (src[i] != 0.0f) { atomic_store(&st->non_zero, 1); break; }
                }
            }
        } else if (ch == 1) {
            for (uint32_t f = 0; f < frames; f++) {
                float v = src[f * src_ch];
                dst[f] = v;
                if (v != 0.0f) atomic_store(&st->non_zero, 1);
            }
        } else {
            for (uint32_t f = 0; f < frames; f++) {
                float l = src[f * src_ch];
                float r = (src_ch > 1) ? src[f * src_ch + 1] : l;
                dst[f * 2] = l;
                dst[f * 2 + 1] = r;
                if (l != 0.0f || r != 0.0f) atomic_store(&st->non_zero, 1);
            }
        }
        atomic_fetch_add(&st->written_frames, frames);
    } else {
        // Non-interleaved float buffers (one buffer per channel).
        uint32_t frames0 = buf0->mDataByteSize / (uint32_t)sizeof(float);
        const AudioBuffer *buf1 = &inInputData->mBuffers[1];
        uint32_t frames1 = (buf1->mData && buf1->mDataByteSize > 0)
            ? (buf1->mDataByteSize / (uint32_t)sizeof(float))
            : frames0;
        uint32_t frames = frames0 < frames1 ? frames0 : frames1;
        if (frames == 0) return noErr;
        if (cur + frames > st->max_frames) frames = (uint32_t)(st->max_frames - cur);
        const float *left = (const float *)buf0->mData;
        const float *right = (buf1->mData && buf1->mDataByteSize >= frames * sizeof(float))
            ? (const float *)buf1->mData
            : left;
        if (ch == 1) {
            for (uint32_t f = 0; f < frames; f++) {
                float v = 0.5f * (left[f] + right[f]);
                dst[f] = v;
                if (v != 0.0f) atomic_store(&st->non_zero, 1);
            }
        } else {
            for (uint32_t f = 0; f < frames; f++) {
                float l = left[f];
                float r = right[f];
                dst[f * 2] = l;
                dst[f * 2 + 1] = r;
                if (l != 0.0f || r != 0.0f) atomic_store(&st->non_zero, 1);
            }
        }
        atomic_fetch_add(&st->written_frames, frames);
    }

    if (atomic_load(&st->written_frames) >= st->max_frames) {
        atomic_store(&st->done, 1);
    }
    return noErr;
}

static int write_all(FILE *fp, const void *ptr, size_t size, size_t count) {
    return fwrite(ptr, size, count, fp) == count ? 0 : -1;
}

static int write_wav_file(const char *path, const float *pcm, uint32_t sr, uint32_t ch, uint32_t frames) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;

    uint16_t ch16 = (uint16_t)ch;
    uint16_t block_align = (uint16_t)(ch * 4);
    uint32_t byte_rate = sr * (uint32_t)block_align;
    uint32_t data_size = frames * (uint32_t)block_align;
    uint32_t riff_size = 4 + 24 + 12 + 8 + data_size;
    uint16_t fmt_tag = 3; // WAVE_FORMAT_IEEE_FLOAT
    uint16_t bits = 32;
    uint32_t fmt_size = 16;
    uint32_t fact_size = 4;

    int err = 0;
    err |= write_all(fp, "RIFF", 1, 4);
    err |= write_all(fp, &riff_size, 4, 1);
    err |= write_all(fp, "WAVE", 1, 4);
    err |= write_all(fp, "fmt ", 1, 4);
    err |= write_all(fp, &fmt_size, 4, 1);
    err |= write_all(fp, &fmt_tag, 2, 1);
    err |= write_all(fp, &ch16, 2, 1);
    err |= write_all(fp, &sr, 4, 1);
    err |= write_all(fp, &byte_rate, 4, 1);
    err |= write_all(fp, &block_align, 2, 1);
    err |= write_all(fp, &bits, 2, 1);
    err |= write_all(fp, "fact", 1, 4);
    err |= write_all(fp, &fact_size, 4, 1);
    err |= write_all(fp, &frames, 4, 1);
    err |= write_all(fp, "data", 1, 4);
    err |= write_all(fp, &data_size, 4, 1);
    if (!err && frames > 0) {
        err |= write_all(fp, pcm, sizeof(float) * ch, frames);
    }
    if (fclose(fp) != 0) err = -1;
    return err;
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
        int strict_fl = (argc >= 5) ? atoi(argv[4]) : 0;
        if (!(seconds >= 0.2 && seconds <= 60.0)) {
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
            if (strict_fl) {
                fprintf(stderr, "CoreAudio could not isolate target PID %d (strict FL-only mode refused global tap)\n", (int)target_pid);
                return 17;
            }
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

        // Query tap stream format (brief retry for transient kAudioHardwareBadObjectError).
        AudioStreamBasicDescription asbd;
        memset(&asbd, 0, sizeof(asbd));
        AudioObjectPropertyAddress fmtAddr = { kAudioTapPropertyFormat, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
        OSStatus fmtErr = -1;
        for (int attempt = 0; attempt < 5; attempt++) {
            UInt32 asbdSize = sizeof(asbd);
            fmtErr = AudioObjectGetPropertyData(tapID, &fmtAddr, 0, NULL, &asbdSize, &asbd);
            if (fmtErr == noErr && asbd.mSampleRate >= 8000.0) break;
            usleep(10000);
        }
        if (fmtErr == noErr && asbd.mFormatID != 0 && asbd.mFormatID != kAudioFormatLinearPCM) {
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "Unsupported CoreAudio tap format ID: %u\n", (unsigned)asbd.mFormatID);
            return 15;
        }
        if (fmtErr == noErr && asbd.mBitsPerChannel != 0 &&
            (asbd.mBitsPerChannel != 32 || !(asbd.mFormatFlags & kAudioFormatFlagIsFloat))) {
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "Unsupported CoreAudio tap PCM format (bits=%u flags=0x%x)\n",
                    (unsigned)asbd.mBitsPerChannel, (unsigned)asbd.mFormatFlags);
            return 15;
        }
        uint32_t sr = (fmtErr == noErr && asbd.mSampleRate >= 8000.0 && asbd.mSampleRate <= 768000.0)
            ? (uint32_t)(asbd.mSampleRate + 0.5)
            : 48000;
        uint32_t ch = (fmtErr == noErr && asbd.mChannelsPerFrame == 1) ? 1 : 2;

        CFStringRef tapUID = NULL;
        UInt32 uidSize = sizeof(tapUID);
        AudioObjectPropertyAddress uidAddr = { kAudioTapPropertyUID, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain };
        err = AudioObjectGetPropertyData(tapID, &uidAddr, 0, NULL, &uidSize, &tapUID);
        if (err != noErr || !tapUID) {
            if (tapUID) CFRelease(tapUID);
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

        uint64_t max_frames = (uint64_t)(seconds * (double)sr + 0.5);
        if (max_frames == 0 || max_frames > (uint64_t)768000 * 60) {
            AudioHardwareDestroyAggregateDevice(aggID);
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "Invalid capture frame count\n");
            return 2;
        }
        float *pcm = (float *)calloc((size_t)max_frames * ch, sizeof(float));
        if (!pcm) {
            AudioHardwareDestroyAggregateDevice(aggID);
            AudioHardwareDestroyProcessTap(tapID);
            fprintf(stderr, "Out of memory allocating capture buffer\n");
            return 13;
        }

        TapState state;
        memset(&state, 0, sizeof(state));
        state.pcm = pcm;
        state.channels = ch;
        state.sample_rate = sr;
        state.max_frames = max_frames;

        AudioDeviceIOProcID ioProcID = NULL;
        err = AudioDeviceCreateIOProcID(aggID, tap_io_proc, &state, &ioProcID);
        if (err == noErr) {
            err = AudioDeviceStart(aggID, ioProcID);
        }
        if (err != noErr) {
            if (ioProcID) AudioDeviceDestroyIOProcID(aggID, ioProcID);
            AudioHardwareDestroyAggregateDevice(aggID);
            AudioHardwareDestroyProcessTap(tapID);
            free(pcm);
            fprintf(stderr, "AudioDeviceStart failed (OSStatus=%d)\n", (int)err);
            return 14;
        }

        double waited = 0.0;
        double limit = seconds + 2.0;
        while (!atomic_load(&state.done) && waited < limit) {
            usleep(20000);
            waited += 0.02;
        }

        // Signal done BEFORE stopping so no late callback writes after teardown.
        atomic_store(&state.done, 1);
        (void)AudioDeviceStop(aggID, ioProcID);
        (void)AudioDeviceDestroyIOProcID(aggID, ioProcID);
        (void)AudioHardwareDestroyAggregateDevice(aggID);
        (void)AudioHardwareDestroyProcessTap(tapID);

        uint64_t written = atomic_load(&state.written_frames);
        uint32_t final_frames = (uint32_t)(written > 0 ? (written > max_frames ? max_frames : written) : max_frames);
        int werr = write_wav_file(out_path, pcm, sr, ch, final_frames);
        free(pcm);
        if (werr != 0) {
            fprintf(stderr, "Failed writing output WAV: %s\n", out_path);
            return 16;
        }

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


def _has_real_clang() -> bool:
    """Return True when a real clang compiler exists (without triggering macOS's CLT GUI shim)."""
    clang = shutil.which("clang")
    if not clang:
        return False
    if sys.platform == "darwin" and os.path.realpath(clang) == "/usr/bin/clang":
        try:
            res = subprocess.run(
                ["xcode-select", "-p"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            dev_dir = res.stdout.strip()
            return res.returncode == 0 and bool(dev_dir) and Path(dev_dir).is_dir()
        except (OSError, subprocess.TimeoutExpired):
            return False
    return True


def coreaudio_tap_available() -> bool:
    """Return True on macOS 14.2+ when a real `clang` compiler (Xcode / CLT) is installed."""
    if sys.platform != "darwin":
        return False
    if _macos_version_tuple() < (14, 2):
        return False
    return _has_real_clang()


def _ensure_tap_binary() -> Path:
    if not _has_real_clang():
        raise RuntimeError(
            "CoreAudio Process Tap requires Xcode Command Line Tools (`clang`). "
            "Run `xcode-select --install` or use backend='input' with BlackHole."
        )
    clang = shutil.which("clang")
    assert clang is not None
    arch = platform.machine() or "unknown"
    digest = hashlib.sha256(_TAP_OBJC_SOURCE.encode("utf-8")).hexdigest()[:16]
    cache = _tap_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"flmcp_coreaudio_tap_{arch}_{digest}"
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary

    with tempfile.TemporaryDirectory(dir=str(cache), prefix=".build-tap-") as td:
        src = Path(td) / "tap.m"
        tmp_bin = Path(td) / "tap_bin"
        src.write_text(_TAP_OBJC_SOURCE, encoding="utf-8")
        try:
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
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Failed running clang for CoreAudio Process Tap helper: {exc}") from exc
        if res.returncode != 0 or not tmp_bin.is_file():
            raise RuntimeError(
                f"Failed to compile CoreAudio Process Tap helper: {(res.stderr or res.stdout).strip()[:400]}"
            )
        os.replace(tmp_bin, binary)
    return binary


def _find_fl_macos_pids() -> list[int]:
    """Return sorted unique positive PIDs for running FL Studio (`OsxFL`) processes on macOS."""
    if sys.platform != "darwin":
        return []
    try:
        res = subprocess.run(["pgrep", "-x", "OsxFL"], capture_output=True, text=True, timeout=3, check=False)
        pids = sorted({int(line.strip()) for line in res.stdout.splitlines() if line.strip().isdigit() and int(line.strip()) > 0})
        return pids
    except (OSError, subprocess.TimeoutExpired):
        return []


def _find_fl_macos_pid() -> int:
    """Return the single running FL Studio (`OsxFL`) PID on macOS, or 0 if none or multiple exist."""
    pids = _find_fl_macos_pids()
    return pids[0] if len(pids) == 1 else 0


_DEFAULT_FIND_FL_MACOS_PID = _find_fl_macos_pid


def capture_coreaudio_tap(
    seconds: float,
    output_path: str | Path,
    *,
    target_pid: int | None = None,
    strict_fl_only: bool = False,
) -> dict[str, Any]:
    """Capture live macOS audio via CoreAudio Process Tap (isolating `OsxFL` when running, else global tap).

    When `strict_fl_only=True`, refuses to fall back to a global system audio tap if no
    unambiguous `OsxFL` process can be isolated, raising `RuntimeError` with remediation guidance.
    """
    if not coreaudio_tap_available():
        raise RuntimeError(
            "CoreAudio Process Tap requires macOS 14.2+ with Xcode Command Line Tools installed."
            + (" strict_fl_only=True refuses unisolated fallback." if strict_fl_only else "")
        )
    if not math.isfinite(seconds) or not 0.2 <= seconds <= 60.0:
        raise ValueError("seconds must be finite and between 0.2 and 60.0")
    if target_pid is not None and (isinstance(target_pid, bool) or not isinstance(target_pid, int) or target_pid < 0):
        raise ValueError("target_pid must be a non-negative integer or None")

    ambiguous_pids: list[int] = []
    if target_pid is not None:
        pid = int(target_pid)
    elif _find_fl_macos_pid is _DEFAULT_FIND_FL_MACOS_PID:
        pids = _find_fl_macos_pids()
        if len(pids) == 1:
            pid = pids[0]
        elif len(pids) > 1:
            pid = 0
            ambiguous_pids = pids
        else:
            pid = 0
    else:
        pid = int(_find_fl_macos_pid() or 0)

    if strict_fl_only:
        if ambiguous_pids:
            raise RuntimeError(
                f"Multiple FL Studio (OsxFL) instances are running (PIDs {ambiguous_pids}); "
                "strict_fl_only=True refuses fallback to global CoreAudio system tap. "
                "Close extra FL Studio instances, pass `target_pid` explicitly, or pass `strict_fl_only=False`."
            )
        if pid <= 0:
            raise RuntimeError(
                "Could not identify a running FL Studio (OsxFL) process; "
                "strict_fl_only=True refuses fallback to global CoreAudio system tap. "
                "Start FL Studio, pass `target_pid` explicitly, or pass `strict_fl_only=False`."
            )

    binary = _ensure_tap_binary()
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Stage output to a temp file beside `out` so a failed capture never clobbers an existing WAV.
    fd, staged_name = tempfile.mkstemp(prefix=".flmcp-tap-", suffix=".wav", dir=str(out.parent))
    os.close(fd)
    staged = Path(staged_name)
    try:
        cmd = [str(binary), f"{seconds:.3f}", str(staged), str(max(0, pid))]
        if strict_fl_only:
            cmd.append("1")
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=seconds + 15.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                "CoreAudio Process Tap timed out — approve the macOS 'System Audio Recording Only' "
                "permission in System Settings > Privacy & Security > Screen & System Audio Recording "
                "(x-apple.systempreferences:com.apple.preference.security?Privacy_AudioCapture)."
            ) from exc
        except OSError as exc:
            raise RuntimeError(f"Could not execute CoreAudio Process Tap helper ({binary}): {exc}") from exc

        if res.returncode != 0 or not staged.is_file() or staged.stat().st_size < 56:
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

        iso_pid = int(meta.get("isolated_pid") or 0)
        if strict_fl_only and iso_pid <= 0:
            raise RuntimeError(
                f"CoreAudio Process Tap could not isolate FL Studio PID {pid}; "
                "strict_fl_only=True refused fallback to global system audio tap. "
                "Ensure FL Studio is playing audio and System Audio Recording permission is enabled, "
                "or pass `strict_fl_only=False`."
            )

        os.replace(staged, out)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise

    sr = int(meta["sample_rate"])
    ch = int(meta["channels"])
    frames = int(meta["captured_frames"])
    silent = bool(meta.get("silent_capture", False))

    from .live_audio import measure_signal_quality

    signal_quality = measure_signal_quality(out, silent_hint=silent)
    isolated_to_fl = iso_pid > 0
    fallback_used = not isolated_to_fl
    fallback_reason: str | None = None
    if fallback_used:
        if ambiguous_pids:
            fallback_reason = (
                f"Multiple FL Studio (OsxFL) instances running ({ambiguous_pids}); "
                "fell back to global CoreAudio tap"
            )
        elif pid <= 0:
            fallback_reason = "FL Studio (OsxFL) process not found; fell back to global CoreAudio tap"
        else:
            fallback_reason = f"CoreAudio could not isolate PID {pid}; fell back to global CoreAudio tap"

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
        "silent_capture": silent,
        "capture_provenance": {
            "backend": "coreaudio_tap",
            "isolated_to_fl": isolated_to_fl,
            "fl_pid": iso_pid or None,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "signal_quality": signal_quality,
        },
    }
