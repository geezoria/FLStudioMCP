"""Regression test: the core MCP server must build WITHOUT the audio extras.

numpy / librosa / sounddevice / soundfile are optional (the `audio` extra). A
user who installs only the base package must still get a working server for
transport / mixer / channels / plugins / piano roll. This guards against anyone
re-introducing a module-level `import numpy` into the import path of build_app.

Run in a subprocess so the check is not polluted by other tests that legitimately
import numpy in-process.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_build_app_does_not_import_audio_deps():
    code = textwrap.dedent(
        """
        import os
        import sys
        from anyio import run
        from fl_studio_mcp.server import build_app
        os.environ['FLMCP_TOOLSETS'] = 'all'
        os.environ.pop('FLMCP_DISABLE_TOOLS', None)
        import fl_studio_mcp.cli
        import fl_studio_mcp.codex_config
        import fl_studio_mcp.fl_render
        import fl_studio_mcp.fl_windows
        import fl_studio_mcp.paths
        import fl_studio_mcp.plugin_database
        import fl_studio_mcp.loudness
        import fl_studio_mcp.live_audio
        import fl_studio_mcp.flp_parser
        import fl_studio_mcp.flp_writer
        import fl_studio_mcp.action_journal
        import fl_studio_mcp.mix_macros
        import fl_studio_mcp.mix_converge
        import fl_studio_mcp.flp_builder
        import fl_studio_mcp.sample_library
        import fl_studio_mcp.compose_context
        import fl_studio_mcp.sound_design
        import fl_studio_mcp.stem_separation
        import fl_studio_mcp.mac_audio_tap
        import fl_studio_mcp.mac_reg
        import fl_studio_mcp.midi_wake
        import fl_studio_mcp.patch_mine
        import fl_studio_mcp.audio_synth
        import fl_studio_mcp.drum_transcribe
        import fl_studio_mcp.win_process_loopback
        import fl_studio_mcp.flp_transaction
        import fl_studio_mcp.flbench
        import fl_studio_mcp.ears_pro
        import fl_studio_mcp.project_memory
        import fl_studio_mcp.fsc_scores
        import fl_studio_mcp.flp_automation
        import fl_studio_mcp.session_console
        import fl_studio_mcp.musical_critique
        import fl_studio_mcp.plugin_semantics
        import fl_studio_mcp.agent_eval
        import fl_studio_mcp.mix_balance
        import fl_studio_mcp.console_server
        import fl_studio_mcp.flp_preview
        import fl_studio_mcp.closed_loop_sound
        import fl_studio_mcp.closed_loop_mix
        import fl_studio_mcp.stem_transcription
        import fl_studio_mcp.fl_script_studio
        import fl_studio_mcp.http_auth
        import fl_studio_mcp.bench_suite
        import fl_studio_mcp.pitch_tracking
        app_all = build_app()
        os.environ['FLMCP_TOOLSETS'] = 'compact'
        app_compact = build_app()
        heavy = [
            m for m in (
                'numpy', 'librosa', 'sounddevice', 'soundfile', 'scipy',
                'torch', 'demucs', 'dearpygui', 'basic_pitch', 'onnxruntime',
                'sklearn', 'pretty_midi', 'mir_eval', 'mido',
                'pedalboard', 'audio_separator', 'transformers',
            )
            if m in sys.modules
        ]
        assert not heavy, 'heavy deps imported at build time: %r' % heavy
        n = len(run(app_all.list_tools))
        nc = len(run(app_compact.list_tools))
        assert n >= 200 and nc == 15, 'unexpected tool counts: all=%d compact=%d' % (n, nc)
        print('OK', n, nc)
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr!r}"
    assert r.stdout.startswith("OK")
