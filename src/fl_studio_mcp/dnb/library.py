"""Find samples, including the ones FL Studio installs. Pure Python, no numpy.

`factory:Drums/Snares/909 Snare` names a file of FL Studio's own library, wherever FL is
installed. The files stay where they are; a track only gets the sounds it was rendered with.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

FACTORY = "factory:"
_PACKS = Path("Data") / "Patches" / "Packs"


@dataclass(frozen=True)
class Instrument:
    """A multi-sampled instrument of the factory library: its files and the note each one holds."""

    doc: str
    files: str
    notes: tuple[int, ...]
    names: tuple[str, ...] = ()

    def nearest(self, midi: int) -> tuple[str, int]:
        """The sample for a note and how many semitones it has to be moved."""
        i = min(range(len(self.notes)), key=lambda k: (abs(self.notes[k] - midi), self.notes[k]))
        name = self.names[i] if self.names else str(i + 1)
        return f"{FACTORY}Instruments/{self.files.format(name)}", midi - self.notes[i]


def _every(first: int, step: int, count: int) -> tuple[int, ...]:
    return tuple(range(first, first + step * count, step))


# The files don't say which note they hold; these were measured.
INSTRUMENTS = {
    "piano": Instrument("concert grand", "Keyboard/Stage Grand/Stage Grand {}", _every(21, 1, 88)),
    "close_piano": Instrument("grand piano miked closely", "Keyboard/Close Grand/Close Grand {}", _every(21, 1, 88)),
    "epiano": Instrument("electric piano, 1 s notes", "Keyboard/Electric/Piano Electric ({})", _every(36, 6, 7)),
    "rhodes": Instrument("Rhodes, short 0.7 s notes", "Keyboard/Rhodes/Piano Rhodes ({})", _every(36, 6, 7)),
    "guitar": Instrument("nylon guitar", "Guitar/Classical Acoustic/Classical Acoustic ({})", _every(40, 4, 12)),
    "jazz_guitar": Instrument("warm jazz guitar", "Guitar/Jazz/Jazz Guitar ({})", _every(40, 4, 12)),
    "clean_guitar": Instrument("clean electric guitar", "Guitar/Strat Pos A/Strat Soft 1 ({})", _every(40, 4, 12)),
    "muted_guitar": Instrument("palm-muted guitar, 0.3 s: reggae and funk skanks", "Guitar/Strat Mute/Strat Mute 1 ({})",
                               _every(40, 4, 12)),
    "tremolo_guitar": Instrument("electric guitar with tremolo", "Guitar/Strat Tremelo/Strat Tremolo ({})", _every(40, 4, 12)),
    "strings": Instrument("string section, 3 s", "Orchestral/Strings Section/OSTR {}", _every(36, 6, 11),
                          ("C1", "F1", "C2", "F2", "C3", "F3", "C4", "F4", "C5", "F5", "C6")),
    "solo_strings": Instrument("solo strings with vibrato, 2 s", "Orchestral/Strings Solo/VRZ Full Strings Vibrato ({})",
                               _every(28, 4, 18)),
    "brass": Instrument("brass section, 2 s", "Orchestral/Brass Section/Brass section ({})", _every(24, 6, 11)),
    "woodwind": Instrument("woodwind section, 2 s", "Orchestral/Woodwind Section/Woodwind section ({})", _every(36, 6, 11)),
    "choir": Instrument("choir singing ah, 3 s", "Orchestral/Choir Ahh/Choir Ahh ({})",
                        (36, 40, 43, 45, 48, 53, 58, 62, 64, 69, 74, 81)),
    "choir_ooh": Instrument("choir singing ooh, 1-4 s", "Orchestral/Choir Ooh/Choir Ooh ({})",
                            (37, 40, 43, 47, 51, 56, 60, 64, 69, 74, 77, 81, 85)),
    "upright_bass": Instrument("acoustic bass", "Bass/Acoustic/Acoustic Bass ({})", _every(28, 4, 10)),
}


def packs() -> list[Path]:
    """The sample folders of the installed FL Studio versions, the preferred one first."""
    from ..factory_patches import _discover_fl_install_roots

    return [root / _PACKS for root in _discover_fl_install_roots() if (root / _PACKS).is_dir()]


def locate(sample: str, where: str = "sample") -> Path:
    """The file a spec's `sample` means; errors start with `where`."""
    if not sample.startswith(FACTORY):
        file = Path(sample).expanduser().resolve()
        if not file.is_file():
            raise ValueError(f"{where}: there is no file {file}")
        return file
    name = sample[len(FACTORY):].strip().replace("\\", "/")
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or ":" in name or ".." in relative.parts:
        raise ValueError(f"{where}: name a factory sample like 'factory:Drums/Snares/909 Snare', got {sample!r}")
    folders = packs()
    if not folders:
        raise ValueError(f"{where}: FL Studio's sample library was not found here, so {name!r} is not available")
    for folder in folders:
        for file in (folder / name, folder / f"{name}.wav"):
            if file.is_file():
                return file
    raise ValueError(f"{where}: FL Studio's sample library has no {name!r}{_similar(folders, relative)}")


def _similar(folders: Iterable[Path], wanted: PurePosixPath) -> str:
    """What the folder of a missing sample has instead, closest names first."""
    here = [folder / wanted.parent for folder in folders if (folder / wanted.parent).is_dir()]
    names = {item.stem if item.is_file() else f"{item.name}/": None for folder in here for item in sorted(folder.iterdir())
             if item.is_dir() or item.suffix.lower() == ".wav"}
    close = difflib.get_close_matches(wanted.name, names, 6, 0.4) or list(names)[:12]
    return f"; {wanted.parent} has {', '.join(close)}" if close else ""


def has(samples: Iterable[str]) -> bool:
    """Whether all of these samples are there."""
    try:
        return all(locate(sample) for sample in samples)
    except ValueError:
        return False
