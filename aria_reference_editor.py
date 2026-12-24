
import json
import hashlib
import tempfile
import time
import tkinter as tk

from pathlib import Path
from tkinter import ttk, filedialog, messagebox

import librosa
import numpy as np
import pygame
import soundfile as sf


BASE_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = BASE_DIR / "music_references"
REFERENCE_DIR.mkdir(exist_ok=True)

NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

CHORDS = NOTES + [n + "m" for n in NOTES] + ["N", "U"]

BG = "#11111B"
PANEL = "#1B1927"
SURFACE = "#272333"
PURPLE = "#B45CFF"
WHITE = "#F1EFFA"
MUTED = "#A39BB6"
GREEN = "#5DE1A2"


class ReferenceEditor:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ARIA Reference Editor 1.1")
        self.root.minsize(800, 500)
        self.root.state("zoomed")
        self.root.configure(bg=BG)

        self.sr = 22050

        pygame.mixer.init(
            frequency=self.sr,
            size=-16,
            channels=2,
            buffer=512
        )

        self.temp = tempfile.TemporaryDirectory()

        self.audio = None
        self.audio_path = None
        self.audio_hash = None
        self.reference_path = None

        self.duration = 0.0
        self.position = 0.0
        self.play_origin = 0.0
        self.play_started = 0.0
        self.playing = False

        self.speed = 1.0
        self.speed_cache = {}

        self.zoom = 1.0
        self.view_start = 0.0

        self.markers = []
        self.history = []
        self.selected = None
        self.dirty = False

        self.wave_cache = None
        self.wave_cache_key = None

        self.filename_var = tk.StringVar(
            value="No audio loaded"
        )

        self.time_var = tk.StringVar(
            value="00:00.000 / 00:00.000"
        )

        self.status_var = tk.StringVar(
            value="Import audio or open a reference."
        )

        self.selection_var = tk.StringVar(
            value="No marker selected"
        )

        self.coverage_var = tk.StringVar(
            value="Reviewed: 0.00%"
        )

        self.speed_var = tk.StringVar(value="1x")

        self.build_interface()
        self.bind_controls()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close
        )

        self.tick()

    def button(
        self,
        parent,
        text,
        command,
        color=SURFACE
    ):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg=WHITE,
            activebackground=PURPLE,
            activeforeground=WHITE,
            relief="flat",
            bd=0,
            padx=12,
            pady=8,
            font=("Segoe UI", 10),
            cursor="hand2"
        )

    def label(
        self,
        parent,
        text=None,
        variable=None,
        color=WHITE,
        size=11,
        bold=False
    ):
        return tk.Label(
            parent,
            text=text,
            textvariable=variable,
            bg=BG,
            fg=color,
            font=(
                "Segoe UI",
                size,
                "bold" if bold else "normal"
            )
        )

    def build_interface(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=20, pady=(15, 10))

        self.label(
            header,
            "ARIA",
            color=PURPLE,
            size=26,
            bold=True
        ).pack(side="left")

        self.label(
            header,
            "REFERENCE EDITOR / 1.1",
            color=MUTED,
            size=10
        ).pack(side="left", padx=15)

        for text, command in [
            ("Save as", self.save_as),
            ("Save JSON", self.save_reference),
            ("Open JSON", self.open_reference),
            ("Import audio", self.import_audio)
        ]:
            self.button(
                header, text, command
            ).pack(side="right", padx=3)

        information = tk.Frame(self.root, bg=BG)
        information.pack(fill="x", padx=20)

        self.label(
            information,
            variable=self.filename_var,
            size=13
        ).pack(anchor="w")

        details = tk.Frame(information, bg=BG)
        details.pack(fill="x", pady=(4, 10))

        self.label(
            details,
            variable=self.time_var,
            color=MUTED
        ).pack(side="left")

        self.label(
            details,
            variable=self.coverage_var,
            color=GREEN
        ).pack(side="right")

        self.wave_canvas = tk.Canvas(
            self.root,
            bg=PANEL,
            highlightthickness=0,
            height=170
        )

        self.wave_canvas.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=(0, 8)
        )

        self.timeline_canvas = tk.Canvas(
            self.root,
            bg=PANEL,
            highlightthickness=0,
            height=65
        )

        self.timeline_canvas.pack(
            fill="x",
            padx=20,
            pady=(0, 10)
        )

        controls = tk.Frame(self.root, bg=BG)
        controls.pack(fill="x", padx=20, pady=5)

        self.button(
            controls,
            "-5s",
            lambda: self.seek(
                self.current_position() - 5
            )
        ).pack(side="left", padx=2)

        self.button(
            controls,
            "-1s",
            lambda: self.seek(
                self.current_position() - 1
            )
        ).pack(side="left", padx=2)

        self.play_button = self.button(
            controls,
            "Play",
            self.toggle_play,
            PURPLE
        )

        self.play_button.pack(side="left", padx=2)

        self.button(
            controls,
            "+1s",
            lambda: self.seek(
                self.current_position() + 1
            )
        ).pack(side="left", padx=2)

        self.button(
            controls,
            "+5s",
            lambda: self.seek(
                self.current_position() + 5
            )
        ).pack(side="left", padx=2)

        speed_menu = ttk.Combobox(
            controls,
            textvariable=self.speed_var,
            values=["0.5x", "0.75x", "1x", "1.25x"],
            state="readonly",
            width=7
        )

        speed_menu.pack(side="left", padx=15)

        speed_menu.bind(
            "<<ComboboxSelected>>",
            lambda event: self.set_speed(
                float(self.speed_var.get().rstrip("x"))
            )
        )

        for text, command in [
            ("Zoom +", lambda: self.change_zoom(2)),
            ("Zoom -", lambda: self.change_zoom(0.5)),
            (">", lambda: self.scroll(1)),
            ("<", lambda: self.scroll(-1))
        ]:
            self.button(
                controls, text, command
            ).pack(side="right", padx=2)

        chord_panel = tk.Frame(self.root, bg=BG)
        chord_panel.pack(fill="x", padx=20, pady=8)

        for column in range(12):
            chord_panel.columnconfigure(
                column,
                weight=1,
                uniform="chords"
            )

        self.label(
            chord_panel,
            "MAJOR CHORDS",
            color=MUTED,
            size=10
        ).grid(
            row=0,
            column=0,
            columnspan=12,
            sticky="w",
            pady=(0, 4)
        )

        for column, chord in enumerate(NOTES):
            self.button(
                chord_panel,
                chord,
                lambda c=chord: self.add_marker(c)
            ).grid(
                row=1,
                column=column,
                sticky="ew",
                padx=2,
                pady=2
            )

        self.label(
            chord_panel,
            "MINOR CHORDS",
            color=MUTED,
            size=10
        ).grid(
            row=2,
            column=0,
            columnspan=12,
            sticky="w",
            pady=(10, 4)
        )

        for column, note in enumerate(NOTES):
            chord = note + "m"

            self.button(
                chord_panel,
                chord,
                lambda c=chord: self.add_marker(c)
            ).grid(
                row=3,
                column=column,
                sticky="ew",
                padx=2,
                pady=2
            )

        editing = tk.Frame(self.root, bg=BG)
        editing.pack(fill="x", padx=20, pady=8)

        for text, command, color in [
            ("N - No chord", lambda: self.add_marker("N"), "#4A4A58"),
            ("U - Unreviewed", lambda: self.add_marker("U"), "#353040"),
            ("Delete", self.delete_marker, SURFACE),
            ("Move to playhead", self.move_marker, SURFACE),
            ("Undo", self.undo, SURFACE),
            ("Deselect", self.deselect, SURFACE)
        ]:
            self.button(
                editing, text, command, color
            ).pack(side="left", padx=3)

        self.label(
            self.root,
            variable=self.selection_var,
            color=PURPLE
        ).pack(anchor="w", padx=20, pady=3)

        self.label(
            self.root,
            "Space: Play/Pause | Arrows: Seek | "
            "Shift+Arrows: Scroll | U: Unreviewed | "
            "Ctrl+Z: Undo | Ctrl+S: Save",
            color=MUTED,
            size=9
        ).pack(anchor="w", padx=20, pady=3)

        status_frame = tk.Frame(
            self.root,
            bg=PANEL
        )

        status_frame.pack(
            fill="x",
            side="bottom",
            pady=(8, 0)
        )

        tk.Label(
            status_frame,
            textvariable=self.status_var,
            bg=PANEL,
            fg=GREEN,
            anchor="w",
            font=("Segoe UI", 10),
            padx=20,
            pady=8
        ).pack(fill="x")

        self.wave_canvas.bind(
            "<Button-1>",
            self.wave_click
        )

        self.timeline_canvas.bind(
            "<Button-1>",
            self.timeline_click
        )

        self.wave_canvas.bind(
            "<MouseWheel>",
            self.mouse_zoom
        )

        self.timeline_canvas.bind(
            "<MouseWheel>",
            self.mouse_zoom
        )

        self.wave_canvas.bind(
            "<Configure>",
            lambda event: self.refresh()
        )

        self.timeline_canvas.bind(
            "<Configure>",
            lambda event: self.refresh()
        )

    def bind_controls(self):
        bindings = {
            "<space>": self.toggle_play,
            "<Left>": lambda: self.seek(
                self.current_position() - 0.25
            ),
            "<Right>": lambda: self.seek(
                self.current_position() + 0.25
            ),
            "<Shift-Left>": lambda: self.scroll(-1),
            "<Shift-Right>": lambda: self.scroll(1),
            "<Up>": lambda: self.change_zoom(2),
            "<Down>": lambda: self.change_zoom(0.5),
            "<Delete>": self.delete_marker,
            "<Escape>": self.deselect,
            "<Control-z>": self.undo,
            "<Control-s>": self.save_reference,
            "<Control-o>": self.open_reference,
            "<n>": lambda: self.add_marker("N"),
            "<u>": lambda: self.add_marker("U"),
            "<m>": self.move_marker
        }

        for sequence, command in bindings.items():
            self.root.bind(
                sequence,
                lambda event, c=command: self.key_action(c)
            )

        for note in "ABCDEFG":
            lower = note.lower()

            self.root.bind(
                f"<KeyPress-{lower}>",
                lambda event, c=note: self.key_action(
                    lambda: self.add_marker(c)
                )
            )

            self.root.bind(
                f"<KeyPress-{note}>",
                lambda event, c=note: self.key_action(
                    lambda: self.add_marker(c + "m")
                )
            )

            if note + "#" in NOTES:
                self.root.bind(
                    f"<Control-KeyPress-{lower}>",
                    lambda event, c=note: self.key_action(
                        lambda: self.add_marker(c + "#")
                    )
                )

                self.root.bind(
                    f"<Control-Shift-KeyPress-{note}>",
                    lambda event, c=note: self.key_action(
                        lambda: self.add_marker(c + "#m")
                    )
                )

    def key_action(self, command):
        command()
        return "break"

    def status(self, message):
        self.status_var.set(message)

    def error(self, message):
        self.status(message)

        messagebox.showerror(
            "ARIA Reference Editor",
            message,
            parent=self.root
        )

    def format_time(self, value):
        milliseconds = round(max(0, value) * 1000)
        minutes, remainder = divmod(milliseconds, 60000)
        seconds, ms = divmod(remainder, 1000)

        return f"{minutes:02d}:{seconds:02d}.{ms:03d}"

    def hash_file(self, path):
        digest = hashlib.sha256()

        with open(path, "rb") as file:
            for chunk in iter(
                lambda: file.read(65536), b""
            ):
                digest.update(chunk)

        return digest.hexdigest()

    def set_dirty(self, value=True):
        self.dirty = value

        self.root.title(
            "ARIA Reference Editor 1.1"
            + (" *" if value else "")
        )

    def confirm_discard(self):
        if not self.dirty:
            return True

        answer = messagebox.askyesnocancel(
            "Unsaved changes",
            "Save your changes before continuing?",
            parent=self.root
        )

        if answer is None:
            return False

        if answer:
            return self.save_reference()

        return True

    def choose_audio(self):
        return filedialog.askopenfilename(
            parent=self.root,
            title="Select audio",
            initialdir=str(BASE_DIR),
            filetypes=[
                ("Audio files", "*.mp3 *.wav *.flac *.ogg *.m4a"),
                ("All files", "*.*")
            ]
        )

    def load_audio_data(self, path):
        path = Path(path).resolve()

        audio, sr = librosa.load(
            str(path),
            sr=self.sr,
            mono=True
        )

        if len(audio) == 0:
            raise ValueError("Empty audio file.")

        return {
            "audio": audio,
            "path": path,
            "hash": self.hash_file(path),
            "duration": len(audio) / sr
        }

    def apply_audio_data(self, data):
        self.pause()

        self.audio = data["audio"]
        self.audio_path = data["path"]
        self.audio_hash = data["hash"]
        self.duration = data["duration"]

        self.reference_path = None
        self.position = 0.0
        self.view_start = 0.0
        self.zoom = 1.0

        self.speed = 1.0
        self.speed_var.set("1x")
        self.speed_cache = {1.0: self.audio}

        self.markers = []
        self.history = []
        self.selected = None

        self.wave_cache = None
        self.wave_cache_key = None

        self.filename_var.set(
            self.audio_path.stem
        )

        self.set_dirty(False)
        self.refresh()

    def import_audio(self):
        self.pause()

        if not self.confirm_discard():
            return

        path = self.choose_audio()

        if not path:
            return

        try:
            self.status("Loading audio...")
            self.root.update_idletasks()

            data = self.load_audio_data(path)
            self.apply_audio_data(data)

            self.status("Audio imported.")

        except Exception as error:
            self.error(str(error))

    def locate_audio(self, data, reference_path):
        expected_hash = data.get("sha256")
        filename = data.get("audio")
        candidates = []

        if (
            self.audio_path is not None
            and self.audio_hash == expected_hash
        ):
            return self.audio_path

        if data.get("audio_path"):
            candidates.append(
                Path(data["audio_path"])
            )

        if data.get("audio_relative_path"):
            candidates.append(
                reference_path.parent
                / data["audio_relative_path"]
            )

        if filename:
            filename = Path(filename).name

            candidates.extend([
                reference_path.parent / filename,
                BASE_DIR / filename,
                BASE_DIR / "songs" / filename
            ])

            songs_dir = BASE_DIR / "songs"

            if songs_dir.exists():
                candidates.extend(
                    songs_dir.rglob(filename)
                )

        checked = set()

        for candidate in candidates:
            try:
                candidate = candidate.resolve()

                if candidate in checked:
                    continue

                checked.add(candidate)

                if (
                    candidate.is_file()
                    and self.hash_file(candidate)
                    == expected_hash
                ):
                    return candidate

            except OSError:
                continue

        messagebox.showinfo(
            "Audio required",
            "The original audio could not be located. "
            "Select the corresponding audio file.",
            parent=self.root
        )

        while True:
            path = self.choose_audio()

            if not path:
                return None

            try:
                if self.hash_file(path) == expected_hash:
                    return Path(path)

                self.error(
                    "This is not the original audio file."
                )

            except Exception as error:
                self.error(str(error))

    def validate_markers(self, markers, duration):
        validated = []

        for marker in markers:
            start = float(marker["start"])
            chord = str(marker["chord"])

            if not np.isfinite(start):
                raise ValueError("Invalid marker timestamp.")

            if not 0 <= start < duration:
                raise ValueError("Marker outside audio duration.")

            if chord not in CHORDS:
                raise ValueError(f"Unsupported chord: {chord}")

            validated.append({
                "start": round(start, 4),
                "chord": chord
            })

        validated.sort(
            key=lambda item: item["start"]
        )

        for previous, current in zip(
            validated[:-1],
            validated[1:]
        ):
            if current["start"] <= previous["start"]:
                raise ValueError("Duplicate marker timestamps.")

        return validated

    def open_reference(self):
        self.pause()

        if not self.confirm_discard():
            return

        path = filedialog.askopenfilename(
            parent=self.root,
            title="Open reference",
            initialdir=str(REFERENCE_DIR),
            filetypes=[("JSON files", "*.json")]
        )

        if not path:
            return

        reference_path = Path(path).resolve()

        try:
            with reference_path.open(
                encoding="utf-8"
            ) as file:
                data = json.load(file)

            if not data.get("sha256"):
                raise ValueError(
                    "Reference does not contain an audio hash."
                )

            audio_path = self.locate_audio(
                data,
                reference_path
            )

            if audio_path is None:
                return

            self.status("Loading reference...")
            self.root.update_idletasks()

            audio_data = self.load_audio_data(
                audio_path
            )

            if audio_data["hash"] != data["sha256"]:
                raise ValueError("Audio hash mismatch.")

            source = data.get(
                "markers",
                data.get("chords", [])
            )

            markers = self.validate_markers(
                source,
                audio_data["duration"]
            )

            legacy = (
                data.get("editor_version") != "1.1"
            )

            if legacy and markers:
                last_start = markers[-1]["start"]

                messagebox.showwarning(
                    "Legacy reference",
                    "This reference was created by an older "
                    "editor. Its last chord may extend beyond "
                    "the annotated section. Verify the ending "
                    "and insert an Unreviewed marker where needed.",
                    parent=self.root
                )

            self.apply_audio_data(audio_data)

            self.markers = markers
            self.reference_path = reference_path

            self.set_dirty(False)
            self.refresh()

            self.status(
                f"Reference opened: {reference_path.name}"
            )

        except Exception as error:
            self.error(str(error))

    def current_position(self):
        if not self.playing:
            return self.position

        elapsed = (
            time.perf_counter() - self.play_started
        )

        return min(
            self.duration,
            self.play_origin + elapsed * self.speed
        )

    def pause(self):
        self.position = self.current_position()

        pygame.mixer.music.stop()

        self.playing = False

        if hasattr(self, "play_button"):
            self.play_button.configure(text="Play")

    def play(self):
        if self.audio is None:
            return

        if self.position >= self.duration:
            self.position = 0.0

        try:
            if self.speed not in self.speed_cache:
                self.status("Preparing playback speed...")
                self.root.update_idletasks()

                self.speed_cache[self.speed] = (
                    librosa.effects.time_stretch(
                        self.audio,
                        rate=self.speed
                    )
                )

            stretched = self.speed_cache[self.speed]

            offset = int(
                self.position / self.speed * self.sr
            )

            remaining = stretched[offset:]

            if len(remaining) == 0:
                return

            pygame.mixer.music.stop()
            pygame.mixer.music.unload()

            path = Path(self.temp.name) / "playback.wav"

            sf.write(
                str(path),
                remaining,
                self.sr,
                subtype="PCM_16"
            )

            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play()

            self.play_origin = self.position
            self.play_started = time.perf_counter()
            self.playing = True

            self.play_button.configure(text="Pause")
            self.status("Playing.")

        except Exception as error:
            self.playing = False
            self.error(str(error))

    def toggle_play(self):
        if self.playing:
            self.pause()
            self.status("Paused.")
        else:
            self.play()

    def seek(self, position):
        if self.audio is None:
            return

        resume = self.playing

        self.pause()

        self.position = float(np.clip(
            position,
            0,
            self.duration
        ))

        visible = self.visible_duration()

        if not (
            self.view_start
            <= self.position
            <= self.view_start + visible
        ):
            self.view_start = float(np.clip(
                self.position - visible / 2,
                0,
                max(0, self.duration - visible)
            ))

        self.refresh()

        if resume:
            self.play()

    def set_speed(self, speed):
        resume = self.playing

        self.pause()
        self.speed = speed

        if resume:
            self.play()

    def visible_duration(self):
        return self.duration / self.zoom

    def change_zoom(self, factor):
        if self.audio is None:
            return

        center = self.current_position()

        self.zoom = float(np.clip(
            self.zoom * factor,
            1,
            128
        ))

        visible = self.visible_duration()

        self.view_start = float(np.clip(
            center - visible / 2,
            0,
            max(0, self.duration - visible)
        ))

        self.refresh()

    def mouse_zoom(self, event):
        self.change_zoom(
            2 if event.delta > 0 else 0.5
        )

    def scroll(self, direction):
        visible = self.visible_duration()

        self.view_start = float(np.clip(
            self.view_start + direction * visible * 0.25,
            0,
            max(0, self.duration - visible)
        ))

        self.refresh()

    def remember(self):
        self.history.append([
            marker.copy()
            for marker in self.markers
        ])

        self.history = self.history[-100:]

    def undo(self):
        if not self.history:
            return

        self.markers = self.history.pop()
        self.selected = None

        self.set_dirty()
        self.refresh()
        self.status("Last edit undone.")

    def deselect(self):
        self.selected = None
        self.refresh()

    def add_marker(self, chord):
        if self.audio is None:
            return

        position = round(
            self.current_position(),
            4
        )

        if position >= self.duration:
            return

        self.remember()

        if self.selected is not None:
            self.markers[self.selected]["chord"] = chord

        else:
            existing = next(
                (
                    marker
                    for marker in self.markers
                    if abs(marker["start"] - position) < 0.025
                ),
                None
            )

            if existing is not None:
                existing["chord"] = chord

            else:
                self.markers.append({
                    "start": position,
                    "chord": chord
                })

                self.markers.sort(
                    key=lambda item: item["start"]
                )

        self.set_dirty()
        self.refresh()

        self.status(
            f"{chord} marked at "
            f"{self.format_time(position)}."
        )

    def delete_marker(self):
        if self.selected is None:
            return

        self.remember()

        self.markers.pop(self.selected)
        self.selected = None

        self.set_dirty()
        self.refresh()

        self.status("Marker deleted.")

    def move_marker(self):
        if self.selected is None:
            return

        position = round(
            self.current_position(),
            4
        )

        if position >= self.duration:
            return

        for index, marker in enumerate(self.markers):
            if (
                index != self.selected
                and abs(marker["start"] - position) < 0.025
            ):
                self.error(
                    "Another marker already exists here."
                )
                return

        self.remember()

        marker = self.markers[self.selected]
        marker["start"] = position

        self.markers.sort(
            key=lambda item: item["start"]
        )

        self.selected = self.markers.index(marker)

        self.set_dirty()
        self.refresh()

        self.status("Marker moved.")

    def build_segments(self):
        if self.audio is None:
            return []

        markers = [
            marker.copy()
            for marker in self.markers
        ]

        if not markers or markers[0]["start"] > 0:
            markers.insert(0, {
                "start": 0.0,
                "chord": "U"
            })

        segments = []

        for index, marker in enumerate(markers):
            end = (
                markers[index + 1]["start"]
                if index + 1 < len(markers)
                else self.duration
            )

            if end <= marker["start"]:
                continue

            segments.append({
                "start": round(marker["start"], 4),
                "end": round(end, 4),
                "chord": marker["chord"],
                "reviewed": marker["chord"] != "U"
            })

        return segments

    def reviewed_duration(self):
        return sum(
            segment["end"] - segment["start"]
            for segment in self.build_segments()
            if segment["reviewed"]
        )

    def save_as(self):
        return self.save_reference(force_dialog=True)

    def save_reference(self, force_dialog=False):
        self.pause()

        if self.audio is None:
            self.error("No audio loaded.")
            return False

        if self.reference_path is None or force_dialog:
            path = filedialog.asksaveasfilename(
                parent=self.root,
                title="Save reference",
                initialdir=str(REFERENCE_DIR),
                initialfile=(
                    self.audio_path.stem
                    + "_reference.json"
                ),
                defaultextension=".json",
                filetypes=[("JSON files", "*.json")]
            )

            if not path:
                return False

            target = Path(path).resolve()

        else:
            target = self.reference_path

        segments = self.build_segments()

        reviewed_duration = self.reviewed_duration()

        coverage = (
            reviewed_duration / self.duration * 100
            if self.duration > 0
            else 0.0
        )

        try:
            relative_path = str(
                self.audio_path.relative_to(
                    target.parent
                )
            )
        except ValueError:
            relative_path = None

        result = {
            "schema_version": 2,
            "editor_version": "1.1",
            "name": self.audio_path.stem,
            "audio": self.audio_path.name,
            "audio_path": str(self.audio_path),
            "audio_relative_path": relative_path,
            "sha256": self.audio_hash,
            "sample_rate": self.sr,
            "duration": round(self.duration, 4),
            "bpm": None,
            "time_signature": None,
            "beats": [],
            "reference_type": "manual",
            "complete": all(
                segment["reviewed"]
                for segment in segments
            ),
            "reviewed": False,
            "reviewed_duration": round(
                reviewed_duration,
                4
            ),
            "reviewed_percentage": round(
                coverage,
                4
            ),
            "markers": self.markers,
            "segments": segments,
            "chords": [
                {
                    "start": segment["start"],
                    "end": segment["end"],
                    "chord": segment["chord"]
                }
                for segment in segments
                if segment["reviewed"]
            ]
        }

        try:
            temporary = target.with_suffix(".json.tmp")

            with temporary.open(
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    result,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            temporary.replace(target)

            self.reference_path = target
            self.set_dirty(False)

            self.status(f"Saved: {target.name}")

            return True

        except Exception as error:
            self.error(str(error))
            return False

    def time_to_x(self, timestamp, width):
        visible = max(
            self.visible_duration(),
            0.000001
        )

        return (
            (timestamp - self.view_start)
            / visible
            * width
        )

    def x_to_time(self, x, width):
        return float(np.clip(
            self.view_start
            + x / max(width, 1)
            * self.visible_duration(),
            0,
            self.duration
        ))

    def wave_click(self, event):
        self.selected = None

        self.seek(
            self.x_to_time(
                event.x,
                self.wave_canvas.winfo_width()
            )
        )

    def timeline_click(self, event):
        timestamp = self.x_to_time(
            event.x,
            self.timeline_canvas.winfo_width()
        )

        self.selected = None

        for index, marker in enumerate(self.markers):
            end = (
                self.markers[index + 1]["start"]
                if index + 1 < len(self.markers)
                else self.duration
            )

            if marker["start"] <= timestamp < end:
                self.selected = index
                self.seek(marker["start"])
                return

        self.seek(timestamp)

    def waveform_peaks(self, width):
        key = (
            self.audio_hash,
            width,
            round(self.view_start, 4),
            round(self.visible_duration(), 4)
        )

        if key == self.wave_cache_key:
            return self.wave_cache

        start = int(self.view_start * self.sr)

        end = min(
            len(self.audio),
            int(
                (self.view_start + self.visible_duration())
                * self.sr
            )
        )

        samples = self.audio[start:end]

        if len(samples) == 0:
            return np.zeros(width)

        edges = np.linspace(
            0,
            len(samples),
            width + 1
        ).astype(int)

        peaks = np.zeros(width)

        for index in range(width):
            chunk = samples[
                edges[index]:
                max(edges[index] + 1, edges[index + 1])
            ]

            if len(chunk):
                peaks[index] = min(
                    1,
                    float(np.max(np.abs(chunk)))
                )

        self.wave_cache_key = key
        self.wave_cache = peaks

        return peaks

    def draw_waveform(self):
        canvas = self.wave_canvas

        canvas.delete("all")

        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)

        if self.audio is None:
            canvas.create_text(
                width / 2,
                height / 2,
                text="NO AUDIO LOADED",
                fill=MUTED,
                font=("Segoe UI", 12)
            )
            return

        peaks = self.waveform_peaks(width)

        center = (height - 20) / 2

        for index, peak in enumerate(peaks):
            amplitude = peak * center * 0.94

            canvas.create_line(
                index,
                center - amplitude,
                index,
                center + amplitude,
                fill="#684B8A"
            )

        for index in range(10):
            fraction = index / 10

            x = width * fraction

            timestamp = (
                self.view_start
                + self.visible_duration() * fraction
            )

            canvas.create_line(
                x, 0, x, height,
                fill="#393345"
            )

            canvas.create_text(
                x + 4,
                height - 10,
                text=self.format_time(timestamp)[:8],
                anchor="w",
                fill=MUTED,
                font=("Segoe UI", 8)
            )

        self.draw_playhead()

    def draw_timeline(self):
        canvas = self.timeline_canvas

        canvas.delete("all")

        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)

        if self.audio is None:
            return

        for segment in self.build_segments():
            x1 = self.time_to_x(
                segment["start"],
                width
            )

            x2 = self.time_to_x(
                segment["end"],
                width
            )

            if x2 < 0 or x1 > width:
                continue

            left = max(0, x1)
            right = min(width, x2)

            chord = segment["chord"]

            if chord == "U":
                color = "#242130"
                label = "Unreviewed"
            elif chord == "N":
                color = "#4A4A58"
                label = "N"
            elif chord.endswith("m"):
                color = "#4A2A6E"
                label = chord
            else:
                color = "#305E51"
                label = chord

            selected = (
                self.selected is not None
                and abs(
                    self.markers[self.selected]["start"]
                    - segment["start"]
                ) < 0.0001
            )

            canvas.create_rectangle(
                left,
                5,
                max(left + 1, right - 1),
                height - 5,
                fill=color,
                outline=WHITE if selected else PANEL,
                width=2 if selected else 1
            )

            if right - left > 28:
                canvas.create_text(
                    left + 7,
                    height / 2,
                    text=label,
                    fill=WHITE,
                    anchor="w",
                    font=("Segoe UI", 10)
                )

            if chord == "U" and right - left > 15:
                for x in range(
                    int(left) + 8,
                    int(right),
                    12
                ):
                    canvas.create_line(
                        x, height - 10,
                        min(x + 6, right), height - 4,
                        fill="#494353"
                    )

        self.draw_playhead()

    def draw_playhead(self):
        position = self.current_position()

        for canvas in [
            self.wave_canvas,
            self.timeline_canvas
        ]:
            canvas.delete("playhead")

            if self.audio is None:
                continue

            width = canvas.winfo_width()

            x = self.time_to_x(
                position,
                width
            )

            if 0 <= x <= width:
                canvas.create_line(
                    x,
                    0,
                    x,
                    canvas.winfo_height(),
                    fill=WHITE,
                    width=2,
                    tags="playhead"
                )

    def update_information(self):
        position = self.current_position()

        self.time_var.set(
            f"{self.format_time(position)} / "
            f"{self.format_time(self.duration)}"
        )

        coverage = (
            self.reviewed_duration()
            / self.duration * 100
            if self.duration > 0
            else 0
        )

        self.coverage_var.set(
            f"{len(self.markers)} markers | "
            f"Annotated: {coverage:.2f}%"
        )

        if self.selected is None:
            self.selection_var.set(
                "No marker selected"
            )

        else:
            marker = self.markers[self.selected]

            self.selection_var.set(
                f"Selected: {marker['chord']} @ "
                f"{self.format_time(marker['start'])}"
            )

    def refresh(self):
        self.draw_waveform()
        self.draw_timeline()
        self.update_information()

    def tick(self):
        if self.playing:
            position = self.current_position()

            if (
                position >= self.duration
                or not pygame.mixer.music.get_busy()
            ):
                self.pause()

            elif self.zoom > 1:
                visible = self.visible_duration()

                if position > self.view_start + visible * 0.95:
                    self.view_start = min(
                        position - visible * 0.1,
                        self.duration - visible
                    )

                    self.refresh()

        self.draw_playhead()

        self.time_var.set(
            f"{self.format_time(self.current_position())} / "
            f"{self.format_time(self.duration)}"
        )

        self.root.after(33, self.tick)

    def close(self):
        self.pause()

        if not self.confirm_discard():
            return

        pygame.mixer.music.unload()
        pygame.mixer.quit()

        self.temp.cleanup()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    ReferenceEditor().run()
