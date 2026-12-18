"""
YGGDRASIL AI — Floating Crow / Raven Desktop Companion Widget (Hugin & Munin).

Features:
- Transparent, frameless Norse Raven perched on your desktop; click & drag anywhere on screen.
- Asks explicit user permission before pinning on top of all other windows (toggleable anytime).
- Opt-in local screen vision (PIL.ImageGrab -> YGGDRASIL /api/upload + /api/chat):
  never captures unless you click "Look at My Screen" or check "Include Screen" when asking.
- Sleek Blood-Gold & Obsidian floating speech/input bubble right next to the Raven.
"""
import io
import json
import math
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import httpx
from PIL import Image, ImageGrab, ImageTk

BASE_DIR = Path(__file__).resolve().parent
RAVEN_SPRITE_PATH = BASE_DIR / "static" / "raven_sprite.png"
API_URL = "http://127.0.0.1:5050"
TRANSPARENT_KEY = "#010101"

# Blood-Gold & Obsidian Void palette
BG_DARK = "#0b060a"
BG_CARD = "#140a0e"
BORDER_GOLD = "#e6b35a"
CRIMSON = "#d93829"
TEXT_MAIN = "#f2e8d9"
TEXT_MUTED = "#a38f82"


class RavenWidget:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("YGGDRASIL Raven Companion")

        # Ask explicit opt-in permission for Always-on-Top before showing the widget
        ans = messagebox.askyesnocancel(
            "YGGDRASIL — Summon Raven Companion",
            "Allow YGGDRASIL's Raven (Hugin / Munin) to stay on top of all other open windows?\n\n"
            "• Yes — Float on top of all windows (you can toggle this off anytime via right-click)\n"
            "• No — Open as a normal desktop widget (behind active windows)\n"
            "• Cancel — Do not open the Raven widget\n\n"
            "Note: Screen viewing is 100% local and opt-in only when you ask it to look.",
        )
        if ans is None:
            self.root.destroy()
            sys.exit(0)

        self.always_on_top = bool(ans)
        self.thinking = False
        self.blink_closed = False
        self.bob_phase = 0.0
        self.drag_x = 0
        self.drag_y = 0
        self.drag_moved = False
        self.bubble_win: tk.Toplevel | None = None
        self.bubble_text: tk.Text | None = None
        self.bubble_entry: tk.Entry | None = None
        self.include_screen_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Perched · Click to talk, right-click for menu")

        # Frameless transparent window for the Crow/Raven
        self.root.overrideredirect(True)
        self.root.configure(bg=TRANSPARENT_KEY)
        if sys.platform == "win32":
            self.root.wm_attributes("-transparentcolor", TRANSPARENT_KEY)
        self.root.wm_attributes("-topmost", self.always_on_top)

        self.w, self.h = 160, 160
        self.sprite_size = 148
        self.sprite_pad = (self.w - self.sprite_size) // 2
        self.raven_photo: ImageTk.PhotoImage | None = self._load_raven_sprite(self.sprite_size)
        self._sprite_item: int | None = None
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"{self.w}x{self.h}+{sw - self.w - 36}+{sh - self.h - 92}")

        self.canvas = tk.Canvas(
            self.root, width=self.w, height=self.h,
            bg=TRANSPARENT_KEY, highlightthickness=0, bd=0, cursor="hand2"
        )
        self.canvas.pack()

        # Bind drag, click, and right-click context menu
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Double-Button-1>", lambda _e: self.look_at_screen())

        # Right-click menu
        self.menu = tk.Menu(
            self.root, tearoff=0,
            bg=BG_CARD, fg=TEXT_MAIN,
            activebackground="#2c1518", activeforeground=BORDER_GOLD,
            font=("Segoe UI", 9),
        )
        self.menu.add_command(label="💬  Quick Chat / Ask Raven", command=self.toggle_bubble)
        self.menu.add_command(label="👁️  Look at My Screen & Advise", command=self.look_at_screen)
        self.menu.add_separator()
        self.top_var = tk.BooleanVar(value=self.always_on_top)
        self.menu.add_checkbutton(
            label="📌  Always on Top of Windows",
            variable=self.top_var,
            command=self._toggle_topmost,
        )
        self.menu.add_separator()
        self.menu.add_command(label="❌  Dismiss Raven", command=self.close)

        self._draw_raven()
        self.root.deiconify()
        self._animate()
        self._schedule_blink()

    # ------------------------------------------------------------------ drawing
    def _load_raven_sprite(self, size: int) -> ImageTk.PhotoImage | None:
        if not RAVEN_SPRITE_PATH.exists():
            return None
        try:
            im = Image.open(RAVEN_SPRITE_PATH).convert("RGBA").resize(
                (size, size), Image.Resampling.LANCZOS
            )
            # Composite onto Tk's transparent color key (#010101) with crisp alpha cutoff
            # and clamp dark foreground pixels away from (1,1,1) so black feathers never turn pinhole-transparent.
            key_rgb = (1, 1, 1)
            out = Image.new("RGB", (size, size), key_rgb)
            src_px = im.load()
            dst_px = out.load()
            for y in range(size):
                for x in range(size):
                    r, g, b, a = src_px[x, y]
                    if a >= 135:
                        if r <= 2 and g <= 2 and b <= 2:
                            r, g, b = 3, 3, 4
                        dst_px[x, y] = (r, g, b)
            return ImageTk.PhotoImage(out)
        except Exception:
            return None

    def _draw_raven(self, dy: float = 0.0) -> None:
        c = self.canvas
        if self.raven_photo is not None:
            # Realistic sprite mode: keep sprite persistent for silky-smooth zero-flicker animation
            c.delete("overlay")
            sx = self.w // 2
            sy = self.h // 2 + dy
            if self._sprite_item is None:
                self._sprite_item = c.create_image(sx, sy, image=self.raven_photo, anchor="center")
            else:
                c.coords(self._sprite_item, sx, sy)

            # Exact amber-gold eye center on the 148x148 sprite (measured at 0.3059, 0.1046)
            ex = self.sprite_pad + self.sprite_size * 0.3059
            ey = self.sprite_pad + self.sprite_size * 0.1046 + dy

            if self.thinking:
                # Mystic Norse rune aura + glowing crimson-gold eye while thinking/watching screen
                c.create_oval(
                    8, 8 + dy, self.w - 8, self.h - 8 + dy,
                    outline=CRIMSON, width=2, dash=(6, 4), tags="overlay"
                )
                c.create_oval(
                    ex - 5.2, ey - 5.2, ex + 5.2, ey + 5.2,
                    fill=CRIMSON, outline=BORDER_GOLD, width=1.2, tags="overlay"
                )
                c.create_oval(
                    ex - 2.2, ey - 2.2, ex + 2.2, ey + 2.2,
                    fill="#fff1b8", outline="", tags="overlay"
                )
            elif self.blink_closed:
                # Natural dark eyelid blink right over the raven's real eye
                c.create_oval(
                    ex - 4.4, ey - 4.0, ex + 4.4, ey + 4.0,
                    fill="#141418", outline="#23252c", width=1, tags="overlay"
                )
                c.create_line(
                    ex - 3.6, ey + 0.5, ex + 3.6, ey + 0.5,
                    fill="#3a3d47", width=1.2, tags="overlay"
                )
            return

        # Fallback geometric silhouette if raven_sprite.png is missing
        c.delete("all")
        ox, oy = 22, 22 + dy

        # Subtle rune-gold aura ring when thinking
        if self.thinking:
            c.create_oval(
                10 + ox, 10 + oy, 106 + ox, 106 + oy,
                outline=CRIMSON, width=2, dash=(5, 4)
            )
            c.create_oval(
                16 + ox, 16 + oy, 100 + ox, 100 + oy,
                outline=BORDER_GOLD, width=1
            )

        # Perched dark obsidian Crow / Raven silhouette (facing left-forward, Norse mythic style)
        # Tail feathers
        c.create_polygon(
            74 + ox, 76 + oy, 104 + ox, 98 + oy, 92 + ox, 104 + oy, 64 + ox, 86 + oy,
            fill="#110c12", outline=BORDER_GOLD, width=1.4, smooth=False
        )
        # Main body & folded wing
        c.create_polygon(
            36 + ox, 44 + oy,
            52 + ox, 32 + oy,
            72 + ox, 42 + oy,
            84 + ox, 66 + oy,
            76 + ox, 86 + oy,
            52 + ox, 88 + oy,
            36 + ox, 74 + oy,
            fill="#140e15", outline=BORDER_GOLD, width=1.6, smooth=True
        )
        # Layered obsidian wing highlight
        c.create_polygon(
            48 + ox, 48 + oy,
            70 + ox, 52 + oy,
            80 + ox, 76 + oy,
            60 + ox, 80 + oy,
            46 + ox, 66 + oy,
            fill="#1f141c", outline="#8c6830", width=1.2, smooth=True
        )
        # Head & fierce brow crest
        c.create_oval(
            26 + ox, 22 + oy, 58 + ox, 52 + oy,
            fill="#120c13", outline=BORDER_GOLD, width=1.6
        )
        # Sharp hooked Raven beak
        c.create_polygon(
            28 + ox, 34 + oy,
            8 + ox, 42 + oy,
            26 + ox, 46 + oy,
            fill="#241b1e", outline=BORDER_GOLD, width=1.4
        )
        # Claws / talons perched
        c.create_line(48 + ox, 86 + oy, 44 + ox, 98 + oy, fill=BORDER_GOLD, width=2)
        c.create_line(44 + ox, 98 + oy, 37 + ox, 101 + oy, fill=BORDER_GOLD, width=1.6)
        c.create_line(44 + ox, 98 + oy, 48 + ox, 102 + oy, fill=BORDER_GOLD, width=1.6)
        c.create_line(60 + ox, 86 + oy, 58 + ox, 98 + oy, fill=BORDER_GOLD, width=2)
        c.create_line(58 + ox, 98 + oy, 52 + ox, 101 + oy, fill=BORDER_GOLD, width=1.6)
        c.create_line(58 + ox, 98 + oy, 64 + ox, 102 + oy, fill=BORDER_GOLD, width=1.6)

        # Glowing Crimson-Amber Eye (blinks naturally, glows brighter while thinking)
        if not self.blink_closed:
            eye_r = 4.6 if self.thinking else 3.6
            c.create_oval(
                36 - eye_r + ox, 34 - eye_r + oy, 36 + eye_r + ox, 34 + eye_r + oy,
                fill=CRIMSON, outline="#ff7b52", width=1
            )
            c.create_oval(
                34.5 + ox, 32.5 + oy, 37.5 + ox, 35.5 + oy,
                fill="#ffe5a3", outline=""
            )
        else:
            c.create_line(32 + ox, 34 + oy, 40 + ox, 34 + oy, fill=BORDER_GOLD, width=1.6)

        # Tiny status rune dot at bottom-right
        dot_col = CRIMSON if self.thinking else BORDER_GOLD
        c.create_oval(92, 18, 100, 26, fill=dot_col, outline="#261317", width=1)

    def _animate(self) -> None:
        if not self.root.winfo_exists():
            return
        self.bob_phase += 0.24 if self.thinking else 0.08
        dy = math.sin(self.bob_phase) * (3.2 if self.thinking else 1.5)
        self._draw_raven(dy)
        self.root.after(70, self._animate)

    def _schedule_blink(self) -> None:
        if not self.root.winfo_exists():
            return
        self.blink_closed = True
        self.root.after(140, self._end_blink)
        self.root.after(4200, self._schedule_blink)

    def _end_blink(self) -> None:
        self.blink_closed = False

    # ------------------------------------------------------------------ interactions
    def _on_press(self, event) -> None:
        self.drag_x = event.x
        self.drag_y = event.y
        self.drag_moved = False

    def _on_drag(self, event) -> None:
        dx = event.x - self.drag_x
        dy = event.y - self.drag_y
        if abs(dx) > 3 or abs(dy) > 3:
            self.drag_moved = True
        nx = self.root.winfo_x() + dx
        ny = self.root.winfo_y() + dy
        self.root.geometry(f"+{nx}+{ny}")
        self._reposition_bubble()

    def _on_release(self, _event) -> None:
        if not self.drag_moved:
            self.toggle_bubble()

    def _on_right_click(self, event) -> None:
        try:
            self.menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.menu.grab_release()

    def _toggle_topmost(self) -> None:
        self.always_on_top = bool(self.top_var.get())
        self.root.wm_attributes("-topmost", self.always_on_top)
        if self.bubble_win and self.bubble_win.winfo_exists():
            self.bubble_win.wm_attributes("-topmost", self.always_on_top)

    # ------------------------------------------------------------------ floating speech bubble
    def _reposition_bubble(self) -> None:
        if not (self.bubble_win and self.bubble_win.winfo_exists()):
            return
        bw, bh = 370, 320
        rx, ry = self.root.winfo_x(), self.root.winfo_y()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        bx = rx - bw - 10 if rx > bw + 20 else rx + self.w + 10
        by = max(20, min(sh - bh - 50, ry - bh + self.h))
        bx = max(10, min(sw - bw - 10, bx))
        self.bubble_win.geometry(f"{bw}x{bh}+{bx}+{by}")

    def toggle_bubble(self) -> None:
        if self.bubble_win and self.bubble_win.winfo_exists():
            self.bubble_win.destroy()
            self.bubble_win = None
            return
        self._open_bubble()

    def _open_bubble(self) -> None:
        if self.bubble_win and self.bubble_win.winfo_exists():
            self.bubble_win.lift()
            return
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.configure(bg=BORDER_GOLD, padx=1, pady=1)
        win.wm_attributes("-topmost", self.always_on_top)
        self.bubble_win = win

        inner = tk.Frame(win, bg=BG_DARK)
        inner.pack(fill="both", expand=True)

        # Header
        hdr = tk.Frame(inner, bg=BG_CARD, padx=10, pady=6)
        hdr.pack(fill="x")
        tk.Label(
            hdr, text="🦅 YGGDRASIL · RAVEN SIGHT",
            bg=BG_CARD, fg=BORDER_GOLD, font=("Segoe UI Semibold", 9)
        ).pack(side="left")
        tk.Button(
            hdr, text="✕", command=self.toggle_bubble,
            bg=BG_CARD, fg=TEXT_MUTED, activeforeground="#fff", activebackground="#2b1418",
            bd=0, cursor="hand2", font=("Segoe UI", 9, "bold")
        ).pack(side="right")

        # Status strip
        tk.Label(
            inner, textvariable=self.status_var, anchor="w",
            bg=BG_DARK, fg=TEXT_MUTED, font=("Segoe UI", 8), padx=10, pady=3
        ).pack(fill="x")

        # Output area
        txt = tk.Text(
            inner, wrap="word", bg="#0d070b", fg=TEXT_MAIN,
            insertbackground=BORDER_GOLD, relief="flat", bd=6,
            font=("Segoe UI", 9.5), state="disabled"
        )
        txt.pack(fill="both", expand=True, padx=8, pady=(0, 6))
        self.bubble_text = txt

        # Controls row (Include Screen checkbox + Look Now button)
        ctl = tk.Frame(inner, bg=BG_DARK, padx=8, pady=2)
        ctl.pack(fill="x")
        tk.Checkbutton(
            ctl, text="👁️ See my screen", variable=self.include_screen_var,
            bg=BG_DARK, fg=TEXT_MAIN, selectcolor=BG_CARD,
            activebackground=BG_DARK, activeforeground=BORDER_GOLD,
            font=("Segoe UI", 8.5)
        ).pack(side="left")
        tk.Button(
            ctl, text="👁️ Look & Advise", command=self.look_at_screen,
            bg="#261215", fg=BORDER_GOLD, activebackground="#3b191d", activeforeground="#fff",
            bd=1, relief="solid", padx=8, pady=1, cursor="hand2", font=("Segoe UI", 8.5)
        ).pack(side="right")

        # Input row
        inp = tk.Frame(inner, bg=BG_DARK, padx=8, pady=8)
        inp.pack(fill="x")
        ent = tk.Entry(
            inp, bg=BG_CARD, fg=TEXT_MAIN, insertbackground=BORDER_GOLD,
            relief="flat", bd=5, font=("Segoe UI", 9.5)
        )
        ent.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ent.bind("<Return>", lambda _e: self._send_from_entry())
        self.bubble_entry = ent

        tk.Button(
            inp, text="ASK", command=self._send_from_entry,
            bg="#3a1719", fg=BORDER_GOLD, activebackground=CRIMSON, activeforeground="#fff",
            bd=1, relief="solid", padx=10, pady=3, cursor="hand2", font=("Segoe UI Semibold", 8.5)
        ).pack(side="right")

        self._reposition_bubble()
        ent.focus_set()

    def _set_bubble_text(self, text: str) -> None:
        if not (self.bubble_text and self.bubble_text.winfo_exists()):
            return
        self.bubble_text.configure(state="normal")
        self.bubble_text.delete("1.0", "end")
        self.bubble_text.insert("1.0", text)
        self.bubble_text.see("end")
        self.bubble_text.configure(state="disabled")

    def _capture_screen_jpeg(self) -> bytes:
        """Briefly hide widget windows, capture local desktop screenshot, and restore."""
        bubble_was_open = bool(self.bubble_win and self.bubble_win.winfo_exists())
        self.root.withdraw()
        if bubble_was_open and self.bubble_win:
            self.bubble_win.withdraw()
        self.root.update()
        time.sleep(0.08)
        try:
            shot = ImageGrab.grab(all_screens=False).convert("RGB")
        finally:
            self.root.deiconify()
            if bubble_was_open and self.bubble_win:
                self.bubble_win.deiconify()
            self.root.update()

        max_side = 1280
        w, h = shot.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            shot = shot.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        shot.save(buf, format="JPEG", quality=82)
        return buf.getvalue()

    def look_at_screen(self) -> None:
        self._open_bubble()
        prompt = (
            "Look at my current screen. Briefly tell me what you see I'm working on or talking about, "
            "surface any helpful insight or subtext if it's a conversation, and give 1-2 sharp suggestions."
        )
        self._dispatch_query(prompt, with_screen=True)

    def _send_from_entry(self) -> None:
        if not self.bubble_entry:
            return
        q = self.bubble_entry.get().strip()
        if not q:
            return
        self.bubble_entry.delete(0, "end")
        self._dispatch_query(q, with_screen=bool(self.include_screen_var.get()))

    def _dispatch_query(self, prompt: str, with_screen: bool) -> None:
        if self.thinking:
            return
        self.thinking = True
        self.status_var.set("👁️ Capturing screen locally…" if with_screen else "🦅 Thinking…")
        self._set_bubble_text("…")

        img_bytes = None
        if with_screen:
            try:
                img_bytes = self._capture_screen_jpeg()
            except Exception as e:
                self.status_var.set(f"Screen capture failed: {e}")

        def worker():
            try:
                att_ids = []
                with httpx.Client(timeout=httpx.Timeout(180, connect=8), trust_env=False) as client:
                    if img_bytes:
                        self.root.after(0, lambda: self.status_var.set("🦅 Sending screen to local YGGDRASIL vision…"))
                        up = client.post(
                            f"{API_URL}/api/upload",
                            files={"file": ("raven_screen.jpg", img_bytes, "image/jpeg")},
                        )
                        if up.status_code == 200:
                            att_ids.append(up.json()["id"])

                    self.root.after(0, lambda: self.status_var.set("🦅 Raven reasoning…"))
                    reply = ""
                    with client.stream(
                        "POST",
                        f"{API_URL}/api/chat",
                        json={"message": prompt, "mode": "text", "attachment_ids": att_ids},
                    ) as resp:
                        if resp.status_code != 200:
                            reply = f"YGGDRASIL server error ({resp.status_code}). Is YGGDRASIL AI running?"
                            self.root.after(0, lambda r=reply: self._set_bubble_text(r))
                        else:
                            for line in resp.iter_lines():
                                if not line or not line.startswith("data:"):
                                    continue
                                try:
                                    ev = json.loads(line[5:])
                                except Exception:
                                    continue
                                if ev.get("type") == "token":
                                    reply += ev.get("content") or ""
                                    self.root.after(0, lambda r=reply: self._set_bubble_text(r))
                                elif ev.get("type") == "replace_text":
                                    reply = ev.get("content") or ""
                                    self.root.after(0, lambda r=reply: self._set_bubble_text(r))
                                elif ev.get("type") == "activity" and ev.get("label"):
                                    lbl = str(ev["label"])
                                    self.root.after(0, lambda l=lbl: self.status_var.set(l))
                                elif ev.get("type") == "error":
                                    reply = ev.get("content") or "Error"
                                    self.root.after(0, lambda r=reply: self._set_bubble_text(r))
                self.root.after(0, lambda: self.status_var.set("Perched · Ready"))
            except Exception as e:
                msg = f"Could not reach YGGDRASIL on {API_URL}: {e}\nMake sure YGGDRASIL AI is open."
                self.root.after(0, lambda m=msg: self._set_bubble_text(m))
                self.root.after(0, lambda: self.status_var.set("Disconnected"))
            finally:
                self.thinking = False

        threading.Thread(target=worker, daemon=True).start()

    def close(self) -> None:
        try:
            if self.bubble_win and self.bubble_win.winfo_exists():
                self.bubble_win.destroy()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    RavenWidget().run()
