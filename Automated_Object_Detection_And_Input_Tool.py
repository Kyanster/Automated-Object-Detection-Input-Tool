import tkinter as tk
from tkinter import messagebox
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import mss
import pyautogui


pyautogui.FAILSAFE = True


@dataclass
class ROI:
    left: int
    top: int
    width: int
    height: int


class RegionSelector(tk.Toplevel):
    def __init__(self, master, title_text="Select Region"):
        super().__init__(master)
        self.withdraw()
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", 0.25)
        self.configure(bg="black")
        self.title_text = title_text

        self.canvas = tk.Canvas(self, cursor="cross", bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.start_x = None
        self.start_y = None
        self.rect = None
        self.result = None

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.bind("<Escape>", lambda e: self.cancel())

    def show(self):
        self.update_idletasks()
        width = self.winfo_screenwidth()
        height = self.winfo_screenheight()
        self.geometry(f"{width}x{height}+0+0")
        self.deiconify()
        self.lift()
        self.grab_set()

        label = tk.Label(self.canvas, text=self.title_text, bg="#111111", fg="white", font=("Segoe UI", 16, "bold"))
        label.place(x=20, y=20)
        hint = tk.Label(self.canvas, text="Drag to select. Press Esc to cancel.", bg="#111111", fg="#9fd8ff", font=("Segoe UI", 11))
        hint.place(x=20, y=54)

        self.wait_window()
        return self.result

    def on_press(self, event):
        self.start_x = event.x
        self.start_y = event.y
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(self.start_x, self.start_y, self.start_x, self.start_y, outline="lime", width=2)

    def on_drag(self, event):
        if self.rect:
            self.canvas.coords(self.rect, self.start_x, self.start_y, event.x, event.y)

    def on_release(self, event):
        x1, y1 = self.start_x, self.start_y
        x2, y2 = event.x, event.y
        left = min(x1, x2)
        top = min(y1, y2)
        width = abs(x2 - x1)
        height = abs(y2 - y1)

        if width < 12 or height < 12:
            messagebox.showwarning("Selection too small", "Please select a larger region.")
            return

        self.result = ROI(left, top, width, height)
        self.destroy()

    def cancel(self):
        self.result = None
        self.destroy()


class ReviewAutomationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Automated Object Detection & Input Tool")
        self.root.geometry("1040x700")
        self.root.minsize(860, 560)
        self.root.configure(bg="#111315")

        self.video_roi = None
        self.button_panel_roi = None
        self.play_button_roi = None
        self.done_button_roi = None
        self.next_button_roi = None

        self.phase2_yes_roi = None
        self.phase2_no_roi = None
        self.phase2_done_roi = None

        self.running = False
        self.thread = None
        self.last_frame = None
        self.pending_phase = 1
        self.phase1_motion_seen = False
        self.phase2_motion_seen = False
        self.phase2_fish_seen = False
        self.phase1_positive_frames = 0
        self.phase2_positive_frames = 0
        self.phase1_peak_motion_ratio = 0.0
        self.phase2_peak_motion_ratio = 0.0
        self.phase2_fish_yes_seconds = 0.0
        self.phase2_fish_yes_streak_seconds = 0.0
        self.phase2_fish_yes_required_seconds = 1.0
        self.phase2_yes_armed = False
        self._phase2_last_sample_time = None
        self._phase2_threshold_logged = False

        self.template_yes = None
        self.template_no = None
        self.template_next_phase1 = None
        self.template_done_phase1 = None
        self.template_yes_phase2 = None
        self.template_no_phase2 = None
        self.template_next_phase2 = None
        self.template_done_phase2 = None
        self.template_done_phase3 = None

        self.status_lines = []
        self.suggested_label = None

        self.phase1_clicked = False
        self.phase2_clicked = False
        self.last_yes_match = None
        self.last_no_match = None

        self._phase1_start_time = None
        self._phase2_start_time = None
        self._phase2_play_clicked = False

        self.viewability_value = tk.StringVar(value="Not analyzed")
        self.fish_value = tk.StringVar(value="Not analyzed")
        self.motion_value = tk.StringVar(value="Not analyzed")
        self.button_value = tk.StringVar(value="Not searched yet")
        self.phase_value = tk.StringVar(value="Waiting")
        self.suggestion_value = tk.StringVar(value="No suggestion")

        self.auto_play_enabled = tk.BooleanVar(value=True)
        self.auto_click_enabled = tk.BooleanVar(value=True)

        self.mask_bottom_percent = tk.DoubleVar(value=10.0)
        self.mask_top_percent = tk.DoubleVar(value=0.0)
        self.mask_left_percent = tk.DoubleVar(value=0.0)
        self.mask_right_percent = tk.DoubleVar(value=0.0)

        self.exclusion_rois = []
        self.viewability_threshold = tk.DoubleVar(value=20.0)
        self.fish_motion_threshold = tk.DoubleVar(value=0.003)
        self.template_threshold = tk.DoubleVar(value=0.72)
        self.analysis_interval = tk.DoubleVar(value=0.40)
        self.phase_duration_seconds = tk.DoubleVar(value=15.0)

        self.build_ui()
        self.bind_hotkeys()
        self.log_status("Ready. Select the video, button panel, and templates.")

    def build_ui(self):
        outer = tk.Frame(self.root, bg="#111315")
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        left = tk.Frame(outer, bg="#0b0d0f", highlightthickness=1, highlightbackground="#25292e")
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = tk.Frame(outer, bg="#1a1d21", width=360, highlightthickness=1, highlightbackground="#2b3036")
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        header = tk.Frame(left, bg="#0b0d0f")
        header.pack(fill="x", padx=12, pady=(12, 8))
        tk.Label(header, text="Preview", bg="#0b0d0f", fg="white", font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(header, text="Compact mode", bg="#0b0d0f", fg="#8ea5b8", font=("Segoe UI", 9)).pack(side="right")

        self.preview_label = tk.Label(left, bg="#050607")
        self.preview_label.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        panel_container = tk.Frame(right, bg="#1a1d21")
        panel_container.pack(fill="both", expand=True)

        panel_canvas = tk.Canvas(panel_container, bg="#1a1d21", highlightthickness=0, bd=0)
        panel_scrollbar = tk.Scrollbar(panel_container, orient="vertical", command=panel_canvas.yview)
        self.scrollable_panel = tk.Frame(panel_canvas, bg="#1a1d21")

        self.scrollable_panel.bind(
            "<Configure>",
            lambda e: panel_canvas.configure(scrollregion=panel_canvas.bbox("all"))
        )

        panel_window = panel_canvas.create_window((0, 0), window=self.scrollable_panel, anchor="nw")

        def resize_scrollable_panel(event):
            panel_canvas.itemconfig(panel_window, width=event.width)

        panel_canvas.bind("<Configure>", resize_scrollable_panel)
        panel_canvas.configure(yscrollcommand=panel_scrollbar.set)

        panel_canvas.pack(side="left", fill="both", expand=True)
        panel_scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            panel_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        def _bind_mousewheel(_event):
            panel_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_mousewheel(_event):
            panel_canvas.unbind_all("<MouseWheel>")

        panel_canvas.bind("<Enter>", _bind_mousewheel)
        panel_canvas.bind("<Leave>", _unbind_mousewheel)

        right_content = self.scrollable_panel

        tk.Label(right_content, text="Control Panel", bg="#1a1d21", fg="white", font=("Segoe UI", 15, "bold")).pack(anchor="w", padx=14, pady=(14, 8))

        self.metric_row(right_content, "Phase", self.phase_value)
        self.metric_row(right_content, "Viewability", self.viewability_value)
        self.metric_row(right_content, "Motion", self.motion_value)
        self.metric_row(right_content, "Fish Detection", self.fish_value)
        self.metric_row(right_content, "Button Match", self.button_value)
        self.metric_row(right_content, "Suggested Click", self.suggestion_value)

        controls = tk.Frame(right_content, bg="#1a1d21")
        controls.pack(fill="x", padx=14, pady=(6, 6))

        self.make_button(controls, "Select Video Region", self.select_video_region, "#2563eb").pack(fill="x", pady=4)
        self.make_button(controls, "Select Button Area", self.select_button_area, "#7c3aed").pack(fill="x", pady=4)
        self.make_button(controls, "Select Play Button", self.select_play_button, "#0f766e").pack(fill="x", pady=4)
        self.make_button(controls, "Select Next Button (fallback)", self.select_next_button, "#0e7490").pack(fill="x", pady=4)
        self.make_button(controls, "Select Done Button (fallback)", self.select_done_button, "#b45309").pack(fill="x", pady=4)
        self.make_button(controls, "Add Exclusion Zone", self.add_exclusion_zone, "#6d28d9").pack(fill="x", pady=4)
        self.make_button(controls, "Clear Exclusion Zones", self.clear_exclusion_zones, "#374151").pack(fill="x", pady=4)

        self.make_button(controls, "Capture YES Template", self.capture_yes_template, "#15803d").pack(fill="x", pady=4)
        self.make_button(controls, "Capture NO Template", self.capture_no_template, "#b91c1c").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 1 NEXT Template", self.capture_next_phase1_template, "#0369a1").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 1 DONE Template", self.capture_done_phase1_template, "#92400e").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 2 YES Template", self.capture_yes_phase2_template, "#166534").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 2 NO Template", self.capture_no_phase2_template, "#991b1b").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 2 NEXT Template", self.capture_next_phase2_template, "#7c2d12").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 2 DONE Template", self.capture_done_phase2_template, "#78350f").pack(fill="x", pady=4)
        self.make_button(controls, "Capture Phase 3 DONE Template", self.capture_done_phase3_template, "#5b3a0a").pack(fill="x", pady=4)

        self.make_button(controls, "Start Monitoring", self.start_monitoring, "#15803d").pack(fill="x", pady=4)
        self.make_button(controls, "Stop Monitoring", self.stop_monitoring, "#a61b1b").pack(fill="x", pady=4)

        toggles = tk.Frame(right_content, bg="#1a1d21")
        toggles.pack(fill="x", padx=14, pady=(6, 2))
        tk.Checkbutton(
            toggles, text="Click play when monitoring starts",
            variable=self.auto_play_enabled,
            bg="#1a1d21", fg="white", activebackground="#1a1d21",
            activeforeground="white", selectcolor="#1a1d21",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w")

        tk.Checkbutton(
            toggles, text="Auto-click YES/NO buttons",
            variable=self.auto_click_enabled,
            bg="#1a1d21", fg="#7fffb2", activebackground="#1a1d21",
            activeforeground="#7fffb2", selectcolor="#1a1d21",
            font=("Segoe UI", 10, "bold")
        ).pack(anchor="w", pady=(4, 0))

        sliders = tk.Frame(right_content, bg="#1a1d21")
        sliders.pack(fill="x", padx=14, pady=(4, 6))
        self.make_slider(sliders, "Ignore bottom %", self.mask_bottom_percent, 0, 30)
        self.make_slider(sliders, "Ignore top %", self.mask_top_percent, 0, 20)
        self.make_slider(sliders, "Ignore left %", self.mask_left_percent, 0, 20)
        self.make_slider(sliders, "Ignore right %", self.mask_right_percent, 0, 20)
        self.make_slider(sliders, "Viewability threshold", self.viewability_threshold, 5, 60)
        self.make_slider(sliders, "Fish motion threshold", self.fish_motion_threshold, 0.001, 0.05)
        self.make_slider(sliders, "Button match threshold", self.template_threshold, 0.50, 0.95)
        self.make_slider(sliders, "Loop interval (sec)", self.analysis_interval, 0.15, 1.50)
        self.make_slider(sliders, "Phase duration (sec)", self.phase_duration_seconds, 5, 30)

        status_wrap = tk.Frame(right_content, bg="#1a1d21")
        status_wrap.pack(fill="both", expand=True, padx=14, pady=(6, 12))
        tk.Label(status_wrap, text="Status History", bg="#1a1d21", fg="white", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.status_list = tk.Text(
            status_wrap, height=9, bg="#0f1113", fg="#d8dee5",
            insertbackground="white", relief="flat", wrap="word",
            font=("Consolas", 9), padx=8, pady=8
        )
        self.status_list.pack(fill="both", expand=True)
        self.status_list.configure(state="disabled")

        help_text = """Hotkeys:
S = start / stop infinite monitoring (toggle)
Y = manually click YES template center
N = manually click NO template center
P = manually click selected play button
A = toggle auto-click ON / OFF
Esc = force stop monitoring

Phase 1 flow:
  Click Play
  Watch for movement for the full timer
  Movement seen -> YES -> Next -> Phase 2
  No movement -> NO -> Done

Phase 2 flow:
  Click Play
  Watch for movement for the full timer
  Fish YES time >= 1.0s during the 15s window -> Phase 2 YES -> Phase 2 DONE
  Fish YES time < 1.0s during the 15s window -> Phase 2 NO -> Phase 2 DONE

Phase-specific detections included:
  Phase 1 Next, Phase 1 Done, Phase 2 Yes, Phase 2 No, Phase 2 Next, Phase 2 Done, Phase 3 Done

Template buttons are preferred.
Fallback Next/Done ROIs are only used if template matches are unavailable.
"""
        tk.Label(
            right_content,
            text=help_text,
            justify="left",
            wraplength=320,
            bg="#1a1d21",
            fg="#9db7cb",
            font=("Segoe UI", 9)
        ).pack(anchor="w", padx=14, pady=(0, 14))

    def metric_row(self, parent, title, variable):
        box = tk.Frame(parent, bg="#2e2e2e")
        box.pack(fill="x", padx=14, pady=4)
        tk.Label(box, text=title, bg="#2e2e2e", fg="#cfcfcf", font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=10, pady=(8, 2))
        tk.Label(box, textvariable=variable, bg="#2e2e2e", fg="white", font=("Segoe UI", 11)).pack(anchor="w", padx=10, pady=(0, 8))

    def make_button(self, parent, text, command, bg):
        return tk.Button(
            parent, text=text, command=command,
            bg=bg, fg="white", activebackground=bg, activeforeground="white",
            relief="flat", bd=0, font=("Segoe UI", 10, "bold"), pady=9
        )

    def make_slider(self, parent, label, variable, low, high):
        wrap = tk.Frame(parent, bg="#1a1d21")
        wrap.pack(fill="x", pady=2)
        value_label = tk.Label(wrap, text="", bg="#1a1d21", fg="white", font=("Segoe UI", 8))
        value_label.pack(anchor="w")
        resolution = 0.001 if high < 2 else (1 if isinstance(variable.get(), int) else 0.1)

        def format_value(num):
            if isinstance(variable.get(), int) or resolution == 1:
                return f"{int(float(num))}"
            return f"{float(num):.3f}" if high < 2 else f"{float(num):.1f}"

        def on_change(val):
            num = float(val)
            if resolution == 1:
                num = int(num)
                variable.set(num)
            else:
                variable.set(num)
            value_label.configure(text=f"{label}: {format_value(num)}")

        scale = tk.Scale(
            wrap, from_=low, to=high, orient="horizontal",
            resolution=resolution, showvalue=False, command=on_change,
            bg="#1a1d21", fg="white", highlightthickness=0, troughcolor="#404040"
        )
        scale.set(variable.get())
        scale.pack(fill="x")
        value_label.configure(text=f"{label}: {format_value(variable.get())}")

    def bind_hotkeys(self):
        self.root.bind_all("y", lambda e: self.manual_click("YES"))
        self.root.bind_all("Y", lambda e: self.manual_click("YES"))
        self.root.bind_all("n", lambda e: self.manual_click("NO"))
        self.root.bind_all("N", lambda e: self.manual_click("NO"))
        self.root.bind_all("p", lambda e: self.click_play_button())
        self.root.bind_all("P", lambda e: self.click_play_button())
        self.root.bind_all("<Escape>", lambda e: self.stop_monitoring())
        self.root.bind_all("a", lambda e: self.toggle_auto_click())
        self.root.bind_all("A", lambda e: self.toggle_auto_click())
        self.root.bind_all("s", lambda e: self.toggle_monitoring())
        self.root.bind_all("S", lambda e: self.toggle_monitoring())

    def toggle_auto_click(self):
        new_state = not self.auto_click_enabled.get()
        self.auto_click_enabled.set(new_state)
        self.log_status(f"Auto-click {'ENABLED' if new_state else 'DISABLED'} (press A to toggle).")

    def toggle_monitoring(self):
        if self.running:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def log_status(self, message):
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}\n"
        self.status_lines.append(line)
        if len(self.status_lines) > 300:
            self.status_lines = self.status_lines[-300:]
        self.status_list.configure(state="normal")
        self.status_list.delete("1.0", "end")
        self.status_list.insert("end", "".join(self.status_lines))
        self.status_list.see("end")
        self.status_list.configure(state="disabled")

    def select_video_region(self):
        self.stop_monitoring(log_message=False)
        roi = RegionSelector(self.root, "Select the VIDEO region").show()
        if roi:
            self.video_roi = roi
            self.log_status(f"Video region selected: {roi}")

    def select_button_area(self):
        self.stop_monitoring(log_message=False)
        roi = RegionSelector(self.root, "Select the PANEL that contains Yes/No/Next/Done buttons").show()
        if roi:
            self.button_panel_roi = roi
            self.log_status(f"Button area selected: {roi}")

    def select_play_button(self):
        roi = RegionSelector(self.root, "Select the PLAY button area").show()
        if roi:
            self.play_button_roi = roi
            self.log_status(f"Play button selected: {roi}")

    def select_done_button(self):
        roi = RegionSelector(self.root, "Select the DONE button area (fallback)").show()
        if roi:
            self.done_button_roi = roi
            self.log_status(f"Done button fallback selected: {roi}")

    def select_next_button(self):
        roi = RegionSelector(self.root, "Select the NEXT button area (fallback)").show()
        if roi:
            self.next_button_roi = roi
            self.log_status(f"Next button fallback selected: {roi}")

    def select_phase2_yes_button(self):
        roi = RegionSelector(self.root, "Select the PHASE 2 YES button region").show()
        if roi:
            self.phase2_yes_roi = roi
            self.log_status(f"Phase 2 YES region selected: {roi}")

    def select_phase2_no_button(self):
        roi = RegionSelector(self.root, "Select the PHASE 2 NO button region").show()
        if roi:
            self.phase2_no_roi = roi
            self.log_status(f"Phase 2 NO region selected: {roi}")

    def select_phase2_done_button(self):
        roi = RegionSelector(self.root, "Select the PHASE 2 DONE button region").show()
        if roi:
            self.phase2_done_roi = roi
            self.log_status(f"Phase 2 DONE region selected: {roi}")

    def add_exclusion_zone(self):
        roi = RegionSelector(self.root, "Drag over the area to EXCLUDE from analysis (e.g. play button, progress bar)").show()
        if roi:
            self.exclusion_rois.append(roi)
            self.log_status(f"Exclusion zone #{len(self.exclusion_rois)} added: {roi}")

    def clear_exclusion_zones(self):
        self.exclusion_rois.clear()
        self.log_status("All exclusion zones cleared.")

    def capture_yes_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the YES button").show()
        if roi:
            self.template_yes = self.capture_roi_image(roi)
            self.log_status("Saved YES button template.")

    def capture_no_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the NO button").show()
        if roi:
            self.template_no = self.capture_roi_image(roi)
            self.log_status("Saved NO button template.")

    def capture_next_phase1_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 1 NEXT button").show()
        if roi:
            self.template_next_phase1 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 1 NEXT button template.")

    def capture_done_phase1_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 1 DONE button").show()
        if roi:
            self.template_done_phase1 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 1 DONE button template.")

    def capture_yes_phase2_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 2 YES button").show()
        if roi:
            self.template_yes_phase2 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 2 YES button template.")

    def capture_no_phase2_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 2 NO button").show()
        if roi:
            self.template_no_phase2 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 2 NO button template.")

    def capture_next_phase2_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 2 NEXT button").show()
        if roi:
            self.template_next_phase2 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 2 NEXT button template.")

    def capture_done_phase2_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 2 DONE button").show()
        if roi:
            self.template_done_phase2 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 2 DONE button template.")

    def capture_done_phase3_template(self):
        roi = RegionSelector(self.root, "Drag tightly around the PHASE 3 DONE button").show()
        if roi:
            self.template_done_phase3 = self.capture_roi_image(roi)
            self.log_status("Saved Phase 3 DONE button template.")

    def capture_roi_image(self, roi):
        with mss.mss() as sct:
            shot = sct.grab({"left": roi.left, "top": roi.top, "width": roi.width, "height": roi.height})
            frame = np.array(shot)[:, :, :3]
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def start_monitoring(self):
        if not self.video_roi:
            messagebox.showwarning("Missing video region", "Select the video region first.")
            return
        if not self.button_panel_roi:
            messagebox.showwarning("Missing button area", "Select the button area first.")
            return
        if self.template_yes is None or self.template_no is None:
            messagebox.showwarning("Missing templates", "Capture both YES and NO button templates first.")
            return
        if self.running:
            return

        self.running = True
        self.pending_phase = 1
        self.last_frame = None
        self.phase1_clicked = False
        self.phase2_clicked = False
        self.phase1_motion_seen = False
        self.phase2_motion_seen = False
        self.phase2_fish_seen = False
        self.phase1_positive_frames = 0
        self.phase2_positive_frames = 0
        self.phase1_peak_motion_ratio = 0.0
        self.phase2_peak_motion_ratio = 0.0
        self.phase2_fish_yes_seconds = 0.0
        self.phase2_fish_yes_streak_seconds = 0.0
        self.phase2_fish_yes_required_seconds = 1.0
        self.phase2_yes_armed = False
        self._phase2_last_sample_time = None
        self._phase2_threshold_logged = False
        self._phase1_start_time = None
        self._phase2_start_time = None
        self._phase2_play_clicked = False

        self.thread = threading.Thread(target=self.monitor_loop, daemon=True)
        self.thread.start()
        self.log_status("Monitoring started.")

    def stop_monitoring(self, log_message=True):
        was_running = self.running
        self.running = False
        self.phase_value.set("Stopped")
        if log_message and was_running:
            self.log_status("Monitoring stopped.")

    def _reset_cycle(self, reason=""):
        self.pending_phase = 1
        self.phase1_clicked = False
        self.phase2_clicked = False
        self.phase1_motion_seen = False
        self.phase2_motion_seen = False
        self.phase2_fish_seen = False
        self.phase1_positive_frames = 0
        self.phase2_positive_frames = 0
        self.phase1_peak_motion_ratio = 0.0
        self.phase2_peak_motion_ratio = 0.0
        self.phase2_fish_yes_seconds = 0.0
        self.phase2_fish_yes_streak_seconds = 0.0
        self.phase2_fish_yes_required_seconds = 1.0
        self.phase2_yes_armed = False
        self._phase2_last_sample_time = None
        self._phase2_threshold_logged = False
        self.last_frame = None
        self._phase1_start_time = None
        self._phase2_start_time = None
        self._phase2_play_clicked = False
        if reason:
            self.root.after(0, lambda: self.log_status(f"Cycle complete ({reason}) — resetting for next video."))

    def click_play_button(self):
        if self.play_button_roi is None:
            self.log_status("No play button selected.")
            return False
        x = self.play_button_roi.left + self.play_button_roi.width // 2
        y = self.play_button_roi.top + self.play_button_roi.height // 2
        pyautogui.moveTo(x, y, duration=0.12)
        pyautogui.click()
        self.log_status(f"Clicked play at ({x}, {y}).")
        return True

    def manual_click(self, label):
        match = self.last_yes_match if label == "YES" else self.last_no_match
        if not match:
            self.log_status(f"No {label} match available yet.")
            return
        if match["score"] < self.template_threshold.get():
            self.log_status(f"{label} match is below threshold, so no manual click was made.")
            return
        x, y = match["center"]
        pyautogui.moveTo(x, y, duration=0.12)
        pyautogui.click()
        self.log_status(f"Manual {label} click at ({x}, {y}).")

    def _auto_click_template(self, label, match, reason):
        if not self.auto_click_enabled.get():
            return False
        if match is None:
            self.root.after(0, lambda: self.log_status(f"Auto-click {label} skipped — no template match found."))
            return False
        if match["score"] < self.template_threshold.get():
            self.root.after(0, lambda: self.log_status(f"Auto-click {label} skipped — weak match score {match['score']:.2f}."))
            return False
        x, y = match["center"]
        pyautogui.moveTo(x, y, duration=0.20)
        pyautogui.click()
        self.root.after(0, lambda: self.log_status(f"Auto-clicked {label} at ({x}, {y}) — {reason} (score {match['score']:.2f})."))
        return True

    def click_next_button(self, match=None):
        if not self.auto_click_enabled.get():
            self.log_status("Auto-click is OFF — skipping Next click.")
            return False

        if match is not None and match["score"] >= self.template_threshold.get():
            x, y = match["center"]
            pyautogui.moveTo(x, y, duration=0.20)
            pyautogui.click()
            self.root.after(0, lambda: self.log_status(f"Clicked Next template at ({x}, {y})."))
            return True

        if self.next_button_roi is None:
            self.log_status("No next button fallback selected and no next template match — skipping next click.")
            return False

        x = self.next_button_roi.left + self.next_button_roi.width // 2
        y = self.next_button_roi.top + self.next_button_roi.height // 2
        pyautogui.moveTo(x, y, duration=0.20)
        pyautogui.click()
        self.root.after(0, lambda: self.log_status(f"Clicked Next ROI fallback at ({x}, {y})."))
        return True

    def click_done_button(self, match=None, phase_label="Done"):
        if not self.auto_click_enabled.get():
            self.log_status(f"Auto-click is OFF — skipping {phase_label} click.")
            return False

        if match is not None and match["score"] >= self.template_threshold.get():
            x, y = match["center"]
            pyautogui.moveTo(x, y, duration=0.20)
            pyautogui.click()
            self.root.after(0, lambda: self.log_status(f"Clicked {phase_label} template at ({x}, {y})."))
            return True

        if self.done_button_roi is None:
            self.log_status(f"No {phase_label} fallback selected and no template match — skipping click.")
            return False

        x = self.done_button_roi.left + self.done_button_roi.width // 2
        y = self.done_button_roi.top + self.done_button_roi.height // 2
        pyautogui.moveTo(x, y, duration=0.20)
        pyautogui.click()
        self.root.after(0, lambda: self.log_status(f"Clicked {phase_label} ROI fallback at ({x}, {y})."))
        return True

    def click_roi_button(self, roi, label):
        if not self.auto_click_enabled.get():
            self.log_status(f"Auto-click is OFF — skipping {label} click.")
            return False
        if roi is None:
            self.log_status(f"No {label} region selected.")
            return False
        x = roi.left + roi.width // 2
        y = roi.top + roi.height // 2
        pyautogui.moveTo(x, y, duration=0.20)
        pyautogui.click()
        self.root.after(0, lambda: self.log_status(f"Clicked {label} region at ({x}, {y})."))
        return True

    def _select_decision_match(self, desired_label, desired_match, opposite_label, opposite_match, min_margin=0.03):
        if desired_match is None:
            self.log_status(f"{desired_label} template missing at decision time.")
            return None
        desired_score = float(desired_match["score"])
        opposite_score = float(opposite_match["score"]) if opposite_match is not None else -1.0
        threshold = self.template_threshold.get()
        if desired_score < threshold:
            self.log_status(
                f"{desired_label} decision blocked — desired score {desired_score:.2f} below threshold {threshold:.2f}."
            )
            return None
        if opposite_match is not None and desired_score < opposite_score + min_margin:
            self.log_status(
                f"{desired_label} decision blocked — {opposite_label} score too close/higher ({desired_score:.2f} vs {opposite_score:.2f})."
            )
            return None
        return desired_match

    def monitor_loop(self):
        with mss.mss() as sct:
            while self.running:
                try:
                    raw_video_frame = self.grab_frame(sct, self.video_roi)
                    button_frame = self.grab_frame(sct, self.button_panel_roi)

                    analysis_frame = self.apply_analysis_mask(raw_video_frame)
                    is_viewable, view_score = self.analyze_viewability(analysis_frame)
                    fish_detected, motion_ratio, annotated = self.analyze_motion_and_fish(analysis_frame)
                    annotated_full = self.make_preview_frame(raw_video_frame, annotated)

                    yes_match = self.find_template(button_frame, self.template_yes)
                    no_match = self.find_template(button_frame, self.template_no)
                    next_phase1_match = self.find_template(button_frame, self.template_next_phase1)
                    done_phase1_match = self.find_template(button_frame, self.template_done_phase1)
                    yes_phase2_match = self.find_template(button_frame, self.template_yes_phase2)
                    no_phase2_match = self.find_template(button_frame, self.template_no_phase2)
                    next_phase2_match = self.find_template(button_frame, self.template_next_phase2)
                    done_phase2_match = self.find_template(button_frame, self.template_done_phase2)
                    done_phase3_match = self.find_template(button_frame, self.template_done_phase3)
                    self.last_yes_match = yes_match
                    self.last_no_match = no_match

                    now = time.time()
                    phase_duration = self.phase_duration_seconds.get()

                    motion_seen_this_frame = (
                        fish_detected or motion_ratio >= self.fish_motion_threshold.get()
                    )

                    if self.pending_phase == 1 and not self.phase1_clicked:
                        if self._phase1_start_time is None:
                            if self.auto_play_enabled.get() and self.play_button_roi is not None:
                                self.click_play_button()
                                time.sleep(0.30)
                            self._phase1_start_time = time.time()
                            self.phase1_motion_seen = False
                            self.phase1_positive_frames = 0
                            self.phase1_peak_motion_ratio = 0.0
                            self.last_frame = None
                            self.root.after(0, lambda: self.log_status(
                                f"Phase 1 started: clicked Play and now analyzing for {phase_duration:.1f} seconds."
                            ))

                        self.phase1_peak_motion_ratio = max(self.phase1_peak_motion_ratio, motion_ratio)
                        if motion_seen_this_frame:
                            self.phase1_motion_seen = True
                            self.phase1_positive_frames += 1

                        elapsed = now - self._phase1_start_time
                        phase_text = f"Phase 1: Checking movement ({elapsed:.1f}/{phase_duration:.1f}s)"

                        if elapsed >= phase_duration:
                            phase1_has_motion = self._phase_has_motion(
                                self.phase1_motion_seen,
                                self.phase1_positive_frames,
                                self.phase1_peak_motion_ratio
                            )
                            if phase1_has_motion:
                                clicked_yes = self._auto_click_template("YES", yes_match, "movement detected within Phase 1 window")
                                if clicked_yes:
                                    self.phase1_clicked = True
                                    time.sleep(0.35)
                                    self.click_next_button(next_phase1_match)
                                    time.sleep(0.50)
                                    self.pending_phase = 2
                                    self._phase2_start_time = None
                                    self._phase2_play_clicked = False
                                    self.phase2_motion_seen = False
                                    self.phase2_fish_seen = False
                                    self.phase2_positive_frames = 0
                                    self.phase2_peak_motion_ratio = 0.0
                                    self.last_frame = None
                                    self.root.after(0, lambda: self.log_status(
                                        "Phase 1 complete: movement detected — clicked YES and Next. Starting Phase 2."
                                    ))
                            else:
                                clicked_no = self._auto_click_template("NO", no_match, "no movement detected in full Phase 1 window")
                                if clicked_no:
                                    self.phase1_clicked = True
                                    time.sleep(0.35)
                                    self.click_done_button(done_phase1_match, "Phase 1 Done")
                                    time.sleep(0.35)
                                    self._reset_cycle("Phase 1 complete: no movement")

                    elif self.pending_phase == 2 and not self.phase2_clicked:
                        if not self._phase2_play_clicked:
                            self.click_play_button()
                            self._phase2_play_clicked = True
                            self._phase2_start_time = time.time()
                            self.phase2_motion_seen = False
                            self.phase2_fish_seen = False
                            self.phase2_positive_frames = 0
                            self.phase2_peak_motion_ratio = 0.0
                            self.phase2_fish_yes_seconds = 0.0
                            self.phase2_fish_yes_streak_seconds = 0.0
                            self.phase2_yes_armed = False
                            self._phase2_last_sample_time = self._phase2_start_time
                            self._phase2_threshold_logged = False
                            self.last_frame = None
                            self.root.after(0, lambda: self.log_status(
                                f"Phase 2 started: clicked Play and now analyzing for {phase_duration:.1f} seconds."
                            ))
                        else:
                            self.phase2_peak_motion_ratio = max(self.phase2_peak_motion_ratio, motion_ratio)
                            if motion_seen_this_frame:
                                self.phase2_motion_seen = True
                                self.phase2_positive_frames += 1

                            elapsed = now - self._phase2_start_time
                            phase_text = f"Phase 2: Checking movement ({elapsed:.1f}/{phase_duration:.1f}s)"

                            # Phase 2 should ALWAYS wait the full timer.
                            # Accumulate how long fish detection stays YES during the full window.
                            delta_t = 0.0
                            if self._phase2_last_sample_time is not None:
                                delta_t = max(0.0, now - self._phase2_last_sample_time)
                            self._phase2_last_sample_time = now

                            if fish_detected:
                                self.phase2_fish_seen = True
                                self.phase2_fish_yes_seconds += delta_t
                                self.phase2_fish_yes_streak_seconds += delta_t
                                if (not self.phase2_yes_armed and
                                    (self.phase2_fish_yes_seconds >= self.phase2_fish_yes_required_seconds or
                                     self.phase2_fish_yes_streak_seconds >= self.phase2_fish_yes_required_seconds)):
                                    self.phase2_yes_armed = True
                                if not self._phase2_threshold_logged and self.phase2_yes_armed:
                                    self._phase2_threshold_logged = True
                                    self.root.after(0, lambda: self.log_status(
                                        f"Phase 2: fish YES armed at total={self.phase2_fish_yes_seconds:.2f}s, streak={self.phase2_fish_yes_streak_seconds:.2f}s."
                                    ))
                            else:
                                self.phase2_fish_yes_streak_seconds = 0.0

                            if elapsed >= phase_duration:
                                phase2_yes = (
                                    self.phase2_yes_armed
                                    or self.phase2_fish_yes_seconds >= self.phase2_fish_yes_required_seconds
                                )

                                total_yes = self.phase2_fish_yes_seconds
                                streak_yes = self.phase2_fish_yes_streak_seconds
                                need_yes = self.phase2_fish_yes_required_seconds
                                armed_yes = self.phase2_yes_armed
                                self.root.after(0, lambda total_yes=total_yes, streak_yes=streak_yes, need_yes=need_yes, phase2_yes=phase2_yes, armed_yes=armed_yes: self.log_status(
                                    f"Phase 2 final decision: {'YES' if phase2_yes else 'NO'} | total_yes={total_yes:.2f}s | streak_yes={streak_yes:.2f}s | need={need_yes:.2f}s | armed={armed_yes}"
                                ))

                                # Phase 2 decision clicks use direct selected regions first.
                                # This avoids Phase 2 YES/NO template mix-ups when those buttons look similar.
                                if phase2_yes:
                                    clicked_yes = self.click_roi_button(self.phase2_yes_roi, "Phase 2 YES")
                                    if not clicked_yes:
                                        refreshed_decision_frame = self.grab_frame(sct, self.button_panel_roi)
                                        refreshed_yes_phase2_match = self.find_template(refreshed_decision_frame, self.template_yes_phase2)
                                        relaxed_phase2_threshold = max(0.55, self.template_threshold.get() - 0.12)
                                        if refreshed_yes_phase2_match is None or refreshed_yes_phase2_match["score"] < relaxed_phase2_threshold:
                                            self.root.after(0, lambda score=(refreshed_yes_phase2_match["score"] if refreshed_yes_phase2_match else -1.0), thr=relaxed_phase2_threshold: self.log_status(
                                                f"Phase 2 decided YES but no Phase 2 YES region was selected and the YES template score was too weak (score={score:.2f}, need={thr:.2f})."
                                            ))
                                        else:
                                            clicked_yes = self._auto_click_template(
                                                "Phase 2 YES",
                                                refreshed_yes_phase2_match,
                                                f"fish detection stayed YES for {self.phase2_fish_yes_seconds:.2f}s during full Phase 2 window"
                                            )

                                    if clicked_yes:
                                        self.phase2_clicked = True
                                        self.root.after(0, lambda: self.log_status("Phase 2 YES clicked successfully. Looking for Phase 2 Done now."))
                                        time.sleep(0.45)

                                        clicked_done = self.click_roi_button(self.phase2_done_roi, "Phase 2 Done")
                                        if not clicked_done:
                                            refreshed_button_frame = self.grab_frame(sct, self.button_panel_roi)
                                            refreshed_done_phase2_match = self.find_template(refreshed_button_frame, self.template_done_phase2)
                                            if refreshed_done_phase2_match is None:
                                                refreshed_done_phase2_match = self.find_template(refreshed_button_frame, self.template_done_phase3)
                                            clicked_done = self.click_done_button(refreshed_done_phase2_match, "Phase 2 Done")

                                        if clicked_done:
                                            time.sleep(0.35)
                                            self._reset_cycle(f"Phase 2 complete: fish YES for {self.phase2_fish_yes_seconds:.2f}s -> Phase 2 YES -> Phase 2 Done")
                                        else:
                                            self.root.after(0, lambda: self.log_status("Phase 2 YES path: could not click Phase 2 Done."))
                                    else:
                                        self.root.after(0, lambda: self.log_status(
                                            "Phase 2 decided YES but could not click the Phase 2 YES button."
                                        ))
                                else:
                                    clicked_no = self.click_roi_button(self.phase2_no_roi, "Phase 2 NO")
                                    if not clicked_no:
                                        refreshed_decision_frame = self.grab_frame(sct, self.button_panel_roi)
                                        refreshed_no_phase2_match = self.find_template(refreshed_decision_frame, self.template_no_phase2)
                                        relaxed_phase2_threshold = max(0.55, self.template_threshold.get() - 0.12)
                                        if refreshed_no_phase2_match is None or refreshed_no_phase2_match["score"] < relaxed_phase2_threshold:
                                            self.root.after(0, lambda score=(refreshed_no_phase2_match["score"] if refreshed_no_phase2_match else -1.0), thr=relaxed_phase2_threshold: self.log_status(
                                                f"Phase 2 decided NO but no Phase 2 NO region was selected and the NO template score was too weak (score={score:.2f}, need={thr:.2f})."
                                            ))
                                        else:
                                            clicked_no = self._auto_click_template(
                                                "Phase 2 NO",
                                                refreshed_no_phase2_match,
                                                f"fish detection totaled only {self.phase2_fish_yes_seconds:.2f}s during full Phase 2 window"
                                            )

                                    if clicked_no:
                                        self.phase2_clicked = True
                                        self.root.after(0, lambda: self.log_status("Phase 2 NO clicked successfully. Looking for Phase 2 Done now."))
                                        time.sleep(0.45)

                                        clicked_done = self.click_roi_button(self.phase2_done_roi, "Phase 2 Done")
                                        if not clicked_done:
                                            refreshed_button_frame = self.grab_frame(sct, self.button_panel_roi)
                                            refreshed_done_phase2_match = self.find_template(refreshed_button_frame, self.template_done_phase2)
                                            if refreshed_done_phase2_match is None:
                                                refreshed_done_phase2_match = self.find_template(refreshed_button_frame, self.template_done_phase3)
                                            clicked_done = self.click_done_button(refreshed_done_phase2_match, "Phase 2 Done")

                                        if clicked_done:
                                            time.sleep(0.35)
                                            self._reset_cycle(f"Phase 2 complete: fish YES only {self.phase2_fish_yes_seconds:.2f}s -> Phase 2 NO -> Phase 2 Done")
                                        else:
                                            self.root.after(0, lambda: self.log_status("Phase 2 NO path: could not click Phase 2 Done."))
                                    else:
                                        self.root.after(0, lambda: self.log_status(
                                            "Phase 2 decided NO but could not click the Phase 2 NO button."
                                        ))
                    else:
                        phase_text = "Waiting"

                    button_parts = [
                        f"YES {yes_match['score']:.2f}" if yes_match else "YES n/a",
                        f"NO {no_match['score']:.2f}" if no_match else "NO n/a",
                        f"NEXT {next_phase1_match['score']:.2f}" if next_phase1_match else "NEXT n/a",
                        f"D1 {done_phase1_match['score']:.2f}" if done_phase1_match else "D1 n/a",
                        f"Y2 {yes_phase2_match['score']:.2f}" if yes_phase2_match else "Y2 n/a",
                        f"NO2 {no_phase2_match['score']:.2f}" if no_phase2_match else "NO2 n/a",
                        f"N2 {next_phase2_match['score']:.2f}" if next_phase2_match else "N2 n/a",
                        f"D2 {done_phase2_match['score']:.2f}" if done_phase2_match else "D2 n/a",
                        f"D3 {done_phase3_match['score']:.2f}" if done_phase3_match else "D3 n/a",
                    ]
                    button_text = " | ".join(button_parts)
                    suggestion = self.compute_suggestion(motion_ratio)

                    self.root.after(
                        0,
                        self.update_ui,
                        annotated_full,
                        phase_text,
                        is_viewable,
                        view_score,
                        motion_ratio,
                        fish_detected,
                        button_text,
                        suggestion,
                    )
                    time.sleep(max(0.05, self.analysis_interval.get()))

                except pyautogui.FailSafeException:
                    self.running = False
                    self.root.after(0, lambda: self.log_status("Failsafe triggered. Monitoring stopped."))
                except Exception as exc:
                    self.running = False
                    self.root.after(0, lambda e=str(exc): self.log_status(f"Error: {e}"))

    def apply_analysis_mask(self, frame):
        h, w = frame.shape[:2]
        top_cut = int(h * (self.mask_top_percent.get() / 100.0))
        bottom_cut = int(h * (self.mask_bottom_percent.get() / 100.0))
        left_cut = int(w * (self.mask_left_percent.get() / 100.0))
        right_cut = int(w * (self.mask_right_percent.get() / 100.0))

        x1 = min(max(left_cut, 0), w - 1)
        x2 = max(x1 + 1, w - right_cut)
        y1 = min(max(top_cut, 0), h - 1)
        y2 = max(y1 + 1, h - bottom_cut)
        cropped = frame[y1:y2, x1:x2].copy()

        if self.video_roi and self.exclusion_rois:
            for exc in self.exclusion_rois:
                ex1 = exc.left - self.video_roi.left - x1
                ey1 = exc.top - self.video_roi.top - y1
                ex2 = ex1 + exc.width
                ey2 = ey1 + exc.height

                ex1 = max(0, ex1)
                ey1 = max(0, ey1)
                ex2 = min(cropped.shape[1], ex2)
                ey2 = min(cropped.shape[0], ey2)

                if ex2 > ex1 and ey2 > ey1:
                    cropped[ey1:ey2, ex1:ex2] = 0

        return cropped

    def make_preview_frame(self, original_frame, analysis_frame):
        preview = original_frame.copy()
        h, w = preview.shape[:2]
        top_cut = int(h * (self.mask_top_percent.get() / 100.0))
        bottom_cut = int(h * (self.mask_bottom_percent.get() / 100.0))
        left_cut = int(w * (self.mask_left_percent.get() / 100.0))
        right_cut = int(w * (self.mask_right_percent.get() / 100.0))

        if bottom_cut > 0:
            cv2.rectangle(preview, (0, h - bottom_cut), (w - 1, h - 1), (255, 80, 80), 2)
            cv2.putText(preview, "Ignored bottom", (10, max(20, h - bottom_cut - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 80), 1)

        if top_cut > 0:
            cv2.rectangle(preview, (0, 0), (w - 1, top_cut), (255, 80, 80), 2)
            cv2.putText(preview, "Ignored top", (10, top_cut + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 80, 80), 1)

        if left_cut > 0:
            cv2.rectangle(preview, (0, 0), (left_cut, h - 1), (255, 180, 80), 2)
        if right_cut > 0:
            cv2.rectangle(preview, (w - right_cut, 0), (w - 1, h - 1), (255, 180, 80), 2)

        if self.video_roi and self.exclusion_rois:
            for i, exc in enumerate(self.exclusion_rois):
                ex1 = exc.left - self.video_roi.left
                ey1 = exc.top - self.video_roi.top
                ex2 = ex1 + exc.width
                ey2 = ey1 + exc.height
                ex1 = max(0, ex1)
                ey1 = max(0, ey1)
                ex2 = min(w, ex2)
                ey2 = min(h, ey2)
                if ex2 > ex1 and ey2 > ey1:
                    cv2.rectangle(preview, (ex1, ey1), (ex2, ey2), (255, 0, 255), 2)
                    cv2.putText(preview, f"Excl {i + 1}", (ex1 + 4, ey1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

        ah, aw = analysis_frame.shape[:2]
        preview[top_cut:top_cut + ah, left_cut:left_cut + aw] = analysis_frame
        return preview

    def compute_suggestion(self, motion_ratio):
        phase_duration = self.phase_duration_seconds.get()
        if self.pending_phase == 1:
            if self.phase1_clicked:
                return "Phase 1 decision already clicked"
            elapsed = 0.0 if self._phase1_start_time is None else max(0.0, time.time() - self._phase1_start_time)
            if elapsed < phase_duration:
                return f"Watching for movement in Phase 1 ({elapsed:.1f}/{phase_duration:.1f}s)"
            return "Phase 1 result: YES" if self.phase1_motion_seen else "Phase 1 result: NO"

        if self.pending_phase == 2:
            if self.phase2_clicked:
                return "Phase 2 decision already clicked"
            if not self._phase2_play_clicked or self._phase2_start_time is None:
                return "Phase 2 waiting to click Play"
            elapsed = max(0.0, time.time() - self._phase2_start_time)
            if elapsed < phase_duration:
                return (
                    f"Watching for fish in Phase 2 ({elapsed:.1f}/{phase_duration:.1f}s) | "
                    f"YES total {self.phase2_fish_yes_seconds:.2f}s | streak {self.phase2_fish_yes_streak_seconds:.2f}s | need {self.phase2_fish_yes_required_seconds:.1f}s"
                )
            return "Phase 2 result: YES -> Done" if self.phase2_yes_armed else "Phase 2 result: NO -> Done"

        if motion_ratio >= self.fish_motion_threshold.get():
            return "Motion seen"
        return "No suggestion"


    def _phase_has_motion(self, motion_seen_flag, positive_frames, peak_motion_ratio):
        """Return True when the phase should be considered motion-positive.

        This uses the full phase window instead of one fragile frame.
        """
        threshold = self.fish_motion_threshold.get()

        if motion_seen_flag:
            return True

        if positive_frames >= 2:
            return True

        if peak_motion_ratio >= threshold:
            return True

        return False

    def grab_frame(self, sct, roi):
        shot = sct.grab({"left": roi.left, "top": roi.top, "width": roi.width, "height": roi.height})
        frame = np.array(shot)[:, :, :3]
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def analyze_viewability(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        contrast = float(gray.std())
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / edges.size
        score = (contrast * 0.45) + (lap_var * 0.015) + (edge_density * 100)
        return score >= self.viewability_threshold.get(), score

    def analyze_motion_and_fish(self, frame):
        annotated = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if self.last_frame is None:
            self.last_frame = gray
            return False, 0.0, annotated

        diff = cv2.absdiff(self.last_frame, gray)
        _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_ratio = float(np.count_nonzero(thresh)) / thresh.size
        fish_detected = False
        height, width = gray.shape
        frame_area = height * width

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < max(80, frame_area * 0.0015):
                continue
            x, y, box_w, box_h = cv2.boundingRect(cnt)
            aspect = box_w / max(box_h, 1)
            if 0.35 <= aspect <= 5.0:
                fish_detected = True
                cv2.rectangle(annotated, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)

        self.last_frame = gray
        return fish_detected, motion_ratio, annotated

    def find_template(self, source_rgb, template_rgb):
        if template_rgb is None:
            return None

        source = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2GRAY)
        template = cv2.cvtColor(template_rgb, cv2.COLOR_RGB2GRAY)
        result = cv2.matchTemplate(source, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        template_h, template_w = template.shape[:2]
        left = self.button_panel_roi.left + max_loc[0]
        top = self.button_panel_roi.top + max_loc[1]
        center = (left + template_w // 2, top + template_h // 2)

        return {"score": float(max_val), "rect": (left, top, template_w, template_h), "center": center}

    def update_ui(self, frame, phase_text, is_viewable, view_score, motion_ratio, fish_detected, button_text, suggestion):
        self.phase_value.set(phase_text)
        self.viewability_value.set(f"{'YES' if is_viewable else 'NO'} | score {view_score:.2f}")
        self.motion_value.set(f"{motion_ratio * 100:.2f}% changed pixels")
        self.fish_value.set("YES" if fish_detected else "NO")
        self.button_value.set(button_text)
        self.suggestion_value.set(suggestion)

        preview = self.resize_preview(frame)
        encoded = cv2.imencode(".png", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))[1].tobytes()
        image = tk.PhotoImage(data=encoded)
        self.preview_label.configure(image=image)
        self.preview_label.image = image

    def resize_preview(self, frame):
        h, w = frame.shape[:2]
        max_w = 650
        max_h = 520
        scale = min(max_w / w, max_h / h)
        if scale <= 0:
            scale = 1.0
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        return cv2.resize(frame, new_size)


def main():
    root = tk.Tk()
    ReviewAutomationApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
