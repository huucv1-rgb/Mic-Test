"""Manual start/stop recorder and quality report for the HK ArrayMic on Linux."""

from __future__ import annotations

import json
import math
import posixpath
import re
import shutil
import signal
import subprocess
import time
import wave
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np


def dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


TEST_MODES = {
    "Tổng quan / mức nền": {
        "key": "general",
        "help": "Ghi bản chuẩn để kiểm tra mức tín hiệu và nhiễu nền. Giữ vị trí mic và nguồn âm ổn định.",
    },
    "Khoảng cách / AGC": {
        "key": "agc_distance",
        "help": "Lặp lại cùng một câu ở các khoảng cách 1 m, 3 m, 6 m (và 10 m nếu cần). Ghi khoảng cách để so sánh mức RMS.",
    },
    "Khử nhiễu NS/ANS": {
        "key": "noise_suppression",
        "help": "Thu một lượt chỉ có tiếng ồn, rồi một lượt tiếng nói cùng tiếng ồn. Giữ âm lượng và vị trí nguồn nhiễu cố định; có thể phát WAV nhiễu tham chiếu.",
    },
    "Độ nhạy / SNR (hiệu chuẩn)": {
        "key": "sensitivity_snr",
        "help": "Chỉ so sánh độ nhạy/SNR khi có nguồn âm và SPL chuẩn đã hiệu chuẩn. Ghi SPL chuẩn bên dưới; WAV tự nó không quy đổi dBFS thành dB SPL.",
    },
    "Khử vọng AEC": {
        "key": "aec",
        "help": "Chọn và phát WAV tiếng nói đầu xa qua loa khi đang thu. Thử lượt chỉ phát loa, rồi lượt phát loa đồng thời có người nói gần mic. AEC không thể đánh giá nếu không có tín hiệu phát tham chiếu.",
    },
    "Hướng thu / beamforming": {
        "key": "coverage_bf",
        "help": "Lặp lại cùng câu và cùng khoảng cách ở các góc 0°, 45°…315° quanh module. Giữ hướng 0° được đánh dấu để so sánh.",
    },
    "Tăng cường giọng nói": {
        "key": "voice_enhancement",
        "help": "Dùng cùng một câu thử ở khoảng cách gần và xa; nghe lại độ rõ, âm sắc và các phụ âm. Lặp lại trong môi trường yên tĩnh và có nhiễu.",
    },
}

CASE_SCOPE = {
    "MIC-002": "Cần reference mic và sweep đã hiệu chuẩn. USB output đã qua DSP; không coi đây là đáp tuyến raw của từng capsule.",
    "MIC-003": "Cần noise-only và signal+noise cùng bandwidth/weighting/gain. App lưu dBFS; SNR chuẩn cần phương pháp đã thống nhất.",
    "MIC-004": "Cần SPL chuẩn và phân tích THD tại 1 kHz. Không dùng app để tạo mức SPL cao.",
    "MIC-005": "Cần chốt định nghĩa minimum usable input và bandwidth trước khi đánh giá ngưỡng 90 dB.",
    "MIC-006": "Cần dữ liệu riêng từng capsule. Luồng USB hiện thấy là 2 kênh đã xử lý nên không thể kết luận matching 4 mic.",
    "MIC-007": "USB enumeration có thể kiểm tra trên host; PDM clock/data và mapping raw cần điểm đo phần cứng riêng.",
    "MIC-008": "Giữ khoảng cách/SPL cố định; đo 8 góc, 3 lần/góc. Tài liệu hãng nêu cả 360° và 180° trước/sau, cần lưu kết quả thực tế theo góc.",
    "MIC-009": "Ghi riêng từng trạng thái robot và đồng bộ log telemetry/timestamp để đối chiếu nhiễu cơ điện.",
    "MIC-010": "Đây là kiểm tra cơ khí/tài liệu; đính kèm ảnh, drawing/CAD và revision, không cần WAV để kết luận.",
}


def _column_index(cell_ref: str) -> int:
    result = 0
    for char in re.match(r"[A-Z]+", cell_ref).group(0):
        result = result * 26 + ord(char) - ord("A") + 1
    return result


def load_test_cases(path: Path) -> list[dict]:
    """Read the small test matrix from xlsx using Python's standard library."""
    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "p": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    with ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in relationships}
        sheet_path = None
        for sheet in workbook.findall("m:sheets/m:sheet", ns):
            if sheet.attrib.get("name") == "Microphone":
                target = rel_targets[sheet.attrib[f"{{{ns['r']}}}id"]]
                sheet_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
                break
        if sheet_path is None:
            raise ValueError("Không tìm thấy sheet 'Microphone'.")

        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.text or "" for node in item.findall(".//m:t", ns)) for item in shared_root.findall("m:si", ns)]

        sheet_root = ET.fromstring(archive.read(sheet_path))
        rows = []
        for row in sheet_root.findall("m:sheetData/m:row", ns):
            values = {}
            for cell in row.findall("m:c", ns):
                ref = cell.attrib.get("r", "")
                cell_type = cell.attrib.get("t")
                value_node = cell.find("m:v", ns)
                if cell_type == "inlineStr":
                    value = "".join(node.text or "" for node in cell.findall(".//m:t", ns))
                elif value_node is None:
                    value = ""
                elif cell_type == "s":
                    value = shared[int(value_node.text)]
                else:
                    value = value_node.text or ""
                values[_column_index(ref)] = value.strip() if isinstance(value, str) else value
            rows.append(values)

    if not rows:
        return []
    headers = rows[0]
    cases = []
    for row in rows[1:]:
        item = {str(headers.get(index, "")): row.get(index, "") for index in range(1, max(headers) + 1) if headers.get(index)}
        case_id = item.get("Test Case ID", "")
        if not case_id:
            continue
        pass_criteria = item.get("Pass Criteria", "")
        fail_threshold = item.get("Fail / Critical Threshold", "")
        priority = item.get("Priority", "")
        notes = item.get("Notes / Deviations", "")
        alignment_warning = False
        if fail_threshold.strip().lower() in {"critical", "high", "medium", "low"} and pass_criteria.lower().startswith("fail if"):
            # The workbook has MIC-002..010 values shifted across J:L.
            priority, fail_threshold, pass_criteria = fail_threshold, pass_criteria, "Chưa được điền trong cột Pass Criteria."
            notes = (notes + " " + item.get("Priority", "")).strip()
            alignment_warning = True
        procedure = item.get("Test Procedure", "")
        steps = [part.strip() for part in re.split(r"(?=\b\d+\))", procedure) if part.strip()]
        cases.append({
            "id": case_id,
            "objective": item.get("Test Objective", ""),
            "requirement": item.get("Requirement ID / Source", ""),
            "setup": item.get("Test Setup", ""),
            "conditions": item.get("Test Conditions", ""),
            "equipment": item.get("Measuring Equipment", ""),
            "procedure": procedure,
            "steps": steps,
            "method": item.get("Measurement Method", ""),
            "expected": item.get("Expected Result", ""),
            "pass_criteria": pass_criteria,
            "fail_threshold": fail_threshold,
            "priority": priority or "Chưa xác định",
            "actual_result": item.get("Actual Result", ""),
            "status": item.get("Status", "Not Run") or "Not Run",
            "tester": item.get("Tester", ""),
            "test_date": item.get("Test Date", ""),
            "evidence": item.get("Evidence / Log File", ""),
            "notes": notes,
            "alignment_warning": alignment_warning,
            "scope_note": CASE_SCOPE.get(case_id, ""),
        })
    return cases


def list_capture_sources() -> tuple[list[tuple[str, str]], str]:
    """Return (display label, Pulse/PipeWire source name) pairs and default."""
    raw = subprocess.run(
        ["pactl", "list", "short", "sources"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout
    sources = []
    for line in raw.splitlines():
        fields = line.split("\t")
        if len(fields) < 2:
            continue
        name = fields[1]
        if name.endswith(".monitor"):
            continue
        sources.append((name, name))

    default = subprocess.run(
        ["pactl", "get-default-source"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    return sources, default


def list_playback_sinks() -> tuple[list[str], str]:
    raw = subprocess.run(
        ["pactl", "list", "short", "sinks"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout
    sinks = [line.split("\t")[1] for line in raw.splitlines() if len(line.split("\t")) > 1]
    default = subprocess.run(
        ["pactl", "get-default-sink"],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    hk_sink = next((name for name in sinks if any(tag in name.lower() for tag in ("hk mic", "cf-ic", "haokai"))), None)
    return sinks, hk_sink or default


def analyze_wav(path: Path) -> dict:
    """Analyze PCM16 WAV in one-second chunks, including long recordings."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        rate = wav.getframerate()
        width = wav.getsampwidth()
        frames_total = wav.getnframes()
        if width != 2:
            raise ValueError(f"Cần WAV PCM16; tệp hiện có {width * 8}-bit.")
        if channels not in (1, 2):
            raise ValueError(f"Số kênh không được hỗ trợ: {channels}.")
        if frames_total == 0:
            raise ValueError("Tệp WAV không chứa mẫu âm thanh.")

        channel_peak = np.zeros(channels, dtype=np.float64)
        channel_sumsq = np.zeros(channels, dtype=np.float64)
        channel_dc = np.zeros(channels, dtype=np.float64)
        channel_clips = np.zeros(channels, dtype=np.int64)
        window_rms = []
        frames_read = 0
        while frames_read < frames_total:
            count = min(rate, frames_total - frames_read)
            block_raw = wav.readframes(count)
            block = np.frombuffer(block_raw, dtype="<i2")
            if not block.size:
                break
            block = block.reshape(-1, channels).astype(np.float64) / 32768.0
            channel_peak = np.maximum(channel_peak, np.max(np.abs(block), axis=0))
            channel_sumsq += np.sum(block * block, axis=0)
            channel_dc += np.sum(block, axis=0)
            channel_clips += np.count_nonzero(np.abs(block) >= 0.999, axis=0)
            window_rms.append(float(np.sqrt(np.mean(block * block))))
            frames_read += len(block)

    if frames_read == 0:
        raise ValueError("Không đọc được dữ liệu trong tệp WAV.")
    per_channel_rms = np.sqrt(channel_sumsq / frames_read)
    per_channel_dc = channel_dc / frames_read
    peak = float(np.max(channel_peak))
    rms = float(np.sqrt(np.sum(channel_sumsq) / (frames_read * channels)))
    clipped = int(np.sum(channel_clips))
    clip_percent = 100.0 * clipped / (frames_read * channels)
    dc = float(np.mean(per_channel_dc))
    active_windows = [v for v in window_rms if v > 1e-5]

    checks = [
        {
            "name": "clipping",
            "status": "PASS" if clipped == 0 else "WARN",
            "detail": "Không có mẫu gần full-scale." if clipped == 0 else "Có mẫu gần full-scale; kiểm tra gain/AGC.",
        },
        {
            "name": "headroom",
            "status": "PASS" if dbfs(peak) <= -1 else "WARN",
            "detail": "Còn ít nhất 1 dB headroom." if dbfs(peak) <= -1 else "Peak trên -1 dBFS.",
        },
        {
            "name": "input_level",
            "status": "WARN" if dbfs(rms) < -50 else "PASS",
            "detail": "Mức RMS rất thấp; kiểm tra có tiếng thử, khoảng cách và source." if dbfs(rms) < -50 else "Có tín hiệu số; nghe lại để đánh giá độ rõ lời nói.",
        },
    ]
    return {
        "duration_seconds": round(frames_read / rate, 3),
        "sample_rate_hz": rate,
        "channels": channels,
        "sample_format": "PCM 16-bit",
        "peak_dbfs": round(dbfs(peak), 2),
        "rms_dbfs": round(dbfs(rms), 2),
        "clipped_sample_percent": round(clip_percent, 5),
        "dc_offset_percent_fs": round(dc * 100, 4),
        "per_channel_peak_dbfs": [round(dbfs(v), 2) for v in channel_peak],
        "per_channel_rms_dbfs": [round(dbfs(v), 2) for v in per_channel_rms],
        "per_channel_dc_offset_percent_fs": [round(float(v) * 100, 4) for v in per_channel_dc],
        "window_rms_dbfs": [round(dbfs(v), 2) for v in window_rms],
        "quiet_window_count_below_minus_100_dbfs": sum(v <= 1e-5 for v in window_rms),
        "active_window_level_spread_db": (
            round(dbfs(max(active_windows)) - dbfs(min(active_windows)), 2)
            if len(active_windows) >= 2
            else None
        ),
        "checks": checks,
        "limitations": [
            "Các chỉ số dBFS mô tả bản thu số, không phải SPL đã hiệu chuẩn.",
            "SNR, độ nhạy, AOP, khoảng thu và AEC cần quy trình/thiết bị đo riêng.",
            "Cửa sổ yên lặng có thể là khoảng nghỉ; đối chiếu với bài nói thử trước khi kết luận mất tiếng.",
        ],
    }


class MicQCApp:
    STATUS_OPTIONS = ("Not Run", "In Progress", "Pass", "Fail", "Blocked", "Needs clarification")

    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("HK ArrayMic — Test Dashboard")
        root.geometry("1380x900")
        root.minsize(1080, 700)

        self.sources: list[tuple[str, str]] = []
        self.playback_sinks: list[str] = []
        self.process: subprocess.Popen | None = None
        self.playback_process: subprocess.Popen | None = None
        self.recording = False
        self.started_at = 0.0
        self.wav_path: Path | None = None
        self.record_metadata: dict = {}
        self.log_events: list[dict] = []
        self.step_vars: list[tk.BooleanVar] = []
        self.step_widgets: list[ttk.Checkbutton] = []
        self.selected_case_id: str | None = None
        self.session_started = datetime.now().astimezone().isoformat(timespec="seconds")
        self.test_cases: list[dict] = []
        self.case_by_id: dict[str, dict] = {}
        self.case_states: dict[str, dict] = {}
        self.session_path: Path | None = None

        self.source_var = tk.StringVar()
        self.rate_var = tk.StringVar(value="48000")
        self.channels_var = tk.StringVar(value="2")
        self.mode_var = tk.StringVar(value=next(iter(TEST_MODES)))
        self.mode_help_var = tk.StringVar(value=TEST_MODES[self.mode_var.get()]["help"])
        self.dut_var = tk.StringVar(value="Unit 001")
        self.revision_var = tk.StringVar(value="PB1")
        self.tester_var = tk.StringVar()
        self.take_var = tk.StringVar(value="01")
        self.distance_var = tk.StringVar()
        self.direction_var = tk.StringVar(value="0")
        self.spl_var = tk.StringVar()
        self.case_note_var = tk.StringVar()
        self.reference_var = tk.StringVar()
        self.play_reference_var = tk.BooleanVar(value=False)
        self.sink_var = tk.StringVar()
        self.folder_var = tk.StringVar(value=str(Path.home() / "AudioRecordings"))
        self.elapsed_var = tk.StringVar(value="00:00")
        self.case_status_var = tk.StringVar(value="Not Run")
        self.run_state_var = tk.StringVar(value="READY")
        self.progress_text_var = tk.StringVar(value="0 / 10 test case đã kết thúc")

        workbook = Path(__file__).with_name("MIC's test case.xlsx")
        try:
            self.test_cases = load_test_cases(workbook)
        except Exception as exc:
            self.workbook_error = str(exc)
        else:
            self.workbook_error = ""
        self.case_by_id = {case["id"]: case for case in self.test_cases}
        for case in self.test_cases:
            self.case_states[case["id"]] = {
                "status": case["status"] if case["status"] in self.STATUS_OPTIONS else "Not Run",
                "actual_result": case["actual_result"],
                "steps_done": [],
                "evidence": [case["evidence"]] if case["evidence"] else [],
                "notes": case["notes"],
            }

        self._build_ui()
        self.refresh_audio_routes()
        self._load_case_list()
        if self.test_cases:
            first = self.test_cases[0]["id"]
            self.case_tree.selection_set(first)
            self._select_case(first)
        if self.workbook_error:
            self._log(f"Không đọc được test case workbook: {self.workbook_error}", "error")
        self._log("Dashboard sẵn sàng.")
        self.root.after(250, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="HK ArrayMic Test Dashboard", font=("TkDefaultFont", 18, "bold")).pack(side="left")
        ttk.Label(header, text="MIC-001 → MIC-010 · phiên test có log", foreground="#47707b").pack(side="left", padx=14, pady=(6, 0))
        ttk.Button(header, text="Lưu phiên", command=self.save_session).pack(side="right")

        audio_box = ttk.LabelFrame(outer, text="Kết nối và định dạng thu", padding=8)
        audio_box.pack(fill="x", pady=(0, 8))
        ttk.Label(audio_box, text="Input source:").grid(row=0, column=0, sticky="w")
        self.source_combo = ttk.Combobox(audio_box, textvariable=self.source_var, state="readonly", width=66)
        self.source_combo.grid(row=0, column=1, sticky="ew", padx=6)
        self.refresh_button = ttk.Button(audio_box, text="Làm mới", command=self.refresh_audio_routes)
        self.refresh_button.grid(row=0, column=2, padx=(0, 14))
        ttk.Label(audio_box, text="Rate:").grid(row=0, column=3, sticky="e")
        self.rate_combo = ttk.Combobox(audio_box, textvariable=self.rate_var, values=("48000", "16000"), state="readonly", width=9)
        self.rate_combo.grid(row=0, column=4, padx=6)
        ttk.Label(audio_box, text="Channels:").grid(row=0, column=5, sticky="e")
        self.channels_combo = ttk.Combobox(audio_box, textvariable=self.channels_var, values=("2", "1"), state="readonly", width=5)
        self.channels_combo.grid(row=0, column=6, padx=(6, 10))
        ttk.Label(audio_box, text="DUT:").grid(row=1, column=0, sticky="w", pady=(7, 0))
        self.dut_entry = ttk.Entry(audio_box, textvariable=self.dut_var, width=19)
        self.dut_entry.grid(row=1, column=1, sticky="w", padx=6, pady=(7, 0))
        ttk.Label(audio_box, text="Revision:").grid(row=1, column=2, sticky="e", pady=(7, 0))
        self.revision_combo = ttk.Combobox(audio_box, textvariable=self.revision_var, values=("PB1", "PB2", "Prototype"), width=12)
        self.revision_combo.grid(row=1, column=3, sticky="w", padx=6, pady=(7, 0))
        ttk.Label(audio_box, text="Tester:").grid(row=1, column=4, sticky="e", pady=(7, 0))
        self.tester_entry = ttk.Entry(audio_box, textvariable=self.tester_var, width=22)
        self.tester_entry.grid(row=1, column=5, columnspan=2, sticky="w", padx=6, pady=(7, 0))
        audio_box.columnconfigure(1, weight=1)

        panes = ttk.Panedwindow(outer, orient="horizontal")
        panes.pack(fill="both", expand=True)
        left = ttk.Frame(panes, width=245)
        center = ttk.Frame(panes, width=720)
        right = ttk.Frame(panes, width=320)
        panes.add(left, weight=1)
        panes.add(center, weight=4)
        panes.add(right, weight=2)

        case_box = ttk.LabelFrame(left, text="Test plan · Microphone", padding=6)
        case_box.pack(fill="both", expand=True)
        self.case_tree = ttk.Treeview(case_box, columns=("status",), show="tree headings", selectmode="browse")
        self.case_tree.heading("#0", text="Test case")
        self.case_tree.heading("status", text="Status")
        self.case_tree.column("#0", width=158, minwidth=135, stretch=True)
        self.case_tree.column("status", width=72, minwidth=64, stretch=False, anchor="center")
        case_scroll = ttk.Scrollbar(case_box, orient="vertical", command=self.case_tree.yview)
        self.case_tree.configure(yscrollcommand=case_scroll.set)
        self.case_tree.pack(side="left", fill="both", expand=True)
        case_scroll.pack(side="right", fill="y")
        self.case_tree.bind("<<TreeviewSelect>>", self._on_case_selected)

        case_head = ttk.Frame(center)
        case_head.pack(fill="x", pady=(0, 6))
        title_box = ttk.Frame(case_head)
        title_box.pack(side="left", fill="x", expand=True)
        self.case_id_label = ttk.Label(title_box, text="Chưa chọn test case", foreground="#47707b")
        self.case_id_label.pack(anchor="w")
        self.case_title_label = ttk.Label(title_box, text="", font=("TkDefaultFont", 15, "bold"), wraplength=590)
        self.case_title_label.pack(anchor="w")
        status_box = ttk.Frame(case_head)
        status_box.pack(side="right", padx=(8, 0))
        ttk.Label(status_box, text="Trạng thái").pack(anchor="w")
        self.status_combo = ttk.Combobox(status_box, textvariable=self.case_status_var, values=self.STATUS_OPTIONS, state="readonly", width=19)
        self.status_combo.pack()
        self.status_combo.bind("<<ComboboxSelected>>", self._on_status_changed)

        guide_box = ttk.LabelFrame(center, text="Hướng dẫn tester · setup · phép đo", padding=6)
        guide_box.pack(fill="both", expand=True)
        self.guide_text = tk.Text(guide_box, wrap="word", height=16, font=("TkDefaultFont", 10), state="disabled", padx=8, pady=6)
        guide_scroll = ttk.Scrollbar(guide_box, orient="vertical", command=self.guide_text.yview)
        self.guide_text.configure(yscrollcommand=guide_scroll.set)
        self.guide_text.pack(side="left", fill="both", expand=True)
        guide_scroll.pack(side="right", fill="y")

        step_box = ttk.LabelFrame(center, text="Các bước test · tích bước sau khi hoàn tất", padding=7)
        step_box.pack(fill="x", pady=(7, 0))
        self.steps_frame = ttk.Frame(step_box)
        self.steps_frame.pack(fill="x")
        self.steps_count_var = tk.StringVar(value="0/0 bước")
        ttk.Label(step_box, textvariable=self.steps_count_var, foreground="#47707b").pack(anchor="e", pady=(3, 0))

        result_box = ttk.LabelFrame(center, text="Kết quả thực tế / ghi chú của tester", padding=7)
        result_box.pack(fill="x", pady=(7, 0))
        self.actual_text = tk.Text(result_box, height=3, wrap="word", font=("TkDefaultFont", 10))
        self.actual_text.pack(fill="x")
        self.actual_text.bind("<FocusOut>", self._save_current_case_state)
        result_fields = ttk.Frame(result_box)
        result_fields.pack(fill="x", pady=(6, 0))
        ttk.Label(result_fields, text="Lượt:").pack(side="left")
        self.take_entry = ttk.Entry(result_fields, textvariable=self.take_var, width=6)
        self.take_entry.pack(side="left", padx=(4, 12))
        ttk.Label(result_fields, text="Khoảng cách m:").pack(side="left")
        self.distance_entry = ttk.Entry(result_fields, textvariable=self.distance_var, width=7)
        self.distance_entry.pack(side="left", padx=(4, 12))
        ttk.Label(result_fields, text="Góc °:").pack(side="left")
        self.direction_combo = ttk.Combobox(result_fields, textvariable=self.direction_var, values=tuple(str(v) for v in range(0, 360, 45)), width=6)
        self.direction_combo.pack(side="left", padx=(4, 12))
        ttk.Label(result_fields, text="SPL chuẩn:").pack(side="left")
        self.spl_entry = ttk.Entry(result_fields, textvariable=self.spl_var, width=7)
        self.spl_entry.pack(side="left", padx=(4, 3))
        ttk.Label(result_fields, text="dB SPL").pack(side="left")
        note_row = ttk.Frame(result_box)
        note_row.pack(fill="x", pady=(6, 0))
        ttk.Label(note_row, text="Ghi chú / sai lệch:").pack(side="left")
        self.case_note_entry = ttk.Entry(note_row, textvariable=self.case_note_var)
        self.case_note_entry.pack(side="left", fill="x", expand=True, padx=(7, 0))
        self.case_note_entry.bind("<FocusOut>", self._save_current_case_state)

        capture_box = ttk.LabelFrame(center, text="Thu bằng source đã chọn", padding=7)
        capture_box.pack(fill="x", pady=(7, 0))
        ttk.Label(capture_box, text="Profile:").grid(row=0, column=0, sticky="w")
        self.mode_combo = ttk.Combobox(capture_box, textvariable=self.mode_var, values=tuple(TEST_MODES), state="readonly", width=31)
        self.mode_combo.grid(row=0, column=1, sticky="w", padx=5)
        self.mode_combo.bind("<<ComboboxSelected>>", self._on_mode_changed)
        self.play_reference_check = ttk.Checkbutton(capture_box, text="Phát WAV tham chiếu khi thu", variable=self.play_reference_var)
        self.play_reference_check.grid(row=0, column=2, sticky="w", padx=8)
        self.start_button = ttk.Button(capture_box, text="● Bắt đầu ghi", command=self.start_recording)
        self.start_button.grid(row=0, column=3, padx=4)
        self.stop_button = ttk.Button(capture_box, text="■ Dừng / lưu", command=self.stop_recording, state="disabled")
        self.stop_button.grid(row=0, column=4, padx=4)
        ttk.Label(capture_box, text="WAV tham chiếu:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.reference_entry = ttk.Entry(capture_box, textvariable=self.reference_var)
        self.reference_entry.grid(row=1, column=1, columnspan=3, sticky="ew", padx=5, pady=(6, 0))
        self.reference_button = ttk.Button(capture_box, text="Chọn…", command=self.choose_reference)
        self.reference_button.grid(row=1, column=4, padx=4, pady=(6, 0))
        ttk.Label(capture_box, text="Sink:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.sink_combo = ttk.Combobox(capture_box, textvariable=self.sink_var, state="readonly")
        self.sink_combo.grid(row=2, column=1, columnspan=4, sticky="ew", padx=5, pady=(6, 0))
        ttk.Label(capture_box, text="Thư mục lưu:").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.folder_entry = ttk.Entry(capture_box, textvariable=self.folder_var)
        self.folder_entry.grid(row=3, column=1, columnspan=3, sticky="ew", padx=5, pady=(6, 0))
        self.browse_button = ttk.Button(capture_box, text="Chọn…", command=self.choose_folder)
        self.browse_button.grid(row=3, column=4, padx=4, pady=(6, 0))
        ttk.Label(capture_box, textvariable=self.mode_help_var, wraplength=600, foreground="#47707b").grid(row=4, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self.elapsed_label = ttk.Label(capture_box, textvariable=self.elapsed_var, font=("TkDefaultFont", 11, "bold"))
        self.elapsed_label.grid(row=0, column=5, padx=(8, 0))
        for col in (1, 2, 3):
            capture_box.columnconfigure(col, weight=1)

        log_box = ttk.LabelFrame(right, text="Log tiến trình", padding=7)
        log_box.pack(fill="both", expand=True)
        log_head = ttk.Frame(log_box)
        log_head.pack(fill="x", pady=(0, 6))
        self.run_state_label = ttk.Label(log_head, textvariable=self.run_state_var, foreground="#24784f", font=("TkDefaultFont", 10, "bold"))
        self.run_state_label.pack(side="left")
        ttk.Button(log_head, text="Xóa log", command=self.clear_log).pack(side="right")
        self.session_progress = ttk.Progressbar(log_box, mode="determinate", maximum=max(1, len(self.test_cases)))
        self.session_progress.pack(fill="x")
        ttk.Label(log_box, textvariable=self.progress_text_var).pack(anchor="w", pady=(4, 8))
        self.record_progress = ttk.Progressbar(log_box, mode="indeterminate")
        self.record_progress.pack(fill="x", pady=(0, 7))
        self.log_text = tk.Text(log_box, wrap="word", height=30, font=("TkFixedFont", 9), state="disabled")
        self.log_text.tag_configure("info", foreground="#355b6b")
        self.log_text.tag_configure("success", foreground="#24784f")
        self.log_text.tag_configure("warning", foreground="#9b6515")
        self.log_text.tag_configure("error", foreground="#b33832")
        log_scroll = ttk.Scrollbar(log_box, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        self.case_status_var.trace_add("write", lambda *_: self._refresh_progress())

    def _load_case_list(self):
        self.case_tree.delete(*self.case_tree.get_children())
        for case in self.test_cases:
            state = self.case_states[case["id"]]
            self.case_tree.insert("", "end", iid=case["id"], text=f"{case['id']}  {case['objective']}", values=(state["status"],))
        self._refresh_progress()

    def _refresh_audio_routes(self):
        if shutil.which("pactl") is None or shutil.which("parecord") is None:
            self._log("Thiếu pactl hoặc parecord; cần PulseAudio utilities/PipeWire Pulse.", "error")
            return
        try:
            self.sources, default = list_capture_sources()
            names = [name for name, _ in self.sources]
            self.source_combo["values"] = names
            hk = next((name for name in names if any(tag in name.lower() for tag in ("hk mic", "cf-ic", "haokai", "arraymic"))), None)
            source = hk or (default if default in names else (names[0] if names else ""))
            self.source_var.set(source)
            sinks, default_sink = list_playback_sinks()
            self.playback_sinks = sinks
            self.sink_combo["values"] = sinks
            hk_sink = next((name for name in sinks if any(tag in name.lower() for tag in ("hk mic", "cf-ic", "haokai"))), None)
            self.sink_var.set(hk_sink or (default_sink if default_sink in sinks else (sinks[0] if sinks else "")))
            self._log(f"Audio routes refreshed: input={source or 'none'}; outputs={len(sinks)}.", "success" if source else "warning")
        except Exception as exc:
            self._log(f"Không lấy được danh sách source/sink: {exc}", "error")

    def _load_steps(self, case: dict):
        for widget in self.step_widgets:
            widget.destroy()
        self.step_vars.clear()
        self.step_widgets.clear()
        state = self.case_states[case["id"]]
        completed = set(state.get("steps_done", []))
        steps = case.get("steps", []) or ["Chưa có quy trình trong workbook."]
        for index, step in enumerate(steps):
            variable = tk.BooleanVar(value=index in completed)
            widget = ttk.Checkbutton(
                self.steps_frame,
                text=step,
                variable=variable,
                command=lambda i=index, var=variable: self._on_step_toggled(i, var),
            )
            widget.pack(anchor="w", fill="x", pady=1)
            self.step_vars.append(variable)
            self.step_widgets.append(widget)
        self._refresh_step_count()

    def _case_guide(self, case: dict) -> str:
        lines = [
            f"MỤC TIÊU\n{case['objective']}",
            f"YÊU CẦU / NGUỒN\n{case['requirement']}",
            f"SETUP\n{case['setup']}",
            f"ĐIỀU KIỆN\n{case['conditions']}",
            f"THIẾT BỊ ĐO\n{case['equipment']}",
            f"PHƯƠNG PHÁP ĐO\n{case['method']}",
            f"KẾT QUẢ MONG ĐỢI\n{case['expected']}",
            f"PASS CRITERIA\n{case['pass_criteria'] or 'Chưa được xác định trong cột tương ứng của workbook.'}",
            f"FAIL / CRITICAL THRESHOLD\n{case['fail_threshold'] or 'Chưa xác định.'}",
            f"ƯU TIÊN\n{case['priority']}",
        ]
        if case["alignment_warning"]:
            lines.append(
                "CẦN RÀ SOÁT WORKBOOK\n"
                "Các ô của dòng này có vẻ lệch cột: nội dung Fail if nằm trong Pass Criteria, "
                "Critical nằm trong Fail/Critical Threshold, ghi chú nằm trong Priority. "
                "Đang hiển thị theo nội dung ô nhưng không tự đánh giá Pass/Fail."
            )
        if case["notes"]:
            lines.append(f"GHI CHÚ / SAI LỆCH\n{case['notes']}")
        if case["scope_note"]:
            lines.append(f"PHẠM VI PHẦN MỀM\n{case['scope_note']}")
        lines.append("LƯU Ý\nApp lưu WAV và mức số dBFS. Không quy đổi thành SPL hoặc xác nhận tiêu chuẩn âm học nếu thiếu hiệu chuẩn.")
        return "\n\n".join(lines)

    def _select_case(self, case_id: str):
        if case_id not in self.case_by_id:
            return
        if self.selected_case_id and self.selected_case_id != case_id:
            self._save_current_case_state()
        self.selected_case_id = case_id
        case = self.case_by_id[case_id]
        state = self.case_states[case_id]
        self.case_id_label.configure(text=f"{case_id} · {case['requirement']} · {case['priority']}")
        self.case_title_label.configure(text=case["objective"])
        self.case_status_var.set(state["status"])
        self.guide_text.configure(state="normal")
        self.guide_text.delete("1.0", "end")
        self.guide_text.insert("1.0", self._case_guide(case))
        self.guide_text.configure(state="disabled")
        self.actual_text.delete("1.0", "end")
        self.actual_text.insert("1.0", state.get("actual_result", ""))
        self.case_note_var.set(state.get("notes", ""))
        self._load_steps(case)
        self._log(f"Đã chọn {case_id}: {case['objective']}.")

    def _on_case_selected(self, event=None):
        selection = self.case_tree.selection()
        if selection:
            self._select_case(selection[0])

    def _save_current_case_state(self, event=None):
        case_id = self.selected_case_id
        if not case_id or case_id not in self.case_states:
            return
        state = self.case_states[case_id]
        state["status"] = self.case_status_var.get() or state["status"]
        state["actual_result"] = self.actual_text.get("1.0", "end-1c")
        state["notes"] = self.case_note_var.get()
        state["tester"] = self.tester_var.get().strip()
        state["dut"] = self.dut_var.get().strip()
        state["revision"] = self.revision_var.get().strip()
        state["steps_done"] = [i for i, var in enumerate(self.step_vars) if var.get()]

    def _on_status_changed(self, event=None):
        self._save_current_case_state()
        case_id = self.selected_case_id
        if case_id:
            self.case_tree.set(case_id, "status", self.case_status_var.get())
            self._log(f"{case_id}: status → {self.case_status_var.get()}.", "success" if self.case_status_var.get() == "Pass" else "info")
            self._refresh_progress()
            self._save_session_file(silent=True)

    def _on_step_toggled(self, index: int, variable: tk.BooleanVar):
        self._save_current_case_state()
        self._refresh_step_count()
        if self.selected_case_id:
            state = self.case_states[self.selected_case_id]
            label = "hoàn tất" if variable.get() else "mở lại"
            self._log(f"{self.selected_case_id}: bước {index + 1} {label}.")
            self._save_session_file(silent=True)

    def _refresh_step_count(self):
        total = len(self.step_vars)
        done = sum(var.get() for var in self.step_vars)
        self.steps_count_var.set(f"{done}/{total} bước hoàn tất")

    def _refresh_progress(self):
        finished = sum(1 for state in self.case_states.values() if state["status"] in ("Pass", "Fail", "Blocked"))
        self.session_progress.configure(maximum=max(1, len(self.test_cases)), value=finished)
        self.progress_text_var.set(f"{finished} / {len(self.test_cases)} test case đã kết thúc")

    def _log(self, message: str, level: str = "info"):
        timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
        event = {"timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), "level": level, "message": message}
        self.log_events.append(event)
        if hasattr(self, "log_text"):
            self.log_text.configure(state="normal")
            self.log_text.insert("end", f"{timestamp}  {message}\n", level if level in ("info", "success", "warning", "error") else "info")
            self.log_text.see("end")
            self.log_text.configure(state="disabled")

    def clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._log("Log hiển thị đã xóa; log phiên đã lưu vẫn được giữ.")

    def _refresh_progress_status(self, state: str):
        self.run_state_var.set(state)
        color = {"READY": "#24784f", "RECORDING": "#087f8c", "ERROR": "#b33832", "SAVING": "#9b6515"}.get(state, "#47707b")
        self.run_state_label.configure(foreground=color)

    def refresh_audio_routes(self):
        if shutil.which("pactl") is None or shutil.which("parecord") is None:
            self._log("Thiếu pactl hoặc parecord; cần PulseAudio utilities/PipeWire Pulse.", "error")
            return
        try:
            self.sources, default = list_capture_sources()
            names = [name for name, _ in self.sources]
            self.source_combo["values"] = names
            hk = next((name for name in names if any(tag in name.lower() for tag in ("hk mic", "cf-ic", "haokai", "arraymic"))), None)
            source = hk or (default if default in names else (names[0] if names else ""))
            self.source_var.set(source)
            sinks, default_sink = list_playback_sinks()
            self.playback_sinks = sinks
            self.sink_combo["values"] = sinks
            hk_sink = next((name for name in sinks if any(tag in name.lower() for tag in ("hk mic", "cf-ic", "haokai"))), None)
            self.sink_var.set(hk_sink or (default_sink if default_sink in sinks else (sinks[0] if sinks else "")))
            self._log(f"Audio routes refreshed: input={source or 'none'}; outputs={len(sinks)}.", "success" if source else "warning")
        except Exception as exc:
            self._refresh_progress_status("ERROR")
            self._log(f"Không lấy được danh sách source/sink: {exc}", "error")

    def _on_mode_changed(self, event=None):
        mode = self.mode_var.get()
        self.mode_help_var.set(TEST_MODES[mode]["help"])
        if TEST_MODES[mode]["key"] == "aec":
            hk_sink = next((sink for sink in self.playback_sinks if any(tag in sink.lower() for tag in ("hk mic", "cf-ic", "haokai"))), None)
            if hk_sink:
                self.sink_var.set(hk_sink)

    def choose_reference(self):
        selected = filedialog.askopenfilename(
            initialdir=str(Path(self.reference_var.get()).expanduser().parent) if self.reference_var.get() else str(Path.home()),
            filetypes=(("Âm thanh WAV", "*.wav"), ("Tất cả tệp", "*")),
        )
        if selected:
            self.reference_var.set(selected)
            self._log(f"Đã chọn reference WAV: {selected}")

    def choose_folder(self):
        folder = filedialog.askdirectory(initialdir=self.folder_var.get() or str(Path.home()))
        if folder:
            self.folder_var.set(folder)

    def _set_recording_controls(self, active: bool):
        self.recording = active
        self.start_button.configure(state="disabled" if active else "normal")
        self.stop_button.configure(state="normal" if active else "disabled")
        self.case_tree.configure(selectmode="none" if active else "browse")
        for widget in (self.source_combo, self.rate_combo, self.channels_combo, self.mode_combo, self.revision_combo):
            widget.configure(state="disabled" if active else "readonly")
        for widget in (self.dut_entry, self.tester_entry, self.take_entry, self.distance_entry, self.spl_entry, self.case_note_entry, self.reference_entry, self.folder_entry):
            widget.configure(state="disabled" if active else "normal")
        for widget in (self.direction_combo, self.sink_combo):
            widget.configure(state="disabled" if active else "readonly")
        for widget in (self.play_reference_check, self.reference_button, self.browse_button, self.refresh_button):
            widget.configure(state="disabled" if active else "normal")
        self.status_combo.configure(state="disabled" if active else "readonly")

    def start_recording(self):
        if self.recording:
            return
        if not self.selected_case_id:
            messagebox.showerror("Chưa chọn test case", "Chọn test case ở danh sách bên trái trước khi ghi.")
            return
        source = self.source_var.get().strip()
        if not source:
            messagebox.showerror("Chưa có input source", "Cắm mic rồi bấm Làm mới.")
            return
        try:
            rate = int(self.rate_var.get())
            channels = int(self.channels_var.get())
            if rate not in (16000, 48000) or channels not in (1, 2):
                raise ValueError("Chỉ hỗ trợ 16/48 kHz và mono/stereo.")
            folder = Path(self.folder_var.get()).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            case = self.case_by_id[self.selected_case_id]
            self._save_current_case_state()
            case_state = self.case_states[case["id"]]
            mode = self.mode_var.get()
            mode_key = TEST_MODES[mode]["key"]
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            angle = self.direction_var.get().strip()
            take = self.take_var.get().strip() or "01"
            safe_angle = re.sub(r"[^A-Za-z0-9_-]+", "_", angle) if angle else "na"
            safe_take = re.sub(r"[^A-Za-z0-9_-]+", "_", take)
            wav_path = folder / f"{case['id']}_{mode_key}_a{safe_angle}_r{safe_take}_{stamp}_{rate}Hz_{channels}ch.wav"
            reference_path = Path(self.reference_var.get()).expanduser() if self.reference_var.get().strip() else None
            should_play_reference = bool(self.play_reference_var.get())
            sink = self.sink_var.get().strip()
            if should_play_reference:
                if reference_path is None or not reference_path.is_file():
                    raise ValueError("Chọn một WAV tham chiếu hợp lệ trước khi bật phát đồng thời.")
                if shutil.which("paplay") is None:
                    raise RuntimeError("Không tìm thấy paplay để phát WAV tham chiếu.")
                if not sink:
                    raise ValueError("Chọn đầu ra loa để phát WAV tham chiếu.")
            self.process = subprocess.Popen(
                ["parecord", "--device", source, "--file-format=wav", "--format=s16le", "--rate", str(rate), "--channels", str(channels), str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            time.sleep(0.15)
            if self.process.poll() is not None:
                detail = self.process.stderr.read().decode("utf-8", errors="replace").strip()
                self.process = None
                raise RuntimeError(detail or "parecord dừng trước khi bắt đầu thu.")

            self.wav_path = wav_path
            self.record_metadata = {
                "test_case_id": case["id"],
                "test_objective": case["objective"],
                "requirement": case["requirement"],
                "expected_result": case["expected"],
                "pass_criteria": case["pass_criteria"],
                "fail_threshold": case["fail_threshold"],
                "priority": case["priority"],
                "workbook_column_alignment_warning": case["alignment_warning"],
                "test_mode": mode,
                "test_mode_key": mode_key,
                "take": take,
                "dut": self.dut_var.get().strip(),
                "revision": self.revision_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "distance_m": self.distance_var.get().strip() or None,
                "direction_degrees": angle or None,
                "calibrated_spl_db_spl": self.spl_var.get().strip() or None,
                "case_note": self.case_note_var.get().strip(),
                "test_steps_completed": case_state["steps_done"],
                "actual_result_before_recording": case_state["actual_result"],
                "playback_reference_enabled": should_play_reference,
                "playback_reference_file": str(reference_path) if should_play_reference and reference_path else None,
                "playback_sink": sink if should_play_reference else None,
                "source": source,
            }
            self.started_at = time.monotonic()
            self.elapsed_var.set("00:00")
            self._set_recording_controls(True)
            self._refresh_progress_status("RECORDING")
            self.record_progress.start(12)
            self.case_status_var.set("In Progress")
            self.case_tree.set(case["id"], "status", "In Progress")
            self._log(f"{case['id']} recording started: {wav_path.name} ({rate} Hz, {channels} ch).", "success")
            if TEST_MODES[mode]["key"] == "aec" and not should_play_reference:
                self._log("AEC profile đang thu nhưng chưa phát far-end reference; đây chưa phải lượt AEC hoàn chỉnh.", "warning")
            if should_play_reference and reference_path is not None:
                self.playback_process = subprocess.Popen(
                    ["paplay", "--device", sink, str(reference_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                time.sleep(0.1)
                if self.playback_process.poll() is not None:
                    detail = self.playback_process.stderr.read().decode("utf-8", errors="replace").strip()
                    self.playback_process = None
                    self._log(f"Không phát được WAV tham chiếu: {detail or 'paplay stopped'}", "error")
                    self.stop_recording()
                    return
                self._log(f"Reference playback started on {sink}: {reference_path.name}.", "success")
            self._save_case_state()
        except Exception as exc:
            if self.recording:
                self.stop_recording()
            self.process = None
            self._refresh_progress_status("ERROR")
            self._log(f"Không bắt đầu được bản ghi: {exc}", "error")
            messagebox.showerror("Không bắt đầu được", str(exc))

    def stop_recording(self):
        if not self.recording:
            return
        self._refresh_progress_status("SAVING")
        self._set_recording_controls(False)
        self.record_progress.stop()
        playback_error = self._stop_child_process(self.playback_process)
        self.playback_process = None
        error_text = self._stop_child_process(self.process)
        self.process = None
        self._log("Recorder stopped; finalizing WAV and calculating metrics.")
        try:
            if self.wav_path is None or not self.wav_path.exists():
                raise RuntimeError(error_text or "Không tạo được WAV.")
            report = analyze_wav(self.wav_path)
            report.update(self.record_metadata)
            report["recorded_at_local"] = datetime.now().astimezone().isoformat(timespec="seconds")
            report["wav_file"] = str(self.wav_path)
            json_path = self.wav_path.with_suffix(".json")
            json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            case_id = self.record_metadata.get("test_case_id")
            if case_id in self.case_states:
                self.case_states[case_id]["evidence"].append(str(self.wav_path))
                current = self.case_states[case_id].get("actual_result", "").strip()
                summary = f"WAV {self.wav_path.name}: {report['duration_seconds']} s, RMS {report['rms_dbfs']} dBFS, peak {report['peak_dbfs']} dBFS."
                self.actual_text.delete("1.0", "end")
                self.actual_text.insert("1.0", (current + "\n" + summary).strip())
                self._save_current_case_state()
            self._log(f"WAV saved: {self.wav_path}", "success")
            self._log(f"Audio metrics: RMS {report['rms_dbfs']} dBFS; peak {report['peak_dbfs']} dBFS; clipping {report['clipped_sample_percent']}%.", "info")
            self._log(f"QC JSON saved: {json_path}", "success")
            if error_text:
                self._log(f"parecord: {error_text}", "warning")
            if playback_error:
                self._log(f"paplay: {playback_error}", "warning")
            self._refresh_progress_status("READY")
            self._save_session_file(silent=True)
        except Exception as exc:
            self._refresh_progress_status("ERROR")
            self._log(f"Lỗi khi chốt bản ghi: {exc}", "error")
            messagebox.showerror("Lỗi khi chốt bản ghi", str(exc))
        finally:
            self.wav_path = None
            self.record_metadata = {}

    @staticmethod
    def _stop_child_process(proc: subprocess.Popen | None) -> str:
        if proc is None:
            return ""
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            _, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
        return stderr.decode("utf-8", errors="replace").strip() if stderr else ""

    def _save_case_state(self):
        self._save_current_case_state()
        self._save_session_file(silent=True)

    def save_session(self):
        self._save_current_case_state()
        self._save_session_file(silent=False)

    def _save_session_file(self, silent: bool):
        if not self.case_states:
            return
        try:
            folder = Path(self.folder_var.get()).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            if self.session_path is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                self.session_path = folder / f"HK_ArrayMic_session_{stamp}.json"
            payload = {
                "session_started": self.session_started,
                "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "dut": self.dut_var.get().strip(),
                "revision": self.revision_var.get().strip(),
                "tester": self.tester_var.get().strip(),
                "cases": self.case_states,
                "log": self.log_events,
            }
            self.session_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if not silent:
                self._log(f"Test session saved: {self.session_path}", "success")
        except Exception as exc:
            if not silent:
                messagebox.showerror("Không lưu được phiên", str(exc))
            else:
                self._log(f"Không lưu được session JSON: {exc}", "error")

    def _poll(self):
        if self.recording:
            if self.process is None or self.process.poll() is not None:
                self._log("Recorder process stopped unexpectedly.", "error")
                self.stop_recording()
            else:
                elapsed = int(time.monotonic() - self.started_at)
                self.elapsed_var.set(f"{elapsed // 60:02d}:{elapsed % 60:02d}")
                self.run_state_var.set(f"RECORDING · {elapsed // 60:02d}:{elapsed % 60:02d}")
                if self.playback_process is not None and self.playback_process.poll() is not None:
                    _, err = self.playback_process.communicate()
                    detail = err.decode("utf-8", errors="replace").strip() if err else ""
                    self.playback_process = None
                    self._log("Reference playback ended." + (f" {detail}" if detail else ""))
        self.root.after(250, self._poll)

    def _on_close(self):
        if self.recording:
            self.stop_recording()
        self._save_current_case_state()
        self._save_session_file(silent=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    MicQCApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()


