from __future__ import annotations
from pathlib import Path
import subprocess
import tempfile
import os
import shutil

from PySide6.QtCore import QObject, QThread, Signal, Qt, QSettings
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QSlider, QSplitter, QVBoxLayout, QWidget,
)

from ..core.backends import RealESRGANBackend, RIFEBackend
from ..core.pipeline import VideoPipeline
from ..core.probe import check_compatibility, probe_video
from ..core.model_catalog import MODELS, MODELS_DIR, download_model, format_size, model_is_downloaded
from ..core.engine_setup import DEFAULT_ENGINE_REPO
from ..core.profiles import OUTPUT_PROFILES, profile_output_size


class Worker(QObject):
    progress = Signal(int, str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, pipeline, source, output, profile):
        super().__init__()
        self.pipeline, self.source, self.output, self.profile = pipeline, source, output, profile

    def run(self):
        try:
            backend = self.pipeline.backend
            if hasattr(backend, "prepare"):
                backend.prepare(lambda percent, status: self.progress.emit(round(percent * 0.65), status))
            result = self.pipeline.process(
                self.source, self.output, self.profile,
                lambda percent, status: self.progress.emit(65 + round(percent * 0.35), status),
            )
            self.done.emit(str(result))
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelDownloadWorker(QObject):
    progress = Signal(int, str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, models_dir: Path, model):
        super().__init__()
        self.models_dir, self.model = models_dir, model

    def run(self):
        try:
            download_model(self.model, self.models_dir, lambda p, s: self.progress.emit(p, s))
            self.done.emit(self.model.key)
        except Exception as exc:
            self.failed.emit(str(exc))


class CompareView(QFrame):
    """Single preview canvas with an adjustable before/after reveal."""
    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 220)
        self.setFrameShape(QFrame.StyledPanel)
        self.before_pixmap = QPixmap()
        self.after_pixmap = QPixmap()
        self.position = 0.5
        self.setStyleSheet("QFrame { background: #101722; border: 1px solid #2b3949; border-radius: 8px; }")

    def set_images(self, before: Path | None, after: Path | None):
        self.before_pixmap = QPixmap(str(before)) if before else QPixmap()
        self.after_pixmap = QPixmap(str(after)) if after else QPixmap()
        self.update()

    def set_position(self, value: int):
        self.position = value / 100
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        from PySide6.QtGui import QPainter, QPen, QColor, QPalette
        from PySide6.QtCore import QRect
        painter = QPainter(self)
        try:
            rect = self.contentsRect().adjusted(8, 8, -8, -8)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            if self.before_pixmap.isNull() and self.after_pixmap.isNull():
                painter.setPen(self.palette().color(QPalette.ColorRole.PlaceholderText))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Import a video to preview a frame")
                return
            base = self.before_pixmap if not self.before_pixmap.isNull() else self.after_pixmap
            scaled = base.scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            image_rect = QRect(0, 0, scaled.width(), scaled.height())
            image_rect.moveCenter(rect.center())
            if not self.before_pixmap.isNull():
                before = self.before_pixmap.scaled(image_rect.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                painter.drawPixmap(image_rect, before)
            split_x = image_rect.left() + int(image_rect.width() * self.position)
            if not self.after_pixmap.isNull() and self.position > 0:
                after = self.after_pixmap.scaled(image_rect.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                painter.save()
                painter.setClipRect(QRect(image_rect.left(), image_rect.top(), split_x - image_rect.left(), image_rect.height()))
                painter.drawPixmap(image_rect, after)
                painter.restore()
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawLine(split_x, image_rect.top(), split_x, image_rect.bottom())
            painter.setPen(QPen(QColor("#111111"), 1))
            painter.drawText(image_rect.adjusted(10, 10, -10, -10), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, "AFTER")
            painter.drawText(image_rect.adjusted(10, 10, -10, -10), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight, "BEFORE")
        finally:
            painter.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vesper")
        self.resize(1440, 900)
        self.setMinimumSize(980, 680)
        self.source: Path | None = None
        self.output: Path | None = None
        self.before_path: Path | None = None
        self.after_path: Path | None = None
        self.settings = QSettings("OpenVideoEnhancer", "OpenVideoEnhancer")
        self._configure_backend_path()
        self._build_ui()
        self._build_menu()

    def _configure_backend_path(self):
        self.backend_candidates = []
        saved = self.settings.value("backend/repository", "")
        if saved:
            self.backend_candidates.append(Path(saved).expanduser())
        if os.environ.get("REALESRGAN_HOME"):
            self.backend_candidates.append(Path(os.environ["REALESRGAN_HOME"]).expanduser())
        self.backend_candidates.append(DEFAULT_ENGINE_REPO)
        self.backend_candidates.extend([
            Path.home() / "src/Real-ESRGAN",
            Path.home() / "Real-ESRGAN",
            Path.home() / "src/real-esrgan",
            Path.home() / "Documents/Real-ESRGAN",
            Path.home() / "Downloads/Real-ESRGAN",
            Path.home() / "Developer/Real-ESRGAN",
        ])
        self.backend_path = self._detect_backend()
        self.default_backend_path = self.backend_path or DEFAULT_ENGINE_REPO

    @staticmethod
    def _is_backend(path: Path | None) -> bool:
        return bool(path and (path / "inference_realesrgan_video.py").is_file())

    def _detect_backend(self) -> Path | None:
        """Find an existing Real-ESRGAN checkout without crawling the whole home directory."""
        for candidate in self.backend_candidates:
            if self._is_backend(candidate):
                return candidate.resolve()

        # Search common developer folders to a small depth, pruning large/noisy folders.
        roots = [Path.home() / name for name in ("src", "Projects", "Developer", "Documents", "Downloads", "source", "code", "GitHub")]
        skip = {".git", ".venv", "venv", "node_modules", "Library", "Caches", "site-packages"}
        for root in roots:
            if not root.is_dir():
                continue
            for current, dirs, files in os.walk(root):
                current_path = Path(current)
                try:
                    depth = len(current_path.relative_to(root).parts)
                except ValueError:
                    dirs[:] = []
                    continue
                dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".")]
                if "inference_realesrgan_video.py" in files:
                    return current_path.resolve()
                if depth >= 3:
                    dirs[:] = []
        return None

    def _build_ui(self):
        root = QWidget()
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(root)

        topbar = QFrame()
        topbar.setObjectName("topbar")
        top = QHBoxLayout(topbar)
        top.setContentsMargins(16, 8, 16, 8)
        brand = QLabel("◉  VESPER")
        brand.setObjectName("brand")
        top.addWidget(brand)
        top.addStretch(1)
        self.video_edit = QLineEdit()
        self.video_edit.setReadOnly(True)
        self.video_edit.setPlaceholderText("Choose a video…")
        self.video_edit.setMaximumWidth(380)
        top.addWidget(self.video_edit)
        self.import_button = QPushButton("＋  Import Video")
        self.import_button.clicked.connect(self.pick_video)
        top.addWidget(self.import_button)
        system_button = QPushButton("System")
        system_button.clicked.connect(self.show_compat)
        top.addWidget(system_button)
        layout.addWidget(topbar)

        workspace = QSplitter(Qt.Orientation.Horizontal)
        workspace.setChildrenCollapsible(False)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(16, 12, 12, 10)
        center_layout.setSpacing(9)
        viewer_header = QHBoxLayout()
        self.clip_name = QLabel("No video loaded")
        self.clip_name.setObjectName("sectionTitle")
        self.info = QLabel("Import a video to inspect its properties and preview a frame.")
        self.info.setObjectName("muted")
        viewer_header.addWidget(self.clip_name)
        viewer_header.addStretch(1)
        viewer_header.addWidget(self.info)
        center_layout.addLayout(viewer_header)
        self.preview = CompareView()
        center_layout.addWidget(self.preview, 1)
        compare_row = QHBoxLayout()
        compare_row.addWidget(QLabel("AFTER"))
        self.compare = QSlider(Qt.Orientation.Horizontal)
        self.compare.setRange(0, 100)
        self.compare.setValue(50)
        self.compare.valueChanged.connect(self.preview.set_position)
        compare_row.addWidget(self.compare, 1)
        compare_row.addWidget(QLabel("BEFORE"))
        center_layout.addLayout(compare_row)

        media_bin = QFrame()
        media_bin.setObjectName("filmstrip")
        media_row = QHBoxLayout(media_bin)
        media_row.setContentsMargins(12, 8, 12, 8)
        media_row.addWidget(QLabel("MEDIA"))
        media_row.addWidget(QLabel("▣  Imported video"))
        media_row.addStretch(1)
        media_row.addWidget(QLabel("Single clip · original audio preserved"))
        center_layout.addWidget(media_bin)
        workspace.addWidget(center)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(270)
        sidebar.setMaximumWidth(360)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 16, 16, 16)
        side.setSpacing(12)
        title = QLabel("PROCESSING")
        title.setObjectName("sideTitle")
        side.addWidget(title)
        side.addWidget(self._label("AI MODEL"))
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_model_selected)
        self.model_combo.setMinimumHeight(34)
        side.addWidget(self.model_combo)
        self.model_hint = QLabel()
        self.model_hint.setObjectName("muted")
        self.model_hint.setWordWrap(True)
        side.addWidget(self.model_hint)
        self._refresh_model_list()
        side.addWidget(self._separator())
        side.addWidget(self._label("PROFILES"))
        self.profile = QComboBox()
        for profile in OUTPUT_PROFILES.values():
            dimensions = "frame interpolation to 60 FPS" if profile.key == "60fps" else f"{profile.width} × {profile.height}"
            self.profile.addItem(f"{profile.name}  ·  {dimensions}", profile.key)
        self.profile.setCurrentIndex(1)
        self.profile.currentIndexChanged.connect(self._on_profile_selected)
        side.addWidget(self.profile)
        self.dimensions = QLabel("Output dimensions appear after video import")
        self.dimensions.setObjectName("muted")
        self.dimensions.setWordWrap(True)
        side.addWidget(self.dimensions)
        side.addWidget(self._separator())
        engine_text = "Engine source found · runtime auto-checks" if self._is_backend(self.backend_path) else "Engine downloads and sets up on first run"
        self.engine_status = QLabel("●  " + engine_text)
        self.engine_status.setObjectName("muted")
        side.addWidget(self.engine_status)
        self.models_location = QLabel(f"Models stored in project/models")
        self.models_location.setObjectName("muted")
        self.models_location.setToolTip(str(MODELS_DIR))
        side.addWidget(self.models_location)
        side.addStretch(1)
        self.start = QPushButton("▶   Start Processing")
        self.start.setObjectName("primary")
        self.start.setMinimumHeight(42)
        self.start.setEnabled(False)
        self.start.clicked.connect(self.start_job)
        side.addWidget(self.start)
        workspace.addWidget(sidebar)
        workspace.setStretchFactor(0, 1)
        workspace.setStretchFactor(1, 0)
        workspace.setSizes([1050, 320])
        layout.addWidget(workspace, 1)

        footer = QFrame()
        footer.setObjectName("footer")
        foot = QHBoxLayout(footer)
        foot.setContentsMargins(14, 7, 14, 7)
        self.status = QLabel("Ready")
        self.status.setObjectName("muted")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumWidth(360)
        self.progress.setMaximumHeight(10)
        foot.addWidget(self.status, 1)
        foot.addWidget(self.progress)
        layout.addWidget(footer)

        self.setStyleSheet("""
            QWidget { background:#111821; color:#e8edf5; }
            QFrame#topbar, QFrame#sidebar, QFrame#filmstrip, QFrame#footer { background:#1b2735; border:1px solid #2b3949; }
            QLabel#brand { font-size:14px; font-weight:700; letter-spacing:1px; }
            QLabel#sectionTitle { font-size:15px; font-weight:600; }
            QLabel#sideTitle { color:#c9d4e2; font-size:12px; font-weight:700; letter-spacing:1px; }
            QLabel#muted { color:#9eafc2; font-size:11px; }
            QPushButton { background:#273648; color:#e8edf5; border:1px solid #35485e; border-radius:4px; padding:7px 11px; }
            QPushButton:hover { background:#334a63; }
            QPushButton#primary { background:#168de0; color:white; border:1px solid #168de0; font-weight:700; }
            QPushButton#primary:hover { background:#2ca4f4; }
            QPushButton:disabled { color:#718197; background:#26313e; border-color:#35404c; }
            QLineEdit, QComboBox { background:#111821; color:#e8edf5; border:1px solid #35485e; border-radius:4px; padding:6px; min-height:24px; }
            QComboBox QAbstractItemView { background:#1b2735; color:#e8edf5; selection-background-color:#168de0; }
            QSlider::groove:horizontal { height:4px; background:#35485e; }
            QSlider::handle:horizontal { background:#168de0; width:12px; margin:-5px 0; border-radius:6px; }
            QProgressBar { border:none; border-radius:4px; background:#2b3949; }
            QProgressBar::chunk { border-radius:4px; background:#168de0; }
        """)

    @staticmethod
    def _label(text: str):
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    @staticmethod
    def _separator():
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#2b3949; background:#2b3949; max-height:1px;")
        return line

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("File")
        import_action = QAction("Choose Video…", self)
        import_action.setShortcut("Ctrl+O")
        import_action.triggered.connect(self.pick_video)
        file_menu.addAction(import_action)
        export_action = QAction("Upscale & Export…", self)
        export_action.triggered.connect(self.start_job)
        file_menu.addAction(export_action)
        locate_action = QAction("Locate AI Engine…", self)
        locate_action.triggered.connect(self.pick_backend_folder)
        file_menu.addAction(locate_action)
        file_menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(QApplication.quit)
        file_menu.addAction(quit_action)
        help_menu = self.menuBar().addMenu("Help")
        system_action = QAction("System Info…", self)
        system_action.triggered.connect(self.show_compat)
        help_menu.addAction(system_action)

    def _refresh_model_list(self):
        selected = self.model_combo.currentData() if hasattr(self, "model_combo") else None
        if not hasattr(self, "model_combo"):
            return
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for model in MODELS:
            downloaded = model_is_downloaded(model, MODELS_DIR)
            marker = "✓ Downloaded" if downloaded else "↓ Not downloaded"
            self.model_combo.addItem(f"{model.name}   ·   {marker}", model.key)
            self.model_combo.setItemData(self.model_combo.count() - 1, model.description, Qt.ItemDataRole.ToolTipRole)
        index = self.model_combo.findData(selected or "realesr-general-x4v3")
        self.model_combo.setCurrentIndex(max(index, 0))
        self.model_combo.blockSignals(False)
        self._update_model_hint()

    def _update_model_hint(self, *_):
        if not hasattr(self, "model_hint") or not self.model_combo.count():
            return
        model = next(m for m in MODELS if m.key == self.model_combo.currentData())
        downloaded = model_is_downloaded(model, MODELS_DIR)
        if downloaded:
            self.model_hint.setText(f"{model.description} · model is ready")
        else:
            self.model_hint.setText(f"{model.description} · download size about {format_size(model.estimated_bytes)}")

    def _on_model_selected(self, *_):
        self._update_model_hint()
        if not self.model_combo.count():
            return
        model = next(m for m in MODELS if m.key == self.model_combo.currentData())
        if model.engine == "rife" and self.profile.currentData() != "60fps":
            self.profile.setCurrentIndex(self.profile.findData("60fps"))
        if model.engine != "rife" and self.profile.currentData() == "60fps":
            self.profile.setCurrentIndex(self.profile.findData("full_hd"))
        if model.engine == "rife":
            from ..core.model_catalog import rife_unsupported_reason
            unsupported = rife_unsupported_reason()
            if unsupported:
                QMessageBox.warning(self, "RIFE is not supported", unsupported)
                self.profile.setCurrentIndex(self.profile.findData("full_hd"))
                return
        if model_is_downloaded(model, MODELS_DIR):
            self._selected_model_key = model.key
            return
        if model.engine == "rife":
            self._start_model_download(model)
            return
        response = QMessageBox.question(
            self,
            "Download AI model?",
            f"{model.name}\n\nThis model needs about {format_size(model.estimated_bytes)} of disk space.\n"
            f"It will be downloaded from the official Real-ESRGAN GitHub releases and saved in:\n{MODELS_DIR}\n\nDownload now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if response != QMessageBox.StandardButton.Yes:
            old = self.model_combo.findData(getattr(self, "_selected_model_key", "realesr-general-x4v3"))
            self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(max(old, 0))
            self.model_combo.blockSignals(False)
            self._update_model_hint()
            return
        self._start_model_download(model)

    def _start_model_download(self, model):
        self._selected_model_key = model.key
        self.model_combo.setEnabled(False)
        self.profile.setEnabled(False)
        self.start.setEnabled(False)
        self.status.setText(f"Downloading {model.name}…")
        self.progress.setValue(0)
        self.model_thread = QThread(self)
        self.model_worker = ModelDownloadWorker(MODELS_DIR, model)
        self.model_worker.moveToThread(self.model_thread)
        self.model_thread.started.connect(self.model_worker.run)
        self.model_worker.progress.connect(self.on_progress)
        self.model_worker.done.connect(self._on_model_downloaded)
        self.model_worker.failed.connect(self._on_model_download_failed)
        self.model_worker.done.connect(self.model_thread.quit)
        self.model_worker.failed.connect(self.model_thread.quit)
        self.model_thread.start()

    def _on_model_downloaded(self, model_key):
        self.model_combo.setEnabled(True)
        self.profile.setEnabled(True)
        self.start.setEnabled(self.source is not None)
        self.status.setText("Model downloaded and ready")
        self.progress.setValue(100)
        self._refresh_model_list()
        self.model_combo.setCurrentIndex(self.model_combo.findData(model_key))

    def _on_model_download_failed(self, error):
        self.model_combo.setEnabled(True)
        self.profile.setEnabled(True)
        self.start.setEnabled(self.source is not None)
        self.status.setText("Model download failed")
        QMessageBox.critical(self, "Model download failed", error)
        self._refresh_model_list()

    def pick_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a video", str(Path.home()),
            "Video files (*.mp4 *.mkv *.mov *.webm *.avi);;All files (*)",
        )
        if not path:
            return
        self.source = Path(path)
        self.video_edit.setText(path)
        try:
            info = probe_video(self.source)
            audio = "Audio included" if info.has_audio else "No audio stream"
            self.info.setText(f"{info.width} × {info.height}  ·  {info.fps:.3f} fps  ·  {info.duration:.1f} sec  ·  {audio}")
            self.clip_name.setText(self.source.name)
            self._source_dimensions = (info.width, info.height)
            self._update_output_dimensions()
            self.start.setEnabled(True)
            self.before_path = self.extract_preview(self.source, "before")
            self.preview.set_images(self.before_path, self.after_path)
        except Exception as exc:
            self.start.setEnabled(False)
            QMessageBox.critical(self, "Could not open video", str(exc))

    def _update_output_dimensions(self, *_):
        if hasattr(self, "_source_dimensions"):
            width, height = self._source_dimensions
            profile = str(self.profile.currentData())
            output_width, output_height, _ = profile_output_size(width, height, profile)
            suffix = " · 60 FPS interpolation" if profile == "60fps" else " · preserves source aspect ratio"
            self.dimensions.setText(f"{output_width} × {output_height} px{suffix}")

    def _on_profile_selected(self, *_):
        if not hasattr(self, "model_combo") or not self.model_combo.count():
            self._update_output_dimensions()
            return
        profile = str(self.profile.currentData())
        model_key = "rife-60fps" if profile == "60fps" else None
        current = next((m for m in MODELS if m.key == self.model_combo.currentData()), None)
        if profile != "60fps" and current and current.engine == "rife":
            model_key = "realesr-general-x4v3"
        if model_key:
            index = self.model_combo.findData(model_key)
            if index >= 0 and index != self.model_combo.currentIndex():
                self.model_combo.setCurrentIndex(index)
        self._update_output_dimensions()

    def pick_backend_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Locate Real-ESRGAN engine", str(Path.home()))
        if folder:
            selected = Path(folder).expanduser()
            if self._is_backend(selected):
                engine = selected.resolve()
            else:
                nested = self._find_backend_below(selected, max_depth=3)
                if not nested:
                    QMessageBox.warning(self, "Real-ESRGAN not found", "That folder does not contain inference_realesrgan_video.py.")
                    return
                engine = nested
            self.backend_path = engine
            self.settings.setValue("backend/repository", str(engine))
            self.engine_status.setText("●  Real-ESRGAN engine detected")

    def _find_backend_below(self, root: Path, max_depth: int = 3) -> Path | None:
        if not root.is_dir():
            return None
        for current, dirs, files in os.walk(root):
            path = Path(current)
            dirs[:] = [d for d in dirs if d not in {".git", ".venv", "venv", "node_modules"}]
            if "inference_realesrgan_video.py" in files:
                return path.resolve()
            if len(path.relative_to(root).parts) >= max_depth:
                dirs[:] = []
        return None

    def extract_preview(self, path: Path, tag: str):
        dest = Path(tempfile.gettempdir()) / f"ove_{path.stem}_{tag}.jpg"
        result = subprocess.run(
            ["ffmpeg", "-y", "-ss", "1", "-i", str(path), "-frames:v", "1", "-q:v", "2", str(dest)],
            capture_output=True,
        )
        return dest if result.returncode == 0 and dest.exists() else None

    def start_job(self):
        if not self.source:
            return
        backend_dir = self.backend_path or DEFAULT_ENGINE_REPO
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            QMessageBox.warning(self, "FFmpeg is required", "Install FFmpeg (including ffprobe) and make both commands available on PATH before processing.")
            return
        model = next(m for m in MODELS if m.key == self.model_combo.currentData())
        if model.engine == "rife" and str(self.profile.currentData()) != "60fps":
            QMessageBox.warning(self, "Select the 60 FPS profile", "RIFE is used by the 60 FPS profile.")
            return
        if not model_is_downloaded(model, MODELS_DIR):
            response = QMessageBox.question(
                self,
                "Download AI model?",
                f"{model.name}\n\nThis model needs about {format_size(model.estimated_bytes)} of disk space.\n"
                f"It will be downloaded from the official Real-ESRGAN GitHub releases and saved in:\n{MODELS_DIR}\n\nDownload now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if response != QMessageBox.StandardButton.Yes:
                return
        default = self.source.with_name(self.source.stem + "_upscaled.mp4")
        output, _ = QFileDialog.getSaveFileName(self, "Export upscaled video", str(default), "MP4 video (*.mp4)")
        if not output:
            return
        self.output = Path(output)
        self.backend_path = backend_dir
        self.settings.setValue("backend/repository", str(backend_dir))
        self.start.setEnabled(False)
        self.import_button.setEnabled(False)
        self.progress.setValue(0)
        self.status.setText("Checking engine; first-run setup downloads packages and can take several minutes…")
        self.engine_status.setText("●  Setting up AI engine if needed")
        backend = RIFEBackend(MODELS_DIR) if model.engine == "rife" else RealESRGANBackend(backend_dir, model_name=model.key)
        pipeline = VideoPipeline(backend)
        self.thread = QThread(self)
        self.worker = Worker(pipeline, self.source, self.output, str(self.profile.currentData()))
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.on_progress)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_fail)
        self.worker.done.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.start()

    def _finish_job(self):
        self.start.setEnabled(self.source is not None)
        self.import_button.setEnabled(True)

    def on_progress(self, percent, status):
        self.progress.setValue(percent)
        self.status.setText(status)
        if "Real-ESRGAN is ready" in status or "runtime is ready" in status:
            self.engine_status.setText("●  Real-ESRGAN ready")

    def on_done(self, path):
        self._finish_job()
        self.engine_status.setText("●  Real-ESRGAN ready")
        self.progress.setValue(100)
        self.status.setText(f"Export complete · {path}")
        self.after_path = self.extract_preview(Path(path), "after")
        self.preview.set_images(self.before_path, self.after_path)
        self._refresh_model_list()

    def on_fail(self, error):
        self._finish_job()
        self.status.setText("Export failed")
        self.engine_status.setText("●  Engine setup or processing failed")
        self._refresh_model_list()
        QMessageBox.critical(self, "Upscale failed", error)

    def show_compat(self):
        lines = [f"{'✓' if ok else '✗'} {name}: {detail}" for name, ok, detail in check_compatibility()]
        QMessageBox.information(self, "System Information", "\n".join(lines) + "\n\nInference acceleration depends on platform support: NVIDIA CUDA on compatible Windows/Linux systems, Apple MPS on supported Apple Silicon systems, or CPU fallback.")


def run_app():
    app = QApplication([])
    app.setApplicationName("Vesper")
    window = MainWindow()
    window.show()
    return app.exec()
