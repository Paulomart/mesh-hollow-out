import os
import subprocess
import sys
import tempfile

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from mesh_processor import MeshProcessor, RepairStats


class WorkerThread(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, func, *args):
        super().__init__()
        self._func = func
        self._args = args

    def run(self):
        try:
            result = self._func(*self._args)
            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mesh Hollowing Tool")
        self.setMinimumSize(600, 300)

        self.processor = MeshProcessor()
        self._worker: WorkerThread | None = None

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        file_row = QHBoxLayout()
        self.btn_load = QPushButton("Datei laden…")
        self.btn_load.clicked.connect(self._on_load)
        self.lbl_file = QLabel("Keine Datei geladen")
        file_row.addWidget(self.btn_load)
        file_row.addWidget(self.lbl_file, 1)
        layout.addLayout(file_row)

        thickness_row = QHBoxLayout()
        thickness_row.addWidget(QLabel("Wandstärke (mm):"))

        self.slider_thickness = QSlider(Qt.Orientation.Horizontal)
        self.slider_thickness.setRange(1, 200)
        self.slider_thickness.setValue(30)
        self.slider_thickness.setTickInterval(10)
        self.slider_thickness.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_thickness.valueChanged.connect(self._slider_changed)

        self.spin_thickness = QDoubleSpinBox()
        self.spin_thickness.setRange(0.1, 20.0)
        self.spin_thickness.setSingleStep(0.1)
        self.spin_thickness.setDecimals(1)
        self.spin_thickness.setValue(3.0)
        self.spin_thickness.setSuffix(" mm")
        self.spin_thickness.valueChanged.connect(self._spin_changed)

        thickness_row.addWidget(self.slider_thickness, 1)
        thickness_row.addWidget(self.spin_thickness)
        layout.addLayout(thickness_row)

        btn_row = QHBoxLayout()
        self.btn_repair = QPushButton("Reparieren")
        self.btn_repair.setEnabled(False)
        self.btn_repair.clicked.connect(self._on_repair)

        self.btn_hollow = QPushButton("Aushöhlen")
        self.btn_hollow.setEnabled(False)
        self.btn_hollow.clicked.connect(self._on_hollow)

        self.btn_preview = QPushButton("3D Vorschau")
        self.btn_preview.setEnabled(False)
        self.btn_preview.clicked.connect(self._on_preview)

        self.btn_export = QPushButton("STL Exportieren")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._on_export)

        self.btn_process_all = QPushButton("Alles verarbeiten")
        self.btn_process_all.setEnabled(False)
        self.btn_process_all.clicked.connect(self._on_process_all)

        btn_row.addWidget(self.btn_process_all)
        btn_row.addWidget(self.btn_repair)
        btn_row.addWidget(self.btn_hollow)
        btn_row.addWidget(self.btn_preview)
        btn_row.addWidget(self.btn_export)
        layout.addLayout(btn_row)

        simplify_row = QHBoxLayout()
        simplify_row.addWidget(QLabel("Ziel-Faces:"))

        self.slider_simplify = QSlider(Qt.Orientation.Horizontal)
        self.slider_simplify.setRange(1000, 500_000)
        self.slider_simplify.setValue(100_000)
        self.slider_simplify.setTickInterval(50_000)
        self.slider_simplify.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.slider_simplify.valueChanged.connect(self._simplify_slider_changed)

        self.spin_simplify = QSpinBox()
        self.spin_simplify.setRange(1000, 10_000_000)
        self.spin_simplify.setSingleStep(10_000)
        self.spin_simplify.setValue(100_000)
        self.spin_simplify.valueChanged.connect(self._simplify_spin_changed)

        self.btn_simplify = QPushButton("Vereinfachen")
        self.btn_simplify.setEnabled(False)
        self.btn_simplify.clicked.connect(self._on_simplify)

        simplify_row.addWidget(self.slider_simplify, 1)
        simplify_row.addWidget(self.spin_simplify)
        simplify_row.addWidget(self.btn_simplify)
        layout.addLayout(simplify_row)

        layout.addStretch(1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.lbl_status = QLabel("Bereit")
        self.lbl_mesh_info = QLabel("Vertices: –  |  Faces: –")
        self.status_bar.addWidget(self.lbl_status, 1)
        self.status_bar.addPermanentWidget(self.lbl_mesh_info)

    def _slider_changed(self, value: int):
        mm = value / 10.0
        self.spin_thickness.blockSignals(True)
        self.spin_thickness.setValue(mm)
        self.spin_thickness.blockSignals(False)

    def _spin_changed(self, value: float):
        self.slider_thickness.blockSignals(True)
        self.slider_thickness.setValue(int(value * 10))
        self.slider_thickness.blockSignals(False)

    def _simplify_slider_changed(self, value: int):
        self.spin_simplify.blockSignals(True)
        self.spin_simplify.setValue(value)
        self.spin_simplify.blockSignals(False)

    def _simplify_spin_changed(self, value: int):
        clamped = max(self.slider_simplify.minimum(), min(value, self.slider_simplify.maximum()))
        self.slider_simplify.blockSignals(True)
        self.slider_simplify.setValue(clamped)
        self.slider_simplify.blockSignals(False)

    def _set_busy(self, busy: bool, text: str = ""):
        self.btn_load.setEnabled(not busy)
        has_mesh = self.processor.original_mesh is not None
        has_current = self.processor.current_mesh is not None
        self.btn_process_all.setEnabled(not busy and has_mesh)
        self.btn_repair.setEnabled(not busy and has_mesh)
        self.btn_hollow.setEnabled(not busy and has_mesh)
        self.btn_simplify.setEnabled(not busy and has_current)
        self.btn_preview.setEnabled(not busy and has_current)
        self.btn_export.setEnabled(not busy and has_current)
        if text:
            self.lbl_status.setText(text)

    def _on_load(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Mesh-Datei laden", "", "OBJ Dateien (*.obj);;STL Dateien (*.stl);;Alle Dateien (*)"
        )
        if not path:
            return
        self._set_busy(True, "Lade Mesh…")
        worker = WorkerThread(self.processor.load, path)
        worker.finished.connect(lambda _: self._load_done(path))
        worker.error.connect(self._on_error)
        self._start_worker(worker)

    def _load_done(self, path: str):
        self.lbl_file.setText(os.path.basename(path))
        self._set_busy(False, "Mesh geladen")
        self._update_mesh_info()

    def _on_process_all(self):
        thickness = self.spin_thickness.value()
        self._set_busy(True, f"Repariere + Höhle aus ({thickness} mm)…")
        worker = WorkerThread(self.processor.process_all, thickness)
        worker.finished.connect(self._process_all_done)
        worker.error.connect(self._on_error)
        self._start_worker(worker)

    def _process_all_done(self, result: dict):
        stats = result["repair_stats"]
        msg = (
            f"Fertig – Löcher: {stats.holes_filled}, "
            f"Wasserdicht: {'Ja' if stats.is_watertight else 'Nein'}, "
            f"Ergebnis: {result['faces']:,} Faces"
        )
        self._set_busy(False, msg)
        self._update_mesh_info()

    def _on_repair(self):
        self._set_busy(True, "Repariere Mesh…")
        worker = WorkerThread(self.processor.repair)
        worker.finished.connect(self._repair_done)
        worker.error.connect(self._on_error)
        self._start_worker(worker)

    def _repair_done(self, stats: RepairStats):
        msg = (
            f"Reparatur abgeschlossen – "
            f"Löcher gefüllt: {stats.holes_filled}, "
            f"Degenerierte entfernt: {stats.degenerate_removed}, "
            f"Wasserdicht: {'Ja' if stats.is_watertight else 'Nein'}"
        )
        self._set_busy(False, msg)
        self._update_mesh_info()

    def _on_hollow(self):
        thickness = self.spin_thickness.value()
        self._set_busy(True, f"Höhle aus (Wandstärke {thickness} mm)…")
        worker = WorkerThread(self.processor.hollow, thickness)
        worker.finished.connect(lambda _: self._hollow_done())
        worker.error.connect(self._on_error)
        self._start_worker(worker)

    def _hollow_done(self):
        self._set_busy(False, "Aushöhlung abgeschlossen")
        self._update_mesh_info()

    def _on_simplify(self):
        target = self.spin_simplify.value()
        self._set_busy(True, f"Vereinfache auf {target:,} Faces…")
        worker = WorkerThread(self.processor.simplify, target)
        worker.finished.connect(self._simplify_done)
        worker.error.connect(self._on_error)
        self._start_worker(worker)

    def _simplify_done(self, mesh):
        self._set_busy(False, f"Vereinfacht auf {len(mesh.faces):,} Faces")
        self._update_mesh_info()

    def _on_preview(self):
        mesh = self.processor.current_mesh
        if mesh is None:
            return
        self.lbl_status.setText("Öffne 3D-Vorschau…")
        tmp_path = os.path.join(tempfile.gettempdir(), ".preview_tmp.glb")
        mesh.export(tmp_path, file_type="glb")
        script = (
            "import trimesh, sys; "
            "m = trimesh.load(sys.argv[1]); "
            "m.show()"
        )
        subprocess.Popen(
            [sys.executable, "-c", script, tmp_path],
            start_new_session=True,
        )
        self.lbl_status.setText("3D-Vorschau geöffnet")

    def _on_export(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "STL exportieren", "output.stl", "STL Dateien (*.stl)"
        )
        if not path:
            return
        try:
            self.processor.export_stl(path)
            self.lbl_status.setText(f"Exportiert: {os.path.basename(path)}")
        except Exception as exc:
            self._on_error(str(exc))

    def _on_error(self, msg: str):
        self._set_busy(False, "Fehler")
        QMessageBox.critical(self, "Fehler", msg)

    def _start_worker(self, worker: WorkerThread):
        self._worker = worker
        worker.finished.connect(lambda _: self._cleanup_worker())
        worker.error.connect(lambda _: self._cleanup_worker())
        worker.start()

    def _cleanup_worker(self):
        self._worker = None

    def _update_mesh_info(self):
        mesh = self.processor.current_mesh
        if mesh is None:
            self.lbl_mesh_info.setText("Vertices: –  |  Faces: –")
            return
        n_faces = len(mesh.faces)
        self.lbl_mesh_info.setText(
            f"Vertices: {len(mesh.vertices):,}  |  Faces: {n_faces:,}"
        )
        self.slider_simplify.setMaximum(n_faces)
        self.spin_simplify.setMaximum(n_faces)
        default_target = max(1000, n_faces // 2)
        self.slider_simplify.setValue(default_target)
        self.spin_simplify.setValue(default_target)
