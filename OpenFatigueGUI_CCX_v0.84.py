import json
import os
import base64
from io import BytesIO
from datetime import datetime
import re
import struct
import sys
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import tempfile
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "OpenFatigueGUI_numba_cache"))
import numpy as np
import pandas as pd
import pyvista as pv
from pyvistaqt import QtInteractor
import multiprocessing
import vtk

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,QSizePolicy,
    QPushButton, QLabel, QFileDialog, QDoubleSpinBox, QSpinBox,
    QFormLayout, QGroupBox, QMessageBox, QProgressBar, QComboBox,
    QTableWidget, QTableWidgetItem, QHeaderView, QCheckBox, QTabWidget,
    QColorDialog, QDialog, QTextBrowser, QDialogButtonBox, QSlider, QInputDialog
)
from PySide6.QtGui import QColor, QAction
from concurrent.futures import ProcessPoolExecutor, as_completed

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QAction, QTextDocument, QPageSize
from PySide6.QtPrintSupport import QPrinter
from PySide6.QtGui import QColor, QAction, QTextDocument, QPageSize, QPageLayout, QIcon, QPainter

import pylife.stress.rainflow as RF
import pylife.stress.collective
import pylife.strength.meanstress
import pylife.strength.fatigue
import pylife.strength.miner
from pylife.strength.meanstress import HaighDiagram


if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

APP_NAME = "OpenFatigueGUI_CCX"
APP_VERSION = "0.84"
NL = chr(10)


def get_contrast_text_color(hex_color):
    """Berechnet Kontrastfarbe ('white' oder 'black') anhand der relativen Luminanz."""
    c = QColor(hex_color)
    if not c.isValid():
        return "white"
    r, g, b = c.red() / 255.0, c.green() / 255.0, c.blue() / 255.0
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if lum > 0.5 else "white"


def _parse_int_list_fixed(line, width=10):
    return [int(line[i:i + width]) for i in range(0, len(line), width) if line[i:i + width].strip()]


def _parse_float_list_fixed(line, width=12):
    return [float(line[i:i + width]) for i in range(0, len(line), width) if line[i:i + width].strip()]

def _parse_frd_geometry(data):
    """Hochperformanter Reader für Knoten (2C) und Elemente (3C) aus ASCII- und Binär-.frd-Dateien."""
    m_2c = re.search(rb"(?:^|\n)\s*2C[^\n]*\n", data)
    if not m_2c:
        raise ValueError("Kein Knotenblock (2C) in der .frd-Datei gefunden.")

    line_2c = m_2c.group(0).strip(b"\r\n").decode("ascii", errors="ignore")
    try:
        n_nodes_exp = int(line_2c[6:24].strip())
        fmt_2c = int(line_2c[24:36].strip())
    except ValueError:
        nums_2c = [int(x) for x in re.findall(r"\d+", line_2c[6:])]
        n_nodes_exp = nums_2c[-2] if len(nums_2c) >= 2 else 0
        fmt_2c = nums_2c[-1] if nums_2c else 1
    pos = m_2c.end()

    if fmt_2c == 1:
        end_2c = re.search(rb"\n\s*-3\b", data[pos:])
        block_2c = data[pos:pos + end_2c.start()] if end_2c else data[pos:]
        raw_lines = [l for l in block_2c.splitlines() if len(l) >= 49 and l[:6].strip() == b"-1"]
        n_n = len(raw_lines)
        if n_n == 0:
            raise ValueError("Knoten konnten nicht aus der .frd-Datei gelesen werden.")

        node_ids = np.empty(n_n, dtype=np.int64)
        points = np.empty((n_n, 3), dtype=np.float64)
        for i, l in enumerate(raw_lines):
            node_ids[i] = int(l[3:13])
            points[i, 0] = float(l[13:25])
            points[i, 1] = float(l[25:37])
            points[i, 2] = float(l[37:49])
        pos = pos + end_2c.end() if end_2c else len(data)
    else:
        val_t = "<f4" if fmt_2c == 2 else "<f8"
        dt_node = np.dtype([("nid", "<i4"), ("xyz", val_t, (3,))])
        raw_nodes = np.frombuffer(data, dtype=dt_node, count=n_nodes_exp, offset=pos)
        node_ids = raw_nodes["nid"].astype(np.int64)
        points = raw_nodes["xyz"].astype(np.float64)
        pos += n_nodes_exp * dt_node.itemsize

    if len(node_ids) == 0:
        raise ValueError("Knoten konnten nicht aus der .frd-Datei gelesen werden.")

    sort_order = np.argsort(node_ids)
    sorted_nids = node_ids[sort_order]

    def map_nids(nid_arr):
        idx = np.searchsorted(sorted_nids, nid_arr)
        valid = (idx < len(sorted_nids)) & (sorted_nids[np.minimum(idx, len(sorted_nids) - 1)] == nid_arr)
        mapped = np.full(len(nid_arr), -1, dtype=np.int64)
        mapped[valid] = sort_order[idx[valid]]
        return mapped, valid

    # Elementblock (3C) erst NACH dem Knotenblock (ab pos) suchen
    m_3c = re.search(rb"(?:^|\n)\s*3C[^\n]*\n", data[pos:])
    if not m_3c:
        raise ValueError("Kein Elementblock (3C) in der .frd-Datei gefunden.")

    line_3c = m_3c.group(0).strip(b"\r\n").decode("ascii", errors="ignore")
    try:
        n_elems_exp = int(line_3c[6:24].strip())
        fmt_3c = int(line_3c[24:36].strip())
    except ValueError:
        nums_3c = [int(x) for x in re.findall(r"\d+", line_3c[6:])]
        n_elems_exp = nums_3c[-2] if len(nums_3c) >= 2 else 0
        fmt_3c = nums_3c[-1] if nums_3c else 1
    pos = pos + m_3c.end()

    ccx_n_nodes = {1: 8, 2: 6, 3: 4, 4: 20, 5: 15, 6: 10, 7: 3, 8: 6, 9: 4, 10: 8, 11: 2, 12: 3}
    ccx_to_vtk = {
        1: (pv.CellType.HEXAHEDRON, 8), 2: (pv.CellType.WEDGE, 6), 3: (pv.CellType.TETRA, 4),
        4: (pv.CellType.QUADRATIC_HEXAHEDRON, 20), 5: (pv.CellType.QUADRATIC_WEDGE, 15),
        6: (pv.CellType.QUADRATIC_TETRA, 10), 7: (pv.CellType.TRIANGLE, 3),
        8: (pv.CellType.QUADRATIC_TRIANGLE, 6), 9: (pv.CellType.QUAD, 4), 10: (pv.CellType.QUADRATIC_QUAD, 8),
    }

    elements = []
    if fmt_3c == 1:
        end_3c = re.search(rb"\n\s*-3\b", data[pos:])
        block_3c = data[pos:pos + end_3c.start()] if end_3c else data[pos:]
        cur_eid, cur_etype, cur_conn = -1, None, []
        for line_b in block_3c.splitlines():
            tag = line_b[:6].strip()
            if tag == b"-1":
                if cur_etype is not None:
                    elements.append((cur_eid, cur_etype, cur_conn))
                cur_eid = int(line_b[3:13])
                cur_etype = int(line_b[13:18])
                cur_conn = []
            elif tag == b"-2" and cur_etype is not None:
                c_bytes = line_b[3:]
                cur_conn.extend(int(c_bytes[i:i + 10]) for i in range(0, len(c_bytes), 10) if c_bytes[i:i + 10].strip())
        if cur_etype is not None:
            elements.append((cur_eid, cur_etype, cur_conn))
    else:
        for _ in range(n_elems_exp):
            if pos + 16 > len(data):
                break
            eid, etype, _, _ = struct.unpack_from("<iiii", data, pos)
            pos += 16
            n_req = ccx_n_nodes.get(etype, 1)
            if pos + 4 * n_req > len(data):
                break
            if etype in ccx_to_vtk:
                elements.append((eid, etype, np.frombuffer(data, dtype="<i4", count=n_req, offset=pos)))
            pos += 4 * n_req

    if not elements:
        raise ValueError("Elemente konnten nicht aus der .frd-Datei gelesen werden.")

    lengths = np.array([len(c) for _, _, c in elements], dtype=np.int64)
    all_raw = np.fromiter((nid for _, _, c in elements for nid in c), dtype=np.int64, count=int(np.sum(lengths)))
    all_mapped, _ = map_nids(all_raw)

    vtk_cells = []
    vtk_cell_types = []
    ccx_eids = []
    offset = 0

    ccx_hex20_to_vtk = list((0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 12, 13, 14, 15))
    ccx_wedge15_to_vtk = list((0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14, 9, 10, 11))

    for (eid, etype, _), clen in zip(elements, lengths):
        mapped = all_mapped[offset:offset + clen]
        offset += clen
        if etype in ccx_to_vtk:
            vtk_type, n_req = ccx_to_vtk[etype]
            if len(mapped) >= n_req and np.all(mapped[:n_req] >= 0):
                nodes_ord = mapped[:n_req]
                if etype == 4:
                    nodes_ord = nodes_ord[ccx_hex20_to_vtk]
                elif etype == 5:
                    nodes_ord = nodes_ord[ccx_wedge15_to_vtk]
                vtk_cells.append(n_req)
                vtk_cells.extend(nodes_ord.tolist())
                vtk_cell_types.append(vtk_type)
                ccx_eids.append(eid)

        elif len(mapped) >= 4 and np.all(mapped[:4] >= 0):
            vtk_cells.append(4)
            vtk_cells.extend(mapped[:4].tolist())
            vtk_cell_types.append(pv.CellType.TETRA)
            ccx_eids.append(eid)

    base_grid = pv.UnstructuredGrid(
        np.array(vtk_cells, dtype=np.int64), np.array(vtk_cell_types, dtype=np.uint8), points
    )
    base_grid.cell_data["CCX_EID"] = np.array(ccx_eids, dtype=np.int64)
    return base_grid, len(node_ids), map_nids


def parse_frd_to_meshes(frd_path):
    """
    Parst CalculiX .frd-Ergebnisdateien (ASCII und Binaer)
    ohne falsche Treffer in Binaerdaten und berechnet S_Mises ueberlaufsicher.
    """
    with open(frd_path, "rb") as f:
        data = f.read()

    base_grid, n_nodes, map_nids = _parse_frd_geometry(data)

    step_meshes = {}
    step_counter = 0
    search_pos = 0
    data_len = len(data)

    while search_pos < data_len:
        m_100 = re.search(rb"(?:^|\n)\s*100C[^\n]*\n", data[search_pos:])
        if not m_100:
            break

        line_100c = m_100.group(0).strip(b"\r\n").decode("ascii", errors="ignore")
        parts_100c = line_100c.split()
        fmt_step = int(parts_100c[-1]) if parts_100c and parts_100c[-1].isdigit() else 1
        try:
            stime = float(line_100c[12:24].strip())
            n_nodes_step = int(line_100c[24:36].strip())
        except ValueError:
            n_nodes_step = n_nodes
            stime = float(step_counter + 1)
            for p in parts_100c[1:-1]:
                if "." in p or "E" in p.upper():
                    try:
                        stime = float(p)
                        break
                    except ValueError:
                        pass

        cur = search_pos + m_100.end()
        m_4 = re.match(rb"\s*-4\s+(\S+)\s+(\d+)\s+(\d+)[^\n]*\n", data[cur:])
        if not m_4:
            search_pos = cur
            continue

        block_name = m_4.group(1).decode("ascii", errors="ignore").upper()
        n_comps_hdr = int(m_4.group(2))
        cur += m_4.end()

        comp_names = []
        for _ in range(n_comps_hdr):
            m_5 = re.match(rb"\s*-5\s+(\S+)([^\n]*)\n", data[cur:])
            if not m_5:
                break
            c_name = m_5.group(1).decode("ascii", errors="ignore").upper()
            rest_5 = m_5.group(2).decode("ascii", errors="ignore")
            cur += m_5.end()
            # Berechnete Zusatzkomponenten (z. B. '1ALL' bei DISP) stehen nicht im Binaerblock
            if "1ALL" not in rest_5.upper():
                comp_names.append(c_name)

        n_comps = len(comp_names) if comp_names else n_comps_hdr

        if fmt_step == 1:
            end_st = re.search(rb"\n\s*-3\b", data[cur:])
            block_end = cur + end_st.end() if end_st else data_len
            if "STRESS" in block_name:
                block_st = data[cur:cur + end_st.start()] if end_st else data[cur:]
                st_lines = [l for l in block_st.splitlines() if len(l) >= 85 and l[:6].strip() == b"-1"]
                n_st = len(st_lines)
                if n_st > 0:
                    s_nids = np.empty(n_st, dtype=np.int64)
                    s_vals = np.empty((n_st, 6), dtype=np.float64)
                    for i, l in enumerate(st_lines):
                        s_nids[i] = int(l[3:13])
                        s_vals[i, 0] = float(l[13:25])
                        s_vals[i, 1] = float(l[25:37])
                        s_vals[i, 2] = float(l[37:49])
                        s_vals[i, 3] = float(l[49:61])
                        s_vals[i, 4] = float(l[61:73])
                        s_vals[i, 5] = float(l[73:85])

                    tensor = np.zeros((n_nodes, 6), dtype=np.float64)
                    mapped_idx, valid = map_nids(s_nids)
                    tensor[mapped_idx[valid]] = s_vals[valid]
                    _append_frd_stress_step(step_meshes, base_grid, tensor, stime)
                    step_counter += 1
            search_pos = block_end
        else:
            val_t = "<f4" if fmt_step == 2 else "<f8"
            dt_block = np.dtype([("nid", "<i4"), ("vals", val_t, (n_comps,))])
            count_to_read = n_nodes_step if n_nodes_step > 0 else n_nodes
            avail = min(count_to_read, (data_len - cur) // dt_block.itemsize)

            if "STRESS" in block_name and avail > 0:
                comp_map = {name: idx for idx, name in enumerate(comp_names)}
                s_indices = [
                    comp_map.get("SXX", 0),
                    comp_map.get("SYY", 1),
                    comp_map.get("SZZ", 2),
                    comp_map.get("SXY", 3),
                    comp_map.get("SYZ", 4),
                    comp_map.get("SZX", comp_map.get("SXZ", 5)),
                ]
                raw_st = np.frombuffer(data, dtype=dt_block, count=avail, offset=cur)
                mapped_idx, valid = map_nids(raw_st["nid"].astype(np.int64))
                vals = raw_st["vals"].astype(np.float64)
                _, n_vcols = vals.shape
                if n_vcols >= 6:
                    tensor = np.zeros((n_nodes, 6), dtype=np.float64)
                    tensor[mapped_idx[valid]] = vals[valid][:, s_indices]
                    _append_frd_stress_step(step_meshes, base_grid, tensor, stime)
                    step_counter += 1

            # Exakt hinter den Binaerblock springen
            search_pos = cur + avail * dt_block.itemsize

    if not step_meshes:
        raise ValueError("Keine Spannungsergebnisse (STRESS) in der .frd-Datei gefunden.")

    return step_meshes


def _append_frd_stress_step(step_meshes, base_grid, tensor, stime):
    """Berechnet Vergleichsspannung (S_Mises) ueberlaufsicher und haengt das Grid an step_meshes an."""
    tensor = np.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    t_safe = np.clip(tensor, -1e150, 1e150)
    sxx, syy, szz = t_safe[:, 0], t_safe[:, 1], t_safe[:, 2]
    sxy, syz, sxz = t_safe[:, 3], t_safe[:, 4], t_safe[:, 5]
    mises = np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
    )
    grid = base_grid.copy()
    grid.point_data["S"] = tensor
    grid.point_data["S_Mises"] = mises
    step_num = len(step_meshes) + 1
    label = f"Step {step_num} (t={stime:g})"
    if label in step_meshes:
        label = f"{label} #{step_num}"
    step_meshes[label] = grid



import warnings

def parse_rst_to_meshes(rst_path):
    """
    Liest Ansys .rst-Ergebnisdateien über ansys-mapdl-reader ein
    und gibt ein Dictionary {step_label: pv.UnstructuredGrid} zurück.
    """
    try:
        from ansys.mapdl import reader as pymapdl_reader
    except ImportError as exc:
        raise ImportError(
            "Das Paket 'ansys-mapdl-reader' ist nicht installiert.\n"
            "Installation: pip install ansys-mapdl-reader"
        ) from exc

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=Warning, module=r"ansys\.mapdl\.reader")
        warnings.filterwarnings("ignore", message=".*UnstructuredGrid\\.offset.*")

        result = pymapdl_reader.read_binary(rst_path)

        if hasattr(result, "grid"):
            raw_grid = result.grid
        elif hasattr(result.mesh, "grid"):
            raw_grid = result.mesh.grid
        else:
            raw_grid = result.mesh

        valid_mask = raw_grid.celltypes > 0
        if not np.all(valid_mask):
            valid_indices = np.nonzero(valid_mask)
            base_grid = raw_grid.extract_cells(valid_indices)
        else:
            base_grid = raw_grid.copy()

        if "ansys_elem_num" in base_grid.cell_data:
            base_grid.cell_data["CCX_EID"] = np.asarray(base_grid.cell_data["ansys_elem_num"], dtype=np.int64)
        elif hasattr(result.mesh, "enum"):
            enum_arr = np.asarray(result.mesh.enum, dtype=np.int64)
            base_grid.cell_data["CCX_EID"] = enum_arr[valid_mask] if len(enum_arr) == len(valid_mask) else enum_arr
        else:
            base_grid.cell_data["CCX_EID"] = np.arange(1, base_grid.n_cells + 1, dtype=np.int64)

        n_pts = base_grid.n_points
        time_vals = result.time_values
        if len(time_vals) == 0:
            raise ValueError("Keine Lastschritte in der .rst-Datei gefunden.")

        step_meshes = {}
        for step_idx, stime in enumerate(time_vals):
            _, stress = result.nodal_stress(step_idx)
            stress = np.nan_to_num(np.asarray(stress, dtype=np.float64), nan=0.0)

            if stress.ndim != 2:
                raise ValueError(f"Unerwartete Tensor-Dimension in Step {step_idx + 1}: {stress.shape}")

            n_rows, n_cols = stress.shape
            if n_rows != n_pts or n_cols < 6:
                raise ValueError(
                    f"Unerwartete Tensor-Dimension in Step {step_idx + 1}: ({n_rows}, {n_cols}) (erwartet: ({n_pts}, 6))."
                )

            tensor = stress[:, :6]
            sxx, syy, szz = tensor[:, 0], tensor[:, 1], tensor[:, 2]
            sxy, syz, sxz = tensor[:, 3], tensor[:, 4], tensor[:, 5]
            mises = np.sqrt(
                0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                + 3.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
            )

            grid = base_grid.copy()
            grid.point_data["S"] = tensor
            grid.point_data["S_Mises"] = mises
            label = f"Step {step_idx + 1} (t={float(stime):g})"
            step_meshes[label] = grid

    return step_meshes


def _parse_ansys_dat_components(dat_path, base_grid):
    """
    Extrahiert Element-Komponenten (CMBLOCK,...,ELEM und *ELSET) aus einer Ansys .dat/.cdb-Datei
    und mappt sie auf die VTK-Zellen und -Knoten von base_grid.
    """
    if not dat_path or not os.path.exists(dat_path) or "CCX_EID" not in base_grid.cell_data:
        return []

    elsets_raw = {}
    cur_set = None
    is_generate = False
    in_cmblock = False

    with open(dat_path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            head, _, _ = raw_line.partition("!")
            line = head.strip()
            if not line:
                continue

            up = line.upper()

            # 1. Ansys CMBLOCK-Syntax: CMBLOCK, KOMPONENTENNAME, ELEM, ANZAHL
            if up.startswith("CMBLOCK"):
                cur_set = None
                in_cmblock = False
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3 and parts[2].upper().startswith("ELEM"):
                    name = parts[1].strip('"').strip("'")
                    if name.upper() not in ("ALL", "EALL") and not name.startswith("_"):
                        cur_set = name
                        in_cmblock = True
                        elsets_raw.setdefault(cur_set, [])
                continue

            # 2. Abaqus/CalculiX-kompatible *ELSET-Syntax
            if line.startswith("*"):
                cur_set = None
                is_generate = False
                in_cmblock = False
                if up.startswith("*ELSET"):
                    m = re.search(r"ELSET\s*=\s*([^,\s]+)", line, flags=re.IGNORECASE)
                    if m:
                        name = m.group(1).strip()
                        if name.upper() not in ("EALL", "ALL") and not name.startswith("_"):
                            cur_set = name
                            is_generate = bool(re.search(r"\bGENERATE\b", line, flags=re.IGNORECASE))
                            elsets_raw.setdefault(cur_set, [])
                continue

            if in_cmblock and line.startswith("("):
                continue

            if cur_set is not None:
                if in_cmblock:
                    if not re.match(r"^[+-]?\d", line):
                        cur_set = None
                        in_cmblock = False
                        continue
                    nums = [int(x) for x in re.findall(r"[+-]?\d+", line)]
                    for val in nums:
                        if val < 0 and elsets_raw[cur_set]:
                            start_e = elsets_raw[cur_set][-1] + 1
                            stop_e = abs(val)
                            if stop_e >= start_e:
                                elsets_raw[cur_set].extend(range(start_e, stop_e + 1))
                        elif val > 0:
                            elsets_raw[cur_set].append(val)
                else:
                    parts = [p.strip() for p in line.split(",") if p.strip()]
                    try:
                        nums = [int(p) for p in parts]
                        if is_generate and len(nums) >= 2:
                            start_e, stop_e = nums[:2]
                            step_e = nums[2] if len(nums) >= 3 else 1
                            elsets_raw[cur_set].extend(range(start_e, stop_e + 1, max(step_e, 1)))
                        else:
                            elsets_raw[cur_set].extend(nums)
                    except ValueError:
                        pass

    if not elsets_raw:
        return []

    ccx_eids = np.asarray(base_grid.cell_data["CCX_EID"], dtype=np.int64)
    sort_idx = np.argsort(ccx_eids)
    sorted_eids = ccx_eids[sort_idx]

    cells = base_grid.cells
    n_cells = base_grid.n_cells
    cell_node_slices = []
    pos = 0
    for _ in range(n_cells):
        cnt = int(cells[pos])
        cell_node_slices.append(cells[pos + 1: pos + 1 + cnt])
        pos += 1 + cnt

    parts_out = []
    for set_name, eid_list in elsets_raw.items():
        if not eid_list:
            continue
        q_eids = np.unique(np.asarray(eid_list, dtype=np.int64))
        idx = np.searchsorted(sorted_eids, q_eids)
        valid = (idx < len(sorted_eids)) & (sorted_eids[np.minimum(idx, len(sorted_eids) - 1)] == q_eids)
        vtk_cell_ids = sort_idx[idx[valid]]
        if len(vtk_cell_ids) == 0:
            continue

        node_set = set()
        for cid in vtk_cell_ids:
            node_set.update(cell_node_slices[int(cid)].tolist())

        if node_set:
            parts_out.append({
                "name": set_name,
                "cell_ids": vtk_cell_ids,
                "node_ids": np.array(sorted(node_set), dtype=np.int64)
            })

    if len(parts_out) == 1 and len(parts_out[-1]["cell_ids"]) == n_cells:
        return []
    return parts_out

def _read_inp_lines_recursive(inp_path, visited=None):
    """Liest eine CalculiX .inp-Datei inklusive aller *INCLUDE-Dateien ein."""
    if visited is None:
        visited = set()
    abs_p = os.path.abspath(inp_path)
    if abs_p in visited or not os.path.exists(abs_p):
        return []
    visited.add(abs_p)

    base_dir = os.path.dirname(abs_p)
    out_lines = []
    with open(abs_p, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("**"):
                continue
            if line.upper().startswith("*INCLUDE"):
                m = re.search(r"INPUT\s*=\s*([^,\s]+)", line, flags=re.IGNORECASE)
                if m:
                    inc_name = m.group(1).strip('"').strip("'")
                    inc_path = inc_name if os.path.isabs(inc_name) else os.path.join(base_dir, inc_name)
                    out_lines.extend(_read_inp_lines_recursive(inc_path, visited))
            else:
                out_lines.append(line)
    return out_lines


def _parse_inp_elsets(inp_path, base_grid):
    """
    Extrahiert die einzelnen Bauteile aus der .inp-Datei anhand der *ELEMENT(..., ELSET=...)
    Definitionen (z.B. Solid_part-1, Solid_part-2, Solid_part-3 in PrePoMax).
    """
    if not inp_path or not os.path.exists(inp_path) or "CCX_EID" not in base_grid.cell_data:
        return []

    lines = _read_inp_lines_recursive(inp_path)
    if not lines:
        return []

    elsets_raw = {}
    element_block_sets = []  # Nur Sets aus *ELEMENT, ..., ELSET=... (= echte Bauteile, keine Kontaktsets!)
    cur_set = None
    is_generate = False
    reading_elements = False
    prev_line_continued = False

    for line in lines:
        up = line.upper()
        if line.startswith("*"):
            cur_set = None
            is_generate = False
            reading_elements = False
            prev_line_continued = False

            if up.startswith("*ELEMENT") or up.startswith("*ELSET"):
                m = re.search(r"\bELSET\s*=\s*([^,\s]+)", line, flags=re.IGNORECASE)
                if m:
                    name = m.group(1).strip().strip('"').strip("'")
                    cur_set = name
                    reading_elements = up.startswith("*ELEMENT")
                    if reading_elements and name not in element_block_sets:
                        element_block_sets.append(name)
                    is_generate = (not reading_elements) and bool(
                        re.search(r"\bGENERATE\b", line, flags=re.IGNORECASE)
                    )
                    elsets_raw.setdefault(cur_set, [])
            continue

        if cur_set is not None:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if not parts:
                continue

            if reading_elements:
                if not prev_line_continued:
                    try:
                        elsets_raw[cur_set].append(int(parts.pop(0)))
                    except ValueError:
                        pass
                prev_line_continued = line.rstrip().endswith(",")
            else:
                try:
                    nums = [int(p) for p in parts]
                    if is_generate and len(nums) >= 2:
                        start_e = nums.pop(0)
                        stop_e = nums.pop(0)
                        step_e = nums.pop(0) if nums else 1
                        elsets_raw[cur_set].extend(range(start_e, stop_e + 1, max(step_e, 1)))
                    else:
                        elsets_raw[cur_set].extend(nums)
                except ValueError:
                    for p in parts:
                        elsets_raw[cur_set].append(p.strip('"').strip("'"))

    if not elsets_raw:
        return []

    elsets_ci = {k.upper(): k for k in elsets_raw}

    def _resolve_set(name, seen=None):
        if seen is None:
            seen = set()
        key = elsets_ci.get(name.upper())
        if not key or key in seen:
            return []
        seen.add(key)
        resolved = []
        for item in elsets_raw[key]:
            if isinstance(item, int):
                resolved.append(item)
            elif isinstance(item, str):
                resolved.extend(_resolve_set(item, seen))
        return resolved

    # 1. Priorität: Alle Sets aus *ELEMENT(..., ELSET=...) -> in PrePoMax exakt die Bauteile (Solid_part-1, 2, 3)
    if element_block_sets:
        chosen_names = element_block_sets
    else:
        # 2. Fallback: Alle *ELSETs mit Bauteil-Präfix
        chosen_names = [
            k for k in elsets_raw.keys()
            if k.upper().startswith(("SOLID_PART", "SHELL_PART", "PART"))
        ]

    ccx_eids = np.asarray(base_grid.cell_data["CCX_EID"], dtype=np.int64)
    sort_idx = np.argsort(ccx_eids)
    sorted_eids = ccx_eids[sort_idx]

    cells = base_grid.cells
    n_cells = base_grid.n_cells
    cell_node_slices = []
    pos = 0
    for _ in range(n_cells):
        cnt = int(cells[pos])
        cell_node_slices.append(cells[pos + 1: pos + 1 + cnt])
        pos += 1 + cnt

    parts_out = []
    for raw_name in chosen_names:
        eid_list = _resolve_set(raw_name)
        if not eid_list:
            continue
        q_eids = np.unique(np.asarray(eid_list, dtype=np.int64))
        idx = np.searchsorted(sorted_eids, q_eids)
        valid = (idx < len(sorted_eids)) & (sorted_eids[np.minimum(idx, len(sorted_eids) - 1)] == q_eids)
        vtk_cell_ids = sort_idx[idx[valid]]
        if len(vtk_cell_ids) == 0:
            continue

        node_set = set()
        for cid in vtk_cell_ids:
            node_set.update(cell_node_slices[int(cid)].tolist())

        if node_set:
            parts_out.append({
                "name": raw_name,
                "cell_ids": vtk_cell_ids,
                "node_ids": np.array(sorted(node_set), dtype=np.int64)
            })

    if len(parts_out) == 1:
        only_part = next(iter(parts_out))
        if len(only_part["cell_ids"]) == n_cells:
            return []
    return parts_out




def _parse_inp_step_names(inp_path):
    """
    Liest benutzerdefinierte Step-Namen aus einer gleichnamigen .inp-Datei
    (unterstützt '*STEP, NAME=...' sowie PrePoMax-Kommentare wie '** Torsion +++++').
    """
    if not inp_path or not os.path.exists(inp_path):
        return []

    step_names = []
    last_comment_name = ""
    in_step_header = False

    def _scan_file(path_to_read, visited):
        nonlocal last_comment_name, in_step_header
        abs_p = os.path.abspath(path_to_read)
        if abs_p in visited or not os.path.exists(abs_p):
            return
        visited.add(abs_p)
        base_dir = os.path.dirname(abs_p)

        with open(abs_p, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue

                if line.startswith("**"):
                    # Dekorationszeichen (+, -, *, =) am Anfang und Ende abschneiden
                    txt = re.sub(r"^[+\-*=_\s]+|[+\-*=_\s]+$", "", line[2:]).strip()
                    if txt:
                        m_c = re.match(r"^(?:Step\s*Name|Name|Step)\s*[:=]\s*(.+)$", txt, flags=re.IGNORECASE)
                        if m_c:
                            last_comment_name = m_c.group(1).strip()
                        elif txt.lower() not in ("steps", "end step"):
                            last_comment_name = txt
                    continue

                up = line.upper()
                if up.startswith("*INCLUDE"):
                    in_step_header = False
                    m_inc = re.search(r"INPUT\s*=\s*([^,\s]+)", line, flags=re.IGNORECASE)
                    if m_inc:
                        inc_name = m_inc.group(1).strip('"').strip("'")
                        inc_path = inc_name if os.path.isabs(inc_name) else os.path.join(base_dir, inc_name)
                        _scan_file(inc_path, visited)
                    continue

                if up.startswith("*STEP"):
                    in_step_header = True
                    m_name = re.search(r"\bNAME\s*=\s*([^,\s]+)", line, flags=re.IGNORECASE)
                    if m_name:
                        step_names.append(m_name.group(1).strip().strip('"').strip("'"))
                        in_step_header = False
                    elif last_comment_name:
                        step_names.append(last_comment_name)
                    else:
                        step_names.append("")
                    last_comment_name = ""
                elif in_step_header and not line.startswith("*"):
                    m_name = re.search(r"\bNAME\s*=\s*([^,\s]+)", line, flags=re.IGNORECASE)
                    if m_name and step_names:
                        step_names[-1] = m_name.group(1).strip().strip('"').strip("'")
                        in_step_header = False
                elif line.startswith("*"):
                    in_step_header = False
                    last_comment_name = ""

    _scan_file(inp_path, set())
    return step_names

def _parse_inp_step_forces(inp_path):
    """
    Liest pro *STEP die resultierende Einzelkraft (*CLOAD) aus der .inp-Datei aus.
    Gibt eine Liste von (t_start, t_end, f_start, f_end) pro Step zurück.
    """
    if not inp_path or not os.path.exists(inp_path):
        return []

    lines = _read_inp_lines_recursive(inp_path)
    if not lines:
        return []

    steps_info = []
    in_step = False
    reading_static = False
    reading_cload = False
    cur_loads = {}       # (node_or_set, dof) -> float
    prev_loads = {}
    t_accum = 0.0
    step_period = 1.0
    dom_dof = None

    def _finalize_step():
        nonlocal t_accum, prev_loads, dom_dof
        if not in_step:
            return
        if dom_dof is None:
            dof_sums = {1: 0.0, 2: 0.0, 3: 0.0}
            for (_, dof), val in cur_loads.items():
                if dof in dof_sums:
                    dof_sums[dof] += abs(val)
            best_d = max(dof_sums, key=dof_sums.get)
            if dof_sums[best_d] > 0.0:
                dom_dof = best_d

        f_start = sum(v for (_, d), v in prev_loads.items() if d == dom_dof) if dom_dof else 0.0
        f_end = sum(v for (_, d), v in cur_loads.items() if d == dom_dof) if dom_dof else 0.0
        steps_info.append((t_accum, t_accum + step_period, float(f_start), float(f_end)))
        t_accum += step_period
        prev_loads = dict(cur_loads)

    for line in lines:
        up = line.upper()
        if line.startswith("*"):
            if up.startswith("*STEP"):
                _finalize_step()
                in_step = True
                reading_static = False
                reading_cload = False
                step_period = 1.0
                cur_loads = dict(prev_loads)
                continue

            if up.startswith("*END STEP"):
                _finalize_step()
                in_step = False
                reading_static = False
                reading_cload = False
                continue

            if in_step:
                reading_static = up.startswith("*STATIC")
                if up.startswith("*CLOAD"):
                    reading_cload = True
                    if not re.search(r"\bOP\s*=\s*MOD\b", up):
                        cur_loads.clear()
                else:
                    reading_cload = False
            continue

        if not in_step:
            continue

        if reading_static:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if len(parts) >= 2:
                try:
                    step_period = float(parts.pop(1))
                except ValueError:
                    pass
            reading_static = False
            continue

        if reading_cload:
            parts = [p.strip() for p in line.split(",") if p.strip()]
            if len(parts) >= 3:
                try:
                    target = parts.pop(0)
                    dof = int(parts.pop(0))
                    val = float(parts.pop(0))
                    cur_loads[(target, dof)] = val
                except ValueError:
                    pass

    if in_step:
        _finalize_step()

    return steps_info


def transform_mean_stress(sigma_a, sigma_m, method, m_fkm, rm):
    sa = np.asarray(sigma_a, dtype=float)
    sm = np.asarray(sigma_m, dtype=float)

    if method == "none":
        return sa.copy()
    if method == "goodman":
        return sa / np.maximum(1.0 - sm / max(rm, 1.0), 0.05)

    m = max(m_fkm, 0.0)
    m2 = m / 3.0
    sa_eq = np.zeros_like(sa)
    active = sa > 0.0
    if not np.any(active):
        return sa_eq

    a = sa[active]
    mv = sm[active]
    s_max = mv + a
    s_min = mv - a
    valid_smax = np.abs(s_max) > 1e-12
    r = np.divide(s_min, s_max, out=np.full_like(s_max, -1.0), where=valid_smax)
    res = np.empty_like(a)
    c1 = r > 1.0

    if method == "dnvgl_0361":
        c2 = (~c1) & (r <= 0.0)
        c3 = (~c1) & (~c2)
        res[c1] = a[c1]
        res[c2] = a[c2] + m * mv[c2]
        res[c3] = ((1.0 + m) / (1.0 + m2)) * (a[c3] + m2 * mv[c3])
        sa_eq[active] = np.maximum(res, 0.0)
        return sa_eq

    c2 = (~c1) & (r <= 0.0)
    c3 = (~c1) & (~c2) & (r < 0.5)
    c4 = (~c1) & (~c2) & (~c3)

    res[c1] = a[c1] * (1.0 - m)
    res[c2] = a[c2] + m * mv[c2]
    res[c3] = (1.0 + m) * (a[c3] + m2 * mv[c3]) / (1.0 + m2)
    res[c4] = (1.0 + m) * (1.0 + 3.0 * m2) / (1.0 + m2) * a[c4]

    sa_eq[active] = np.maximum(res, 0.0)
    return sa_eq


def compute_cycle_damage(sa_eq, k1, k2, nd, sd, slope_mode):
    sa = np.asarray(sa_eq, dtype=float)
    dmg = np.zeros_like(sa)
    active = sa > 0.0
    if not np.any(active):
        return dmg

    if slope_mode == "dauerfest":
        above = sa >= sd
        if np.any(above):
            dmg[above] = 1.0 / (nd * (sd / sa[above]) ** k1)
        return dmg

    eff_k2 = (2.0 * k1 - 1.0) if slope_mode == "haibach" else k2
    above = sa >= sd
    below = (sa > 0.0) & (sa < sd)
    if np.any(above):
        dmg[above] = 1.0 / (nd * (sd / sa[above]) ** k1)
    if np.any(below):
        dmg[below] = 1.0 / (nd * (sd / sa[below]) ** eff_k2)
    return dmg

def _estimate_cyclic_ro_params(rm, rp02, mat_type=0):
    """Leitet E-Modul und zyklische Ramberg-Osgood-Parameter (K', n') aus Rm, Rp0,2 und Werkstoffgruppe ab."""
    if mat_type == 1:      # Gusseisen
        e_mod, n_p = 170000.0, 0.14
        k_p = max(1.50 * rm, rp02 / (0.002 ** n_p))
    elif mat_type == 2:    # Aluminium
        e_mod, n_p = 70000.0, 0.11
        k_p = max(1.61 * rm, rp02 / (0.002 ** n_p))
    else:                  # Stahl (Standard)
        e_mod, n_p = 210000.0, 0.15
        k_p = max(1.65 * rm, rp02 / (0.002 ** n_p))
    return e_mod, k_p, n_p


def apply_auto_neuber_correction(sa_el, sm_el, rm, rp02, mat_type=0):
    """
    Prüft, ob die elastische Spitzenspannung (|sm| + sa) die Streckgrenze Rp0,2 überschreitet.
    Falls ja: Berechnet über Neuber + Ramberg-Osgood die elastisch-plastische Dehnung
    (Pseudo-Spannungsamplitude E*eps_a) und berücksichtigt die Mittelspannungsrelaxation.
    """
    sa = np.asarray(sa_el, dtype=float)
    sm = np.asarray(sm_el, dtype=float)
    if len(sa) == 0 or rp02 <= 0.0:
        return sa, sm

    s_peak = np.abs(sm) + sa
    if not np.any(s_peak > rp02):
        return sa, sm

    e_mod, k_p, n_p = _estimate_cyclic_ro_params(rm, rp02, mat_type=mat_type)
    inv_n = 1.0 / max(n_p, 1e-4)

    sa_out = sa.copy()
    sm_out = sm.copy()

    # 1. Schwingbreite dsigma_e = 2 * sa über Neuber-Hyperbel + Masing-Kurve korrigieren
    pl_cyc = (2.0 * sa) > (1.5 * rp02)
    if np.any(pl_cyc):
        dse = 2.0 * sa[pl_cyc]
        target = (dse ** 2) / e_mod
        dsig = np.minimum(dse, 2.0 * k_p * ((dse / e_mod) ** n_p))
        dsig = np.maximum(dsig, 1e-6)
        for _ in range(25):
            half_s = 0.5 * dsig
            pl_term = 2.0 * ((half_s / k_p) ** inv_n)
            f_val = (dsig ** 2) / e_mod + dsig * pl_term - target
            df_val = (2.0 * dsig) / e_mod + (1.0 + inv_n) * pl_term
            step = f_val / np.maximum(df_val, 1e-12)
            dsig = np.maximum(dsig - step, 1e-9)
            if np.max(np.abs(step) / np.maximum(dsig, 1.0)) < 1e-7:
                break
        sa_real = 0.5 * dsig
        eps_a_real = (sa_real / e_mod) + ((sa_real / k_p) ** inv_n)
        sa_out[pl_cyc] = e_mod * eps_a_real
    else:
        sa_real = sa[pl_cyc]

    # 2. Mittelspannungsrelaxation durch lokales Kerbfließen (Spitzenspannung <= elast.-plast. Fließgrenze)
    # Elastisch-plastische Spitzenspannung aus Neuber für s_peak berechnen
    s_pk_pl = s_peak[s_peak > rp02]
    tgt_pk = (s_pk_pl ** 2) / e_mod
    s_real_pk = np.minimum(s_pk_pl, k_p * ((s_pk_pl / e_mod) ** n_p))
    for _ in range(20):
        pl_t = (s_real_pk / k_p) ** inv_n
        fv = (s_real_pk ** 2) / e_mod + s_real_pk * pl_t - tgt_pk
        dfv = (2.0 * s_real_pk) / e_mod + (1.0 + inv_n) * pl_t
        s_real_pk = np.maximum(s_real_pk - fv / np.maximum(dfv, 1e-12), 1e-6)

    # Reale Mittelspannung aus begrenzter Spitzenspannung ableiten
    sa_local_real = np.where(pl_cyc, 0.5 * (2.0 * sa_out), sa)
    mask_pk = s_peak > rp02
    max_allow_sm = np.maximum(s_real_pk - sa_local_real[mask_pk], 0.0)
    sm_out[mask_pk] = np.sign(sm[mask_pk]) * np.minimum(np.abs(sm[mask_pk]), max_allow_sm)

    return sa_out, sm_out

def _estimate_uml_strain_params(rm, mat_type=0):
    """Uniform Material Law (Bäumel/Seeger) zur Abschätzung zyklischer Dehnungskennwerte."""
    if mat_type == 1:      # Gusseisen (GJS/GJL Näherung)
        return 170000.0, 1.40 * rm, 0.25, -0.085, -0.52, 1.50 * rm, 0.14
    elif mat_type == 2:    # Aluminium
        return 70000.0, 1.67 * rm, 0.35, -0.095, -0.69, 1.61 * rm, 0.11
    else:                  # Stahl (unlegiert / niedriglegiert)
        psi = 1.0 if (rm / 210000.0) <= 0.003 else max(1.375 - 125.0 * (rm / 210000.0), 0.15)
        return 210000.0, 1.50 * rm, 0.59 * psi, -0.087, -0.58, 1.65 * rm, 0.15


def compute_swt_strain_damage(sa_el, sm_el, e_mod, sf_p, ef_p, b_exp, c_exp, k_p, n_p, nd_cutoff=1e7, use_neuber=True, f_tot=1.0):
    """Berechnet Einzelschädigung d_i nach Smith-Watson-Topper (Manson-Coffin-Basquin)."""
    sa = np.asarray(sa_el, dtype=np.float64)
    sm = np.asarray(sm_el, dtype=np.float64)
    dmg = np.zeros_like(sa)
    active = sa > 1e-6
    if not np.any(active):
        return dmg

    a_e = sa[active]
    m_e = sm[active]
    inv_n = 1.0 / max(n_p, 1e-4)

    if use_neuber:
        # 1. Schwingbreite dsigma_e = 2*sa_e über Neuber + Masing -> reale Spannungs- & Dehnungsamplitude
        dse = 2.0 * a_e
        tgt = (dse ** 2) / e_mod
        dsig = np.minimum(dse, 2.0 * k_p * ((dse / e_mod) ** n_p))
        dsig = np.maximum(dsig, 1e-6)
        for _ in range(25):
            hs = 0.5 * dsig
            pl = 2.0 * ((hs / k_p) ** inv_n)
            fv = (dsig ** 2) / e_mod + dsig * pl - tgt
            dfv = (2.0 * dsig) / e_mod + (1.0 + inv_n) * pl
            step = fv / np.maximum(dfv, 1e-12)
            dsig = np.maximum(dsig - step, 1e-9)
            if np.max(np.abs(step) / np.maximum(dsig, 1.0)) < 1e-7:
                break

        sa_real = 0.5 * dsig
        eps_a = (sa_real / e_mod) + ((sa_real / k_p) ** inv_n)

        # 2. Reale Oberspannung sigma_max aus elastischer Spitze |sm_e| + sa_e via Neuber
        s_pk_el = np.abs(m_e) + a_e
        tgt_pk = (s_pk_el ** 2) / e_mod
        s_pk_real = np.minimum(s_pk_el, k_p * ((s_pk_el / e_mod) ** n_p))
        for _ in range(20):
            pl_p = (s_pk_real / k_p) ** inv_n
            fv = (s_pk_real ** 2) / e_mod + s_pk_real * pl_p - tgt_pk
            dfv = (2.0 * s_pk_real) / e_mod + (1.0 + inv_n) * pl_p
            s_pk_real = np.maximum(s_pk_real - fv / np.maximum(dfv, 1e-12), 1e-6)

        sm_real = np.sign(m_e) * np.maximum(s_pk_real - sa_real, 0.0)
        s_max = sm_real + sa_real
    else:
        # Ungekerbt / Nennspannung: Keine Neuber-Entlastung, direkte Ramberg-Osgood-Dehnung
        sa_real = a_e
        eps_a = (sa_real / e_mod) + ((sa_real / k_p) ** inv_n)
        s_max = m_e + a_e

    # 3. Smith-Watson-Topper Parameter inkl. Bauteil- & Sicherheitsfaktor f_tot
    f_safe = max(float(f_tot), 1e-4)
    pswt_sq = (np.maximum(s_max, 0.0) * eps_a * e_mod) / (f_safe * f_safe)
    c1 = sf_p ** 2
    c2 = sf_p * ef_p * e_mod
    e1 = 2.0 * b_exp
    e2 = b_exp + c_exp

    pswt_sq_min = (c1 * ((2.0 * nd_cutoff) ** e1) + c2 * ((2.0 * nd_cutoff) ** e2)) if nd_cutoff < 1e11 else 0.0
    damaging = pswt_sq > max(pswt_sq_min, 1e-12)
    if not np.any(damaging):
        return dmg

    p_target = pswt_sq[damaging]
    log_lo = np.zeros_like(p_target)
    log_hi = np.full_like(p_target, 12.0)
    for _ in range(45):
        log_mid = 0.5 * (log_lo + log_hi)
        two_n = 10.0 ** log_mid
        f_mid = c1 * (two_n ** e1) + c2 * (two_n ** e2) - p_target
        log_lo = np.where(f_mid > 0.0, log_mid, log_lo)
        log_hi = np.where(f_mid <= 0.0, log_mid, log_hi)

    n_cycles = 0.5 * (10.0 ** (0.5 * (log_lo + log_hi)))
    d_sub = np.zeros_like(a_e)
    d_sub[damaging] = 1.0 / np.maximum(n_cycles, 1.0)
    dmg[active] = d_sub
    return dmg



def get_turning_points(signal):
    s = np.asarray(signal, dtype=float)
    if len(s) == 0:
        return s
    mask = np.concatenate(([True], ~np.isclose(np.diff(s), 0.0, atol=1e-12)))
    s = s[mask]
    if len(s) <= 2:
        return s
    d1 = np.diff(s[:-1])
    d2 = np.diff(s[1:])
    keep = np.concatenate(([True], (d1 * d2) < 0, [True]))
    return s[keep]


def extract_closed_collective(signal, close_residuals=True):
    tp = get_turning_points(signal)
    if len(tp) < 2:
        return pd.DataFrame(columns=["from", "to"])

    det = RF.FourPointDetector(recorder=RF.LoopValueRecorder())
    det.process(tp)
    col = det.recorder.collective

    if close_residuals and len(det.residuals) >= 2:
        res = np.asarray(det.residuals, dtype=float)
        # 1. Residuum am absoluten Extremwert umordnen (Clormann-Seeger)
        ext_idx = int(np.argmax(np.abs(res)))
        reordered = get_turning_points(np.concatenate([res[ext_idx:], res[:ext_idx + 1]]))

        # 2. Innerhalb der umgeordneten Sequenz reguläre Schleifen zählen
        if len(reordered) >= 4:
            det_res = RF.FourPointDetector(recorder=RF.LoopValueRecorder())
            det_res.process(reordered)
            if len(det_res.recorder.collective) > 0:
                col = pd.concat([col, det_res.recorder.collective], ignore_index=True)
            rem = np.asarray(det_res.residuals, dtype=float)
        else:
            rem = reordered

        # 3. Verbleibende äußere Hüllschleife(n) paarweise als Vollzyklen schließen
        if len(rem) >= 2:
            n_pairs = len(rem) // 2
            extra = pd.DataFrame({
                "from": rem[:n_pairs],
                "to": rem[1:n_pairs + 1]
            })
            col = pd.concat([col, extra], ignore_index=True)

    return col

def _build_critical_plane_basis(step_deg=15.0):
    """
    Erzeugt räumlich gleichmäßig verteilte Schnittebenen auf der Halbkugel
    mit einer Winkelauflösung von ca. step_deg (Standard: 15° -> 73 Ebenen).
    """
    step_rad = np.deg2rad(step_deg)
    n_theta = max(1, int(round((np.pi / 2.0) / step_rad)))
    dirs = []

    for i in range(n_theta + 1):
        theta = (np.pi / 2.0) * (i / n_theta)
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        if i == 0:
            # Nordpol (z-Achse)
            dirs.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        else:
            # Am Äquator (i == n_theta) nur 180° abdecken, da -n identisch zu +n ist
            max_phi = np.pi if i == n_theta else 2.0 * np.pi
            n_phi = max(1, int(round((max_phi * sin_t) / step_rad)))
            for j in range(n_phi):
                phi = max_phi * (j / n_phi)
                v = np.array([
                    sin_t * np.cos(phi),
                    sin_t * np.sin(phi),
                    cos_t
                ], dtype=np.float32)
                v /= np.linalg.norm(v)
                dirs.append(v)

    normals = np.array(dirs, dtype=np.float32)
    t1 = np.zeros_like(normals)
    t2 = np.zeros_like(normals)

    for i, n in enumerate(normals):
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        t1[i] = u
        t2[i] = np.cross(n, u)

    return normals, t1, t2

_CP_STEP_DEG = 22.5
_CP_NORMALS, _CP_T1, _CP_T2 = _build_critical_plane_basis(step_deg=_CP_STEP_DEG)


def set_critical_plane_step(step_deg):
    global _CP_STEP_DEG, _CP_NORMALS, _CP_T1, _CP_T2
    _CP_STEP_DEG = float(step_deg)
    _CP_NORMALS, _CP_T1, _CP_T2 = _build_critical_plane_basis(step_deg=_CP_STEP_DEG)




def compute_plane_stresses(tensor_time):
    """
    Berechnet Normalspannung sigma_n(t) und vorzeichenbehaftete Schubspannung tau_n(t)
    für alle 26 Schnittebenen eines Knotens. tensor_time hat Shape (n_time, 6).
    """
    sxx, syy, szz = tensor_time[:, 0], tensor_time[:, 1], tensor_time[:, 2]
    sxy, syz, sxz = tensor_time[:, 3], tensor_time[:, 4], tensor_time[:, 5]

    nx, ny, nz = _CP_NORMALS[:, 0:1], _CP_NORMALS[:, 1:2], _CP_NORMALS[:, 2:3]
    tx = sxx[None, :] * nx + sxy[None, :] * ny + sxz[None, :] * nz
    ty = sxy[None, :] * nx + syy[None, :] * ny + syz[None, :] * nz
    tz = sxz[None, :] * nx + syz[None, :] * ny + szz[None, :] * nz

    sigma_n = tx * nx + ty * ny + tz * nz
    tau_1 = tx * _CP_T1[:, 0:1] + ty * _CP_T1[:, 1:2] + tz * _CP_T1[:, 2:3]
    tau_2 = tx * _CP_T2[:, 0:1] + ty * _CP_T2[:, 1:2] + tz * _CP_T2[:, 2:3]

    # Projektion auf die Hauptschubrichtung der jeweiligen Ebene (vorzeichenbehaftet)
    tau_mag = np.hypot(tau_1, tau_2)
    max_idx = np.argmax(tau_mag, axis=1)
    p_idx = np.arange(len(_CP_NORMALS))
    ref_1 = tau_1[p_idx, max_idx]
    ref_2 = tau_2[p_idx, max_idx]
    ref_norm = np.maximum(np.hypot(ref_1, ref_2), 1e-12)
    tau_n = (tau_1 * ref_1[:, None] + tau_2 * ref_2[:, None]) / ref_norm[:, None]
    return sigma_n, tau_n

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


if _HAS_NUMBA:
    @njit(cache=True)
    def _turning_points_numba(sig):
        n = len(sig)
        if n == 0:
            return np.empty(0, dtype=np.float64)
        tp = np.empty(n, dtype=np.float64)
        tp[0] = sig[0]
        k = 1
        for i in range(1, n):
            if abs(sig[i] - tp[k - 1]) > 1e-12:
                tp[k] = sig[i]
                k += 1
        if k <= 2:
            return tp[:k]

        out = np.empty(k, dtype=np.float64)
        out[0] = tp[0]
        m = 1
        for i in range(1, k - 1):
            d1 = tp[i] - tp[i - 1]
            d2 = tp[i + 1] - tp[i]
            if d1 * d2 < 0.0:
                out[m] = tp[i]
                m += 1
        out[m] = tp[k - 1]
        return out[:m + 1]

    @njit(cache=True)
    def _run_4point_numba_core(tp_arr):
        n = len(tp_arr)
        stack = np.empty(n, dtype=np.float64)
        from_arr = np.empty(n // 2 + 1, dtype=np.float64)
        to_arr = np.empty(n // 2 + 1, dtype=np.float64)
        top = 0
        count = 0

        for i in range(n):
            stack[top] = tp_arr[i]
            top += 1
            while top >= 4:
                d0 = abs(stack[top - 3] - stack[top - 4])
                d1 = abs(stack[top - 2] - stack[top - 3])
                d2 = abs(stack[top - 1] - stack[top - 2])
                if d1 <= d0 and d1 <= d2:
                    from_arr[count] = stack[top - 3]
                    to_arr[count] = stack[top - 2]
                    count += 1
                    stack[top - 3] = stack[top - 1]
                    top -= 2
                else:
                    break

        return from_arr[:count], to_arr[:count], stack[:top]

    @njit(cache=True)

    def _fast_rainflow_numba(sig_1d, close_res):
        tp = _turning_points_numba(sig_1d)
        n_tp = len(tp)
        if n_tp < 2:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if n_tp <= 4:
            s_max = tp[0]
            s_min = tp[0]
            for i in range(1, n_tp):
                if tp[i] > s_max:
                    s_max = tp[i]
                if tp[i] < s_min:
                    s_min = tp[i]
            sa = np.empty(1, dtype=np.float64)
            sm = np.empty(1, dtype=np.float64)
            sa[0] = 0.5 * (s_max - s_min)
            sm[0] = 0.5 * (s_max + s_min)
            return sa, sm

        f1, t1, res = _run_4point_numba_core(tp)
        c1 = len(f1)

        if not close_res or len(res) < 2:
            return 0.5 * np.abs(t1 - f1), 0.5 * (t1 + f1)

        ext_idx = 0
        max_abs = abs(res[0])
        for i in range(1, len(res)):
            v = abs(res[i])
            if v > max_abs:
                max_abs = v
                ext_idx = i

        n_res = len(res)
        rot = np.empty(n_res + 1, dtype=np.float64)
        idx = 0
        for i in range(ext_idx, n_res):
            rot[idx] = res[i]
            idx += 1
        for i in range(0, ext_idx + 1):
            rot[idx] = res[i]
            idx += 1

        reordered = _turning_points_numba(rot)
        if len(reordered) >= 4:
            f2, t2, rem = _run_4point_numba_core(reordered)
        else:
            f2 = np.empty(0, dtype=np.float64)
            t2 = np.empty(0, dtype=np.float64)
            rem = reordered

        c2 = len(f2)
        n_pairs = len(rem) // 2
        tot = c1 + c2 + n_pairs
        if tot == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        sa = np.empty(tot, dtype=np.float64)
        sm = np.empty(tot, dtype=np.float64)
        for i in range(c1):
            sa[i] = 0.5 * abs(t1[i] - f1[i])
            sm[i] = 0.5 * (t1[i] + f1[i])
        for i in range(c2):
            sa[c1 + i] = 0.5 * abs(t2[i] - f2[i])
            sm[c1 + i] = 0.5 * (t2[i] + f2[i])
        for i in range(n_pairs):
            sa[c1 + c2 + i] = 0.5 * abs(rem[i + 1] - rem[i])
            sm[c1 + c2 + i] = 0.5 * (rem[i + 1] + rem[i])
        return sa, sm

    @njit(cache=True)
    def _neuber_single_cycle_numba(sa_el, sm_el, rm, rp02, mat_type):
        if rp02 <= 0.0 or (abs(sm_el) + sa_el) <= rp02:
            return sa_el, sm_el

        if mat_type == 1:
            e_mod, n_p = 170000.0, 0.14
            k_p = max(1.50 * rm, rp02 / (0.002 ** n_p))
        elif mat_type == 2:
            e_mod, n_p = 70000.0, 0.11
            k_p = max(1.61 * rm, rp02 / (0.002 ** n_p))
        else:
            e_mod, n_p = 210000.0, 0.15
            k_p = max(1.65 * rm, rp02 / (0.002 ** n_p))

        inv_n = 1.0 / max(n_p, 1e-4)
        sa_out = sa_el
        sm_out = sm_el

        if (2.0 * sa_el) > (1.5 * rp02):
            dse = 2.0 * sa_el
            target = (dse * dse) / e_mod
            dsig = min(dse, 2.0 * k_p * ((dse / e_mod) ** n_p))
            dsig = max(dsig, 1e-6)
            for _ in range(25):
                half_s = 0.5 * dsig
                pl_term = 2.0 * ((half_s / k_p) ** inv_n)
                f_val = (dsig * dsig) / e_mod + dsig * pl_term - target
                df_val = (2.0 * dsig) / e_mod + (1.0 + inv_n) * pl_term
                step = f_val / max(df_val, 1e-12)
                dsig = max(dsig - step, 1e-9)
                if abs(step) / max(dsig, 1.0) < 1e-7:
                    break
            sa_real = 0.5 * dsig
            eps_a_real = (sa_real / e_mod) + ((sa_real / k_p) ** inv_n)
            sa_out = e_mod * eps_a_real

        s_pk = abs(sm_el) + sa_el
        tgt_pk = (s_pk * s_pk) / e_mod
        s_real_pk = min(s_pk, k_p * ((s_pk / e_mod) ** n_p))
        for _ in range(20):
            pl_t = (s_real_pk / k_p) ** inv_n
            fv = (s_real_pk * s_real_pk) / e_mod + s_real_pk * pl_t - tgt_pk
            dfv = (2.0 * s_real_pk) / e_mod + (1.0 + inv_n) * pl_t
            s_real_pk = max(s_real_pk - fv / max(dfv, 1e-12), 1e-6)

        max_allow_sm = max(s_real_pk - sa_out, 0.0)
        if abs(sm_out) > max_allow_sm:
            sm_out = max_allow_sm if sm_out >= 0.0 else -max_allow_sm
        return sa_out, sm_out

    @njit(cache=True)
    def _eval_signal_damage_numba(sig_1d, close_res, ms_code, m_fkm, rm, k1, eff_k2, nd, sd, is_dauerfest, auto_neuber, rp02, mat_type):
        sa_arr, sm_arr = _fast_rainflow_numba(sig_1d, close_res)
        n_cyc = len(sa_arr)
        if n_cyc == 0:
            return 0.0

        m = max(m_fkm, 0.0)
        m2 = m / 3.0
        rm_safe = max(rm, 1.0)
        dmg_sum = 0.0

        for i in range(n_cyc):
            a = sa_arr[i]
            if a <= 0.0:
                continue
            mv = sm_arr[i]
            if auto_neuber:
                a, mv = _neuber_single_cycle_numba(a, mv, rm, rp02, mat_type)
                if a <= 0.0:
                    continue

            if ms_code == 2:      # none
                sa_eq = a
            elif ms_code == 1:    # goodman
                denom = max(1.0 - mv / rm_safe, 0.05)
                sa_eq = a / denom
            else:
                s_max = mv + a
                s_min = mv - a
                r = (s_min / s_max) if abs(s_max) > 1e-12 else -1.0
                if ms_code == 3:  # dnvgl_0361
                    if r > 1.0:
                        sa_eq = a
                    elif r <= 0.0:
                        sa_eq = a + m * mv
                    else:
                        sa_eq = ((1.0 + m) / (1.0 + m2)) * (a + m2 * mv)
                else:             # fkm (0)
                    if r > 1.0:
                        sa_eq = a * (1.0 - m)
                    elif r <= 0.0:
                        sa_eq = a + m * mv
                    elif r < 0.5:
                        sa_eq = (1.0 + m) * (a + m2 * mv) / (1.0 + m2)
                    else:
                        sa_eq = (1.0 + m) * (1.0 + 3.0 * m2) / (1.0 + m2) * a

            if sa_eq <= 0.0:
                continue
            if is_dauerfest:
                if sa_eq >= sd:
                    dmg_sum += 1.0 / (nd * ((sd / sa_eq) ** k1))
            else:
                if sa_eq >= sd:
                    dmg_sum += 1.0 / (nd * ((sd / sa_eq) ** k1))
                else:
                    dmg_sum += 1.0 / (nd * ((sd / sa_eq) ** eff_k2))

        return dmg_sum

    @njit(cache=True)
    def _cp_eval_numba(tensor_time, normals, t1, t2, close_res, ms_code, m_fkm, rm, k1, k2, nd, sd, slope_code, auto_neuber, rp02, mat_type):
        n_time = tensor_time.shape[0]
        n_planes = normals.shape[0]

        fw_tau = 0.5773502691896258
        sd_tau = sd * fw_tau
        m_tau = m_fkm * fw_tau
        rm_tau = rm * fw_tau
        rp02_tau = rp02 * fw_tau
        is_dauerfest = (slope_code == 2)
        eff_k2 = (2.0 * k1 - 1.0) if (slope_code == 0) else k2

        sn = np.empty(n_time, dtype=np.float64)
        tn = np.empty(n_time, dtype=np.float64)
        t1_buf = np.empty(n_time, dtype=np.float64)
        t2_buf = np.empty(n_time, dtype=np.float64)

        best_d = -1.0
        best_max_abs = 0.0
        best_mean = 0.0

        for p in range(n_planes):
            nx, ny, nz = normals[p, 0], normals[p, 1], normals[p, 2]
            t1x, t1y, t1z = t1[p, 0], t1[p, 1], t1[p, 2]
            t2x, t2y, t2z = t2[p, 0], t2[p, 1], t2[p, 2]

            sn_min = 1e300
            sn_max = -1e300
            max_tau_mag = -1.0
            ref_1 = 0.0
            ref_2 = 0.0

            for t in range(n_time):
                sxx = tensor_time[t, 0]
                syy = tensor_time[t, 1]
                szz = tensor_time[t, 2]
                sxy = tensor_time[t, 3]
                syz = tensor_time[t, 4]
                sxz = tensor_time[t, 5]

                tx = sxx * nx + sxy * ny + sxz * nz
                ty = sxy * nx + syy * ny + syz * nz
                tz = sxz * nx + syz * ny + szz * nz

                s_val = tx * nx + ty * ny + tz * nz
                sn[t] = s_val
                if s_val < sn_min:
                    sn_min = s_val
                if s_val > sn_max:
                    sn_max = s_val

                u1 = tx * t1x + ty * t1y + tz * t1z
                u2 = tx * t2x + ty * t2y + tz * t2z
                t1_buf[t] = u1
                t2_buf[t] = u2
                mag = (u1 * u1 + u2 * u2) ** 0.5
                if mag > max_tau_mag:
                    max_tau_mag = mag
                    ref_1 = u1
                    ref_2 = u2

            ref_norm = max((ref_1 * ref_1 + ref_2 * ref_2) ** 0.5, 1e-12)
            inv_ref = 1.0 / ref_norm
            tn_min = 1e300
            tn_max = -1e300
            for t in range(n_time):
                tv = (t1_buf[t] * ref_1 + t2_buf[t] * ref_2) * inv_ref
                tn[t] = tv
                if tv < tn_min:
                    tn_min = tv
                if tv > tn_max:
                    tn_max = tv

            d_sig = 0.0
            if (sn_max - sn_min) > 1e-4:
                d_sig = _eval_signal_damage_numba(
                    sn, close_res, ms_code, m_fkm, rm, k1, eff_k2, nd, sd, is_dauerfest, auto_neuber, rp02, mat_type
                )

            d_tau = 0.0
            if (tn_max - tn_min) > 1e-4:
                d_tau = _eval_signal_damage_numba(
                    tn, close_res, ms_code, m_tau, rm_tau, k1, eff_k2, nd, sd_tau, is_dauerfest, auto_neuber, rp02_tau, mat_type
                )

            if d_sig <= 0.0 and d_tau <= 0.0:
                d_tot = 0.0
            elif d_sig <= 0.0:
                d_tot = d_tau
            elif d_tau <= 0.0:
                d_tot = d_sig
            else:
                d_max_comp = max(d_sig, d_tau)
                k_eff = k1 if (d_max_comp >= 1.0 or is_dauerfest) else eff_k2
                a_sig = d_sig ** (1.0 / k_eff)
                a_tau = d_tau ** (1.0 / k_eff)
                a_tot = (a_sig * a_sig + a_tau * a_tau) ** 0.5
                k_out = k1 if (a_tot >= 1.0 or is_dauerfest) else k_eff
                d_tot = a_tot ** k_out

            if d_tot > best_d:
                best_d = d_tot
                m_abs = 0.0
                m_sum = 0.0
                for t in range(n_time):
                    sv = sn[t]
                    tv = 1.7320508075688772 * tn[t]
                    eq = (sv * sv + tv * tv) ** 0.5
                    if sv < -1e-6:
                        eq = -eq
                    if abs(eq) > m_abs:
                        m_abs = abs(eq)
                    m_sum += eq
                best_max_abs = m_abs
                best_mean = m_sum / max(n_time, 1)

        return max(best_d, 0.0), best_max_abs, best_mean

    @njit(cache=True)
    def _swt_single_cycle_numba(sa_el, sm_el, e_mod, sf_p, ef_p, b_exp, c_exp, k_p, n_p, nd_cutoff, use_neuber, f_tot):
        if sa_el <= 1e-6:
            return 0.0
        inv_n = 1.0 / max(n_p, 1e-4)

        if use_neuber:
            dse = 2.0 * sa_el
            tgt = (dse * dse) / e_mod
            dsig = min(dse, 2.0 * k_p * ((dse / e_mod) ** n_p))
            dsig = max(dsig, 1e-6)
            for _ in range(25):
                hs = 0.5 * dsig
                pl = 2.0 * ((hs / k_p) ** inv_n)
                fv = (dsig * dsig) / e_mod + dsig * pl - tgt
                dfv = (2.0 * dsig) / e_mod + (1.0 + inv_n) * pl
                step = fv / max(dfv, 1e-12)
                dsig = max(dsig - step, 1e-9)
                if abs(step) / max(dsig, 1.0) < 1e-7:
                    break

            sa_real = 0.5 * dsig
            eps_a = (sa_real / e_mod) + ((sa_real / k_p) ** inv_n)

            s_pk_el = abs(sm_el) + sa_el
            tgt_pk = (s_pk_el * s_pk_el) / e_mod
            s_pk_real = min(s_pk_el, k_p * ((s_pk_el / e_mod) ** n_p))
            for _ in range(20):
                pl_p = (s_pk_real / k_p) ** inv_n
                fv = (s_pk_real * s_pk_real) / e_mod + s_pk_real * pl_p - tgt_pk
                dfv = (2.0 * s_pk_real) / e_mod + (1.0 + inv_n) * pl_p
                s_pk_real = max(s_pk_real - fv / max(dfv, 1e-12), 1e-6)

            sm_real = max(s_pk_real - sa_real, 0.0)
            if sm_el < 0.0:
                sm_real = -sm_real
            s_max = sm_real + sa_real
        else:
            sa_real = sa_el
            eps_a = (sa_real / e_mod) + ((sa_real / k_p) ** inv_n)
            s_max = sm_el + sa_el

        if s_max <= 0.0:
            return 0.0

        f_safe = max(f_tot, 1e-4)
        pswt_sq = (s_max * eps_a * e_mod) / (f_safe * f_safe)
        c1 = sf_p * sf_p
        c2 = sf_p * ef_p * e_mod
        e1 = 2.0 * b_exp
        e2 = b_exp + c_exp

        if nd_cutoff < 1e11:
            p_min = c1 * ((2.0 * nd_cutoff) ** e1) + c2 * ((2.0 * nd_cutoff) ** e2)
            if pswt_sq <= p_min:
                return 0.0

        log_lo = 0.0
        log_hi = 12.0
        for _ in range(45):
            log_mid = 0.5 * (log_lo + log_hi)
            two_n = 10.0 ** log_mid
            f_mid = c1 * (two_n ** e1) + c2 * (two_n ** e2) - pswt_sq
            if f_mid > 0.0:
                log_lo = log_mid
            else:
                log_hi = log_mid

        n_cyc = 0.5 * (10.0 ** (0.5 * (log_lo + log_hi)))
        return 1.0 / max(n_cyc, 1.0)

    @njit(cache=True)
    def _eval_signal_swt_numba(sig_1d, close_res, e_mod, sf_p, ef_p, b_exp, c_exp, k_p, n_p, nd_cutoff, use_neuber, f_tot):
        sa_arr, sm_arr = _fast_rainflow_numba(sig_1d, close_res)
        dmg_sum = 0.0
        for i in range(len(sa_arr)):
            dmg_sum += _swt_single_cycle_numba(
                sa_arr[i], sm_arr[i], e_mod, sf_p, ef_p, b_exp, c_exp, k_p, n_p, nd_cutoff, use_neuber, f_tot
            )
        return dmg_sum

    @njit(cache=True)
    def _cp_eval_swt_numba(tensor_time, normals, t1, t2, close_res, nd_cutoff, e_mod, sf_p, ef_p, b_exp, c_exp, k_p, n_p, use_neuber, f_tot):
        n_time = tensor_time.shape[0]
        n_planes = normals.shape[0]
        sn = np.empty(n_time, dtype=np.float64)

        best_d = -1.0
        best_max_abs = 0.0
        best_mean = 0.0

        for p in range(n_planes):
            nx, ny, nz = normals[p, 0], normals[p, 1], normals[p, 2]
            sn_min, sn_max = 1e300, -1e300

            for t in range(n_time):
                sxx, syy, szz = tensor_time[t, 0], tensor_time[t, 1], tensor_time[t, 2]
                sxy, syz, sxz = tensor_time[t, 3], tensor_time[t, 4], tensor_time[t, 5]

                tx = sxx * nx + sxy * ny + sxz * nz
                ty = sxy * nx + syy * ny + syz * nz
                tz = sxz * nx + syz * ny + szz * nz

                s_val = tx * nx + ty * ny + tz * nz
                sn[t] = s_val
                if s_val < sn_min:
                    sn_min = s_val
                if s_val > sn_max:
                    sn_max = s_val

            d_tot = 0.0
            if (sn_max - sn_min) > 1e-4:
                d_tot = _eval_signal_swt_numba(sn, close_res, e_mod, sf_p, ef_p, b_exp, c_exp, k_p, n_p, nd_cutoff, use_neuber, f_tot)

            if d_tot > best_d:
                best_d = d_tot
                m_abs, m_sum = 0.0, 0.0
                for t in range(n_time):
                    sv = sn[t]
                    if abs(sv) > m_abs:
                        m_abs = abs(sv)
                    m_sum += sv
                best_max_abs = m_abs
                best_mean = m_sum / max(n_time, 1)

        return max(best_d, 0.0), best_max_abs, best_mean

def _run_4point_numpy(tp_arr):
    """Schneller 4-Punkt-Rainflow-Zähler in reinem Python/NumPy ohne Pandas-Overhead."""
    stack = []
    from_list = []
    to_list = []
    for val in tp_arr:
        stack.append(float(val))
        while len(stack) >= 4:
            d0 = abs(stack[-3] - stack[-4])
            d1 = abs(stack[-2] - stack[-3])
            d2 = abs(stack[-1] - stack[-2])
            if d1 <= d0 and d1 <= d2:
                from_list.append(stack[-3])
                to_list.append(stack[-2])
                del stack[-3:-1]
            else:
                break
    return from_list, to_list, np.array(stack, dtype=float)


def _fast_rainflow_cycles(sig_1d, close_res):
    """Gibt (sa, sm) als NumPy-Arrays zurück – mit Numba-JIT falls verfügbar."""
    if _HAS_NUMBA:
        return _fast_rainflow_numba(np.asarray(sig_1d, dtype=np.float64), bool(close_res))

    tp = get_turning_points(sig_1d)
    if len(tp) < 2:
        return np.empty(0), np.empty(0)
    if len(tp) <= 4:
        s_max = float(np.max(tp))
        s_min = float(np.min(tp))
        return np.array([0.5 * (s_max - s_min)]), np.array([0.5 * (s_max + s_min)])

    f_all, t_all, res = _run_4point_numpy(tp)

    if close_res and len(res) >= 2:
        ext_idx = int(np.argmax(np.abs(res)))
        reordered = get_turning_points(np.concatenate([res[ext_idx:], res[:ext_idx + 1]]))
        if len(reordered) >= 4:
            f_r, t_r, rem = _run_4point_numpy(reordered)
            f_all.extend(f_r)
            t_all.extend(t_r)
        else:
            rem = reordered

        if len(rem) >= 2:
            n_pairs = len(rem) // 2
            f_all.extend(rem[:n_pairs].tolist())
            t_all.extend(rem[1:n_pairs + 1].tolist())

    if not f_all:
        return np.empty(0), np.empty(0)
    f_arr = np.asarray(f_all, dtype=float)
    t_arr = np.asarray(t_all, dtype=float)
    return 0.5 * np.abs(t_arr - f_arr), 0.5 * (t_arr + f_arr)

def evaluate_critical_plane_node(tensor_time, close_res, ms_method, m_fkm, rm, k1, k2, nd, sd, slope_mode,
                                 need_plot=False, matrix_weights=None, auto_neuber=False, rp02=355.0,
                                 mat_type=0, return_history=False, strain_params=None):
    if _HAS_NUMBA and not need_plot and not return_history and matrix_weights is None:
        if strain_params is not None:
            d_tot, m_abs, m_mean = _cp_eval_swt_numba(
                np.asarray(tensor_time, dtype=np.float64), _CP_NORMALS, _CP_T1, _CP_T2,
                bool(close_res), float(nd),
                float(strain_params["e_mod"]), float(strain_params["sf_p"]),
                float(strain_params["ef_p"]), float(strain_params["b_exp"]),
                float(strain_params["c_exp"]), float(strain_params["k_p"]),
                float(strain_params["n_p"]), bool(auto_neuber),
                float(strain_params.get("f_tot", 1.0))
            )
            return d_tot, (m_abs, m_mean, None, None, False)
        ms_map = {"fkm": 0, "goodman": 1, "none": 2, "dnvgl_0361": 3}
        sl_map = {"haibach": 0, "custom": 1, "dauerfest": 2}
        d_tot, m_abs, m_mean = _cp_eval_numba(
            np.asarray(tensor_time, dtype=np.float64),
            _CP_NORMALS, _CP_T1, _CP_T2,
            bool(close_res),
            ms_map.get(ms_method, 0),
            float(m_fkm), float(rm), float(k1), float(k2), float(nd), float(sd),
            sl_map.get(slope_mode, 0),
            bool(auto_neuber), float(rp02), int(mat_type)
        )
        return d_tot, (m_abs, m_mean, None, None, False)

    """Wertet alle Schnittebenen nach FKM-Interaktion aus und gibt die kritischste Ebene zurück."""
    sigma_n, tau_n = compute_plane_stresses(tensor_time)
    fw_tau = 1.0 / np.sqrt(3.0)
    sd_tau = sd * fw_tau
    m_tau = m_fkm * fw_tau

    ptp_s = np.ptp(sigma_n, axis=1)
    ptp_t = np.ptp(tau_n, axis=1)

    best_d = -1.0
    best_info = (0.0, 0.0, np.zeros(len(tensor_time), dtype=np.float32), None, False)

    for p in range(sigma_n.shape[0]):
        sn = sigma_n[p]
        tn = tau_n[p]

        # 1. Normalspannung in Ebene p
        d_sig = 0.0
        sa_s = np.empty(0)
        if ptp_s[p] > 1e-4:
            skip_s = False
            if slope_mode == "dauerfest" and not auto_neuber and matrix_weights is None and strain_params is None:
                sa_up = 0.5 * float(ptp_s[p])
                sm_up = max(float(np.max(sn)), 0.0)
                if ms_method == "none":
                    sa_eq_up = sa_up
                elif ms_method == "goodman":
                    sa_eq_up = sa_up / max(1.0 - sm_up / max(rm, 1.0), 0.05)
                else:
                    sa_eq_up = sa_up + max(m_fkm, 0.0) * sm_up
                if sa_eq_up < sd:
                    skip_s = True

            if not skip_s:
                if matrix_weights is not None:
                    sa_s = 0.5 * np.abs(sn[1::2] - sn[0::2])
                    sm_s = 0.5 * (sn[1::2] + sn[0::2])
                else:
                    sa_s, sm_s = _fast_rainflow_cycles(sn, close_res)
                if len(sa_s) > 0:
                    if strain_params is not None:
                        d_c_s = compute_swt_strain_damage(
                            sa_s, sm_s, strain_params["e_mod"], strain_params["sf_p"],
                            strain_params["ef_p"], strain_params["b_exp"],
                            strain_params["c_exp"], strain_params["k_p"],
                            strain_params["n_p"], nd, use_neuber=auto_neuber,
                            f_tot=float(strain_params.get("f_tot", 1.0))
                        )
                    else:
                        if auto_neuber:
                            sa_s, sm_s = apply_auto_neuber_correction(sa_s, sm_s, rm, rp02, mat_type)
                        sa_eq_s = transform_mean_stress(sa_s, sm_s, ms_method, m_fkm, rm)
                        d_c_s = compute_cycle_damage(sa_eq_s, k1, k2, nd, sd, slope_mode)
                    d_sig = float(np.sum(d_c_s * matrix_weights if matrix_weights is not None else d_c_s))

        # 2. Schubspannung in Ebene p (bei SWT nur Normalspannung auswerten)
        d_tau = 0.0
        sa_t = np.empty(0)
        if strain_params is None and ptp_t[p] > 1e-4:
            skip_t = False
            if slope_mode == "dauerfest" and not auto_neuber and matrix_weights is None:
                sa_up = 0.5 * float(ptp_t[p])
                sm_up = max(float(np.max(tn)), 0.0)
                rm_t = rm * fw_tau
                if ms_method == "none":
                    sa_eq_up = sa_up
                elif ms_method == "goodman":
                    sa_eq_up = sa_up / max(1.0 - sm_up / max(rm_t, 1.0), 0.05)
                else:
                    sa_eq_up = sa_up + max(m_tau, 0.0) * sm_up
                if sa_eq_up < sd_tau:
                    skip_t = True

            if not skip_t:
                if matrix_weights is not None:
                    sa_t = 0.5 * np.abs(tn[1::2] - tn[0::2])
                    sm_t = 0.5 * (tn[1::2] + tn[0::2])
                else:
                    sa_t, sm_t = _fast_rainflow_cycles(tn, close_res)
                if len(sa_t) > 0:
                    if auto_neuber:
                        sa_t, sm_t = apply_auto_neuber_correction(sa_t, sm_t, rm * fw_tau, rp02 * fw_tau, mat_type)
                    sa_eq_t = transform_mean_stress(sa_t, sm_t, ms_method, m_tau, rm * fw_tau)
                    d_c_t = compute_cycle_damage(sa_eq_t, k1, k2, nd, sd_tau, slope_mode)
                    d_tau = float(np.sum(d_c_t * matrix_weights if matrix_weights is not None else d_c_t))

        # 3. Quadratische FKM-Interaktion Normal + Schub (bzw. Normalspannung bei SWT)
        if strain_params is not None:
            d_tot = d_sig
        elif d_sig <= 0.0 and d_tau <= 0.0:
            d_tot = 0.0
        elif d_sig <= 0.0:
            d_tot = d_tau
        elif d_tau <= 0.0:
            d_tot = d_sig
        else:
            d_max_comp = max(d_sig, d_tau)
            if d_max_comp >= 1.0 or slope_mode == "dauerfest":
                k_eff = k1
            else:
                k_eff = (2.0 * k1 - 1.0) if slope_mode == "haibach" else k2
            a_sig = d_sig ** (1.0 / k_eff)
            a_tau = d_tau ** (1.0 / k_eff)
            a_tot = float(np.hypot(a_sig, a_tau))
            k_out = k1 if (a_tot >= 1.0 or slope_mode == "dauerfest") else k_eff
            d_tot = float(a_tot ** k_out)

        if d_tot > best_d:
            best_d = d_tot
            if strain_params is not None:
                eq_sig = sn.copy()
                use_tau_plot = False
            else:
                eq_sig = np.hypot(sn, np.sqrt(3.0) * tn) * np.where(sn >= -1e-6, 1.0, -1.0)
                use_tau_plot = d_tau > d_sig
            plot_pack = None
            if need_plot:
                if use_tau_plot and len(sa_t) > 0:
                    col_plot = (
                        pd.DataFrame({"from": tn[0::2], "to": tn[1::2]})
                        if matrix_weights is not None
                        else extract_closed_collective(tn, close_residuals=close_res)
                    )
                    plot_pack = (col_plot, sd_tau, m_tau, rm * fw_tau)
                elif len(sa_s) > 0:
                    col_plot = (
                        pd.DataFrame({"from": sn[0::2], "to": sn[1::2]})
                        if matrix_weights is not None
                        else extract_closed_collective(sn, close_residuals=close_res)
                    )
                    plot_pack = (col_plot, sd, m_fkm, rm)

            best_info = (float(np.max(np.abs(eq_sig))), float(np.mean(eq_sig)), eq_sig, plot_pack, use_tau_plot)

    return max(best_d, 0.0), best_info



_WORKER_CTX = {}

def _init_fatigue_worker(unit_tensors, load_vectors, hyp_key, close_res,
                         ms_method, m_fkm, rm, k1, k2, nd, sd, slope_mode,
                         surface_mask, cp_step_deg=22.5, interp_cfg=None,
                         active_node_mask=None, matrix_weights=None,
                         rp02=355.0, mat_type=0, auto_neuber=False, strain_cfg=None):

    set_critical_plane_step(cp_step_deg)
    _WORKER_CTX["unit_tensors"] = unit_tensors
    _WORKER_CTX["load_vectors"] = load_vectors
    _WORKER_CTX["hyp_key"] = hyp_key
    _WORKER_CTX["close_res"] = close_res
    _WORKER_CTX["ms_method"] = ms_method
    _WORKER_CTX["m_fkm"] = m_fkm
    _WORKER_CTX["rm"] = rm
    _WORKER_CTX["k1"] = k1
    _WORKER_CTX["k2"] = k2
    _WORKER_CTX["nd"] = nd
    _WORKER_CTX["sd"] = sd
    _WORKER_CTX["slope_mode"] = slope_mode
    _WORKER_CTX["surface_mask"] = surface_mask
    _WORKER_CTX["active_node_mask"] = active_node_mask
    _WORKER_CTX["interp_cfg"] = interp_cfg
    _WORKER_CTX["matrix_weights"] = matrix_weights
    _WORKER_CTX["rp02"] = rp02
    _WORKER_CTX["mat_type"] = mat_type
    _WORKER_CTX["auto_neuber"] = auto_neuber
    _WORKER_CTX["strain_cfg"] = strain_cfg

def _get_node_param(val_or_arr, g_idx):
    if isinstance(val_or_arr, (np.ndarray, list, tuple)):
        return val_or_arr[g_idx]
    return val_or_arr


def _fatigue_slice_worker(bounds):
    start, end = bounds
    sl = slice(start, end)
    ctx = _WORKER_CTX
    hyp_key = ctx["hyp_key"]
    n_sub = end - start
    max_abs = np.zeros(n_sub, dtype=np.float32)
    max_mises = np.zeros(n_sub, dtype=np.float32)
    mean_sig = np.zeros(n_sub, dtype=np.float32)
    dmg_sub = np.zeros(n_sub, dtype=float)

    eval_mask = np.ones(n_sub, dtype=bool)
    if ctx["active_node_mask"] is not None:
        eval_mask &= ctx["active_node_mask"][sl]
    if ctx["surface_mask"] is not None:
        eval_mask &= ctx["surface_mask"][sl]

    surf_local = np.flatnonzero(eval_mask)
    if len(surf_local) == 0:
        return start, end, max_abs, max_mises, mean_sig, dmg_sub

    global_idx = surf_local + start
    blk = _evaluate_tensor_block(ctx.get("interp_cfg"), ctx["unit_tensors"], ctx["load_vectors"], global_idx)

    sxx, syy, szz = blk[:, :, 0], blk[:, :, 1], blk[:, :, 2]
    sxy, syz, sxz = blk[:, :, 3], blk[:, :, 4], blk[:, :, 5]
    mises_sub = np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
    )
    max_mises[surf_local] = np.max(mises_sub, axis=1)

    sd_ctx = ctx["sd"]
    sd_sub = _get_node_param(sd_ctx, global_idx)

    if hyp_key == "critical_plane":
        scfg = ctx.get("strain_cfg")
        act_mask = np.any(np.ptp(blk, axis=1) > 1e-4, axis=1)
        if np.any(act_mask):
            mises_approx = mises_sub[act_mask]
            sd_sub_act = sd_sub[act_mask] if isinstance(sd_sub, np.ndarray) else float(sd_sub)
            slope_sub_act = _get_node_param(ctx["slope_mode"], global_idx[act_mask])
            if isinstance(slope_sub_act, np.ndarray):
                min_ratio = np.where(slope_sub_act == "dauerfest", 0.85, 0.05)
            else:
                min_ratio = 0.85 if slope_sub_act == "dauerfest" else 0.05
            is_st_sub = scfg["is_strain"][global_idx[act_mask]] if scfg is not None else False
            relevant = (np.max(mises_approx, axis=1) > (min_ratio * sd_sub_act)) | is_st_sub
            act_indices = np.flatnonzero(act_mask)[relevant]
        else:
            act_indices = np.array([], dtype=int)

        for idx_in_blk in act_indices:
            loc_idx = int(surf_local[idx_in_blk])
            g_node = start + loc_idx
            sp_node = None
            if scfg is not None and scfg["is_strain"][g_node]:
                sp_node = {k: float(scfg[k][g_node]) for k in ("e_mod", "sf_p", "ef_p", "b_exp", "c_exp", "k_p", "n_p", "f_tot")}
            d_tot, (m_abs, m_mean, _, _, _) = evaluate_critical_plane_node(
                blk[idx_in_blk],
                ctx["close_res"],
                str(_get_node_param(ctx["ms_method"], g_node)),
                float(_get_node_param(ctx["m_fkm"], g_node)),
                float(_get_node_param(ctx["rm"], g_node)),
                float(_get_node_param(ctx["k1"], g_node)),
                float(_get_node_param(ctx["k2"], g_node)),
                float(_get_node_param(ctx["nd"], g_node)),
                float(_get_node_param(sd_ctx, g_node)),
                str(_get_node_param(ctx["slope_mode"], g_node)),
                need_plot=False,
                matrix_weights=ctx.get("matrix_weights"),
                auto_neuber=bool(ctx.get("auto_neuber", False)),
                rp02=float(_get_node_param(ctx.get("rp02", 355.0), g_node)),
                mat_type=int(_get_node_param(ctx.get("mat_type", 0), g_node)),
                strain_params=sp_node,
            )

            max_abs[loc_idx] = m_abs
            mean_sig[loc_idx] = m_mean
            dmg_sub[loc_idx] = d_tot
        return start, end, max_abs, max_mises, mean_sig, dmg_sub


    if hyp_key == "signed_mises_trace":
        signed_sub = np.where((sxx + syy + szz) >= 0.0, mises_sub, -mises_sub)
        abs_sub = mises_sub
    else:
        q = (sxx + syy + szz) / 3.0
        a11, a22, a33 = sxx - q, syy - q, szz - q
        p2 = a11 * a11 + a22 * a22 + a33 * a33 + 2.0 * (sxy * sxy + syz * syz + sxz * sxz)
        p = np.sqrt(p2 / 6.0)
        inv_p = np.divide(1.0, p, out=np.zeros_like(p), where=(p > 1e-12))
        b11, b22, b33 = a11 * inv_p, a22 * inv_p, a33 * inv_p
        b12, b23, b13 = sxy * inv_p, syz * inv_p, sxz * inv_p
        det_b = (
            b11 * (b22 * b33 - b23 * b23)
            - b12 * (b12 * b33 - b23 * b13)
            + b13 * (b12 * b23 - b22 * b13)
        )
        phi = np.arccos(np.clip(0.5 * det_b, -1.0, 1.0)) / 3.0
        s1 = q + 2.0 * p * np.cos(phi)
        s3 = q + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
        abs_max_p = np.where(np.abs(s1) >= np.abs(s3), s1, s3)
        if hyp_key == "max_principal":
            signed_sub = abs_max_p
            abs_sub = np.abs(abs_max_p)
        else:
            signed_sub = np.where(abs_max_p >= 0.0, mises_sub, -mises_sub)
            abs_sub = mises_sub

    max_abs[surf_local] = np.max(abs_sub, axis=1)
    mean_sig[surf_local] = np.mean(signed_sub, axis=1)

    max_range = np.ptp(signed_sub, axis=1)
    act_mask = max_range > 1e-4

    mat_w = ctx.get("matrix_weights")
    auto_neuber = bool(ctx.get("auto_neuber", False))


    for idx_in_sub in np.flatnonzero(act_mask):
        loc_idx = int(surf_local[idx_in_sub])
        g_node = start + loc_idx
        slope_node = str(_get_node_param(ctx["slope_mode"], g_node))
        sd_node = float(_get_node_param(sd_ctx, g_node))
        ms_node = str(_get_node_param(ctx["ms_method"], g_node))
        m_node = float(_get_node_param(ctx["m_fkm"], g_node))
        rm_node = float(_get_node_param(ctx["rm"], g_node))
        rp02_node = float(_get_node_param(ctx.get("rp02", 355.0), g_node))
        mat_type_node = int(_get_node_param(ctx.get("mat_type", 0), g_node))

        scfg = ctx.get("strain_cfg")
        is_strain_node = bool(scfg["is_strain"][g_node]) if scfg is not None else False

        if mat_w is not None:
            sig_seq = signed_sub[idx_in_sub]
            sa = 0.5 * np.abs(sig_seq[1::2] - sig_seq[0::2])
            sm = 0.5 * (sig_seq[1::2] + sig_seq[0::2])
            if is_strain_node:
                d_cycles = compute_swt_strain_damage(
                    sa, sm, float(scfg["e_mod"][g_node]), float(scfg["sf_p"][g_node]),
                    float(scfg["ef_p"][g_node]), float(scfg["b_exp"][g_node]),
                    float(scfg["c_exp"][g_node]), float(scfg["k_p"][g_node]),
                    float(scfg["n_p"][g_node]), float(_get_node_param(ctx["nd"], g_node)),
                    f_tot=float(scfg.get("f_tot", np.ones(1))[g_node] if "f_tot" in scfg else 1.0),
                    use_neuber=auto_neuber
                )
            else:
                if auto_neuber:
                    sa, sm = apply_auto_neuber_correction(sa, sm, rm_node, rp02_node, mat_type_node)
                sa_eq = transform_mean_stress(sa, sm, ms_node, m_node, rm_node)
                d_cycles = compute_cycle_damage(
                    sa_eq, float(_get_node_param(ctx["k1"], g_node)),
                    float(_get_node_param(ctx["k2"], g_node)),
                    float(_get_node_param(ctx["nd"], g_node)), sd_node, slope_node
                )
            dmg_sub[loc_idx] = float(np.sum(d_cycles * mat_w))
            continue

        if slope_node == "dauerfest" and not is_strain_node:
            sa_up = 0.5 * max_range[idx_in_sub]
            sm_up = max(float(np.max(signed_sub[idx_in_sub])), 0.0)
            if ms_node == "none":
                sa_eq_up = sa_up
            elif ms_node == "goodman":
                sa_eq_up = sa_up / max(1.0 - sm_up / max(rm_node, 1.0), 0.05)
            else:
                sa_eq_up = sa_up + max(m_node, 0.0) * sm_up
            if sa_eq_up < sd_node:
                continue

        sa, sm = _fast_rainflow_cycles(signed_sub[idx_in_sub], ctx["close_res"])
        if len(sa) > 0:
            if is_strain_node:
                d_cycles = compute_swt_strain_damage(
                    sa, sm, float(scfg["e_mod"][g_node]), float(scfg["sf_p"][g_node]),
                    float(scfg["ef_p"][g_node]), float(scfg["b_exp"][g_node]),
                    float(scfg["c_exp"][g_node]), float(scfg["k_p"][g_node]),
                    float(scfg["n_p"][g_node]), float(_get_node_param(ctx["nd"], g_node)),
                    f_tot=float(scfg.get("f_tot", np.ones(1))[g_node] if "f_tot" in scfg else 1.0),
                    use_neuber=auto_neuber
                )
            else:
                if auto_neuber:
                    sa, sm = apply_auto_neuber_correction(sa, sm, rm_node, rp02_node, mat_type_node)
                sa_eq = transform_mean_stress(sa, sm, ms_node, m_node, rm_node)
                d_cycles = compute_cycle_damage(
                    sa_eq, float(_get_node_param(ctx["k1"], g_node)),
                    float(_get_node_param(ctx["k2"], g_node)),
                    float(_get_node_param(ctx["nd"], g_node)), sd_node, slope_node
                )
            dmg_sub[loc_idx] = float(np.sum(d_cycles))

    return start, end, max_abs, max_mises, mean_sig, dmg_sub


def compute_equivalent_stress_history(total_tensor, hypothesis="signed_mises_trace"):
    n_nodes, n_time, _ = total_tensor.shape
    signed_out = np.empty((n_nodes, n_time), dtype=np.float32)
    abs_out = np.empty((n_nodes, n_time), dtype=np.float32)

    # Verarbeitung in Knoten-Blöcken spart massiv RAM und nutzt den CPU-Cache optimal
    chunk_size = 5000
    for start in range(0, n_nodes, chunk_size):
        end = min(start + chunk_size, n_nodes)
        blk = total_tensor[start:end]

        sxx, syy, szz = blk[:, :, 0], blk[:, :, 1], blk[:, :, 2]
        sxy, syz, sxz = blk[:, :, 3], blk[:, :, 4], blk[:, :, 5]

        if hypothesis == "signed_mises_trace":
            mises = np.sqrt(
                0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                + 3.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
            )
            trace = sxx + syy + szz
            signed_out[start:end] = np.where(trace >= 0.0, mises, -mises)
            abs_out[start:end] = mises
            continue

        # Analytische Eigenwerte einer symmetrischen 3x3-Matrix (ohne eigvalsh & 4D-Array)
        q = (sxx + syy + szz) / 3.0
        a11 = sxx - q
        a22 = syy - q
        a33 = szz - q

        p2 = a11 * a11 + a22 * a22 + a33 * a33 + 2.0 * (sxy * sxy + syz * syz + sxz * sxz)
        p = np.sqrt(p2 / 6.0)

        # Determinante von B = (1/p) * (A - q*I)
        inv_p = np.divide(1.0, p, out=np.zeros_like(p), where=(p > 1e-12))
        b11, b22, b33 = a11 * inv_p, a22 * inv_p, a33 * inv_p
        b12, b23, b13 = sxy * inv_p, syz * inv_p, sxz * inv_p

        det_b = (
            b11 * (b22 * b33 - b23 * b23)
            - b12 * (b12 * b33 - b23 * b13)
            + b13 * (b12 * b23 - b22 * b13)
        )
        r = np.clip(0.5 * det_b, -1.0, 1.0)
        phi = np.arccos(r) / 3.0

        # Größter (s1) und kleinster (s3) Eigenwert
        s1 = q + 2.0 * p * np.cos(phi)
        s3 = q + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
        abs_max_principal = np.where(np.abs(s1) >= np.abs(s3), s1, s3)

        if hypothesis == "max_principal":
            signed_out[start:end] = abs_max_principal
            abs_out[start:end] = np.abs(abs_max_principal)
        else:
            mises = np.sqrt(
                0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                + 3.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
            )
            signed_out[start:end] = np.where(abs_max_principal >= 0.0, mises, -mises)
            abs_out[start:end] = mises

    return signed_out, abs_out

def _superpose_tensor_block(unit_tensors, load_vectors, node_indices):
    """
    Schnelle Tensor-Superposition per BLAS-Matrixmultiplikation.
    Gibt ein Array mit Shape (n_sub, n_time, 6) zurueck.
    """
    # unit_stack: (n_loads, n_sub, 6) -> transponiert zu (n_sub, 6, n_loads)
    u_sub = np.stack([u[node_indices] for u in unit_tensors], axis=0)
    u_2d = np.transpose(u_sub, (1, 2, 0)).reshape(-1, len(unit_tensors))

    # load_mat: (n_loads, n_time)
    l_mat = np.vstack(load_vectors)

    # Einziger BLAS-Aufruf (sgemm): (n_sub * 6, n_loads) @ (n_loads, n_time)
    res = u_2d @ l_mat
    n_sub = len(node_indices)
    n_time = l_mat.shape[1]
    return np.transpose(res.reshape(n_sub, 6, n_time), (0, 2, 1))


def compute_chunk_stress_history(unit_tensors, load_vectors, node_slice, hypothesis, return_mises=False, interp_cfg=None):
    node_indices = np.arange(node_slice.start, node_slice.stop)
    blk = _evaluate_tensor_block(interp_cfg, unit_tensors, load_vectors, node_indices)

    sxx, syy, szz = blk[:, :, 0], blk[:, :, 1], blk[:, :, 2]
    sxy, syz, sxz = blk[:, :, 3], blk[:, :, 4], blk[:, :, 5]

    mises = np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (sxy ** 2 + syz ** 2 + sxz ** 2)
    )

    if hypothesis == "signed_mises_trace":
        signed = np.where((sxx + syy + szz) >= 0.0, mises, -mises)
        return (signed, mises, mises) if return_mises else (signed, mises)

    q = (sxx + syy + szz) / 3.0
    a11, a22, a33 = sxx - q, syy - q, szz - q
    p2 = a11 * a11 + a22 * a22 + a33 * a33 + 2.0 * (sxy * sxy + syz * syz + sxz * sxz)
    p = np.sqrt(p2 / 6.0)
    inv_p = np.divide(1.0, p, out=np.zeros_like(p), where=(p > 1e-12))
    b11, b22, b33 = a11 * inv_p, a22 * inv_p, a33 * inv_p
    b12, b23, b13 = sxy * inv_p, syz * inv_p, sxz * inv_p
    det_b = (
        b11 * (b22 * b33 - b23 * b23)
        - b12 * (b12 * b33 - b23 * b13)
        + b13 * (b12 * b23 - b22 * b13)
    )
    phi = np.arccos(np.clip(0.5 * det_b, -1.0, 1.0)) / 3.0
    s1 = q + 2.0 * p * np.cos(phi)
    s3 = q + 2.0 * p * np.cos(phi + (2.0 * np.pi / 3.0))
    abs_max_p = np.where(np.abs(s1) >= np.abs(s3), s1, s3)

    if hypothesis == "max_principal":
        abs_p = np.abs(abs_max_p)
        return (abs_max_p, abs_p, mises) if return_mises else (abs_max_p, abs_p)

    signed = np.where(abs_max_p >= 0.0, mises, -mises)
    return (signed, mises, mises) if return_mises else (signed, mises)

def _extract_true_surface_nodes(grid):
    """Ermittelt alle Oberflächenknoten (inkl. Seitenmittenknoten) blitzschnell über VTK."""
    tmp = grid.copy(deep=False)
    tmp.point_data["_orig_pid"] = np.arange(grid.n_points, dtype=np.int64)
    surf = tmp.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=1)
    if "_orig_pid" in surf.point_data:
        orig_ids = np.asarray(surf.point_data["_orig_pid"], dtype=int)
        valid_ids = orig_ids[(orig_ids >= 0) & (orig_ids < grid.n_points)]
        if len(valid_ids) > 0:
            return np.unique(valid_ids)
    return np.arange(grid.n_points, dtype=int)


from scipy.interpolate import PchipInterpolator, RegularGridInterpolator, LinearNDInterpolator


def _interpolate_1d_block(support_loads, support_tensors, query_load, node_indices, method="1d_linear"):
    x_grid = np.asarray(support_loads, dtype=np.float32)
    q = np.clip(np.asarray(query_load, dtype=np.float32), x_grid[0], x_grid[-1])
    t_sub = np.stack([t[node_indices] for t in support_tensors], axis=0)  # (n_steps, n_sub, 6)

    if method == "1d_pchip" and len(x_grid) >= 3:
        n_steps, n_sub, _ = t_sub.shape
        pchip = PchipInterpolator(x_grid, t_sub.reshape(n_steps, -1), axis=0, extrapolate=False)
        res = pchip(q).reshape(len(q), n_sub, 6)
        return np.transpose(res, (1, 0, 2)).astype(np.float32)

    idx_hi = np.clip(np.searchsorted(x_grid, q, side="right"), 1, len(x_grid) - 1)
    idx_lo = idx_hi - 1
    x_lo, x_hi = x_grid[idx_lo], x_grid[idx_hi]
    denom = np.where(np.abs(x_hi - x_lo) > 1e-12, x_hi - x_lo, 1.0)
    w_hi = ((q - x_lo) / denom).astype(np.float32)
    w_lo = 1.0 - w_hi

    res = t_sub[idx_lo] * w_lo[:, None, None] + t_sub[idx_hi] * w_hi[:, None, None]
    return np.transpose(res, (1, 0, 2))


def _interpolate_2d_block(points_2d, support_tensors, query_x, query_y, node_indices, is_regular=False):
    t_sub = np.stack([t[node_indices] for t in support_tensors], axis=0)
    n_steps, n_sub, _ = t_sub.shape
    t_flat = t_sub.reshape(n_steps, n_sub * 6)
    q_pts = np.column_stack([query_x, query_y])

    if is_regular:
        ux = np.unique(points_2d[:, 0])
        uy = np.unique(points_2d[:, 1])
        order = np.lexsort((points_2d[:, 1], points_2d[:, 0]))
        grid_vals = t_flat[order].reshape(len(ux), len(uy), n_sub * 6)
        interp = RegularGridInterpolator((ux, uy), grid_vals, method="linear", bounds_error=False, fill_value=None)
        res_flat = interp(q_pts)
    else:
        interp = LinearNDInterpolator(points_2d, t_flat, fill_value=0.0)
        res_flat = interp(q_pts)

    return np.transpose(res_flat.reshape(len(query_x), n_sub, 6), (1, 0, 2)).astype(np.float32)


def _evaluate_tensor_block(interp_cfg, unit_tensors, load_vectors, node_indices):
    mode = interp_cfg.get("mode", "linear_superpos") if interp_cfg else "linear_superpos"
    if mode == "linear_superpos":
        return _superpose_tensor_block(unit_tensors, load_vectors, node_indices)
    if mode in ("1d_linear", "1d_pchip"):
        return _interpolate_1d_block(interp_cfg["support_x"], unit_tensors, load_vectors[0], node_indices, method=mode)
    if mode in ("2d_bilinear", "2d_scattered"):
        return _interpolate_2d_block(
            interp_cfg["support_xy"], unit_tensors, load_vectors[0], load_vectors[1],
            node_indices, is_regular=(mode == "2d_bilinear")
        )
    return _superpose_tensor_block(unit_tensors, load_vectors, node_indices)

def _reduce_monotone_load_steps(load_vectors):
    """Entfernt Zeitschritte, in denen alle Lastkanaele gleichzeitig streng monoton verlaufen."""
    if not load_vectors or len(load_vectors[0]) <= 2:
        return load_vectors

    mat = np.vstack(load_vectors)  # Shape: (n_channels, n_time)
    diffs = np.diff(mat, axis=1)   # Shape: (n_channels, n_time - 1)

    same_sign = (diffs[:, :-1] * diffs[:, 1:]) > 0.0
    both_zero = (diffs[:, :-1] == 0.0) & (diffs[:, 1:] == 0.0)
    redundant = np.all(same_sign | both_zero, axis=0)

    keep = np.ones(mat.shape[1], dtype=bool)
    keep[1:-1] = ~redundant
    if np.all(keep):
        return load_vectors
    return [vec[keep] for vec in load_vectors]


class PyLifeFatigueGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        if getattr(sys, "frozen", False):
            base_dir = sys._MEIPASS
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))

        with open(os.path.join(base_dir, "translations.json"), "r", encoding="utf-8") as f:
            self.translations = json.load(f)

        self.lang = "de"
        self.resize(1380, 900)
        self.frd_path = None
        self.csv_path = None
        self.df_csv = None
        self.csv_repeats = {}
        self.csv_blocks = []
        self.step_meshes = {}
        self.base_mesh = None
        self.signed_mises_history = None

        self.analysis_done = False
        self.bg_color = "#1e1e1e"
        self.info_font_size = 10  # Standard-Schriftgröße für die Knotenanzeige

        self.fkm_factor = 1.0
        self.fkm_params = {"mat_type": 0, "rz": 1.0, "kv": 1.0, "ks": 1.0,"n_support": 1.0, "jd": 1.0, "auto_n": True}

        self.haigh_scatter = None
        self.haigh_data = None
        self.haigh_annot = None
        self.haigh_hover_marker = None
        self.haigh_pin_marker = None
        self.haigh_pinned_idx = None

        self.analysis_done = False
        self.bg_color = "#1e1e1e"
        self.info_font_size = 10  # Standard-Schriftgröße für die Knotenanzeige

        self._load_app_settings()
        self._setup_app_icon()

        self._init_ui()
        self.apply_language()

        if _HAS_NUMBA:
            _fast_rainflow_cycles(np.array([0.0, 1.0, -1.0, 2.0, 0.0], dtype=np.float64), True)
            _cp_eval_numba(
                np.zeros((4, 6), dtype=np.float64), _CP_NORMALS[:2], _CP_T1[:2], _CP_T2[:2],
                True, 0, 0.3, 500.0, 5.0, 9.0, 1e6, 150.0, 0, False, 355.0, 0
            )



    def tr_txt(self, key):
        return self.translations.get(self.lang, {}).get(key, key)

    def _init_ui(self):
        menubar = self.menuBar()
        self.menu_file = menubar.addMenu("")
        self.act_export_vtu = QAction(self)
        self.act_export_vtu.setEnabled(False)
        self.act_export_vtu.triggered.connect(self.export_vtu)
        self.menu_file.addAction(self.act_export_vtu)

        self.act_export_hotspots = QAction(self)
        self.act_export_hotspots.setEnabled(False)
        self.act_export_hotspots.triggered.connect(self.export_hotspots_csv)
        self.menu_file.addAction(self.act_export_hotspots)

        self.act_export_report = QAction(self)
        self.act_export_report.setEnabled(False)
        self.act_export_report.triggered.connect(self.export_bilingual_report)
        self.menu_file.addAction(self.act_export_report)

        self.act_export_matrix = QAction(self)
        self.act_export_matrix.setEnabled(False)
        self.act_export_matrix.triggered.connect(self.open_export_matrix_dialog)
        self.menu_file.addAction(self.act_export_matrix)

        self.act_save_results = QAction(self)
        self.act_save_results.setEnabled(False)
        self.act_save_results.triggered.connect(self.save_fatigue_results)
        self.menu_file.addAction(self.act_save_results)
        self.act_load_results = QAction(self)
        self.act_load_results.setEnabled(False)
        self.act_load_results.triggered.connect(self.load_fatigue_results)
        self.menu_file.addAction(self.act_load_results)

        self.act_compare_results = QAction(self)
        self.act_compare_results.setEnabled(False)
        self.act_compare_results.triggered.connect(self.compare_fatigue_results)
        self.menu_file.addAction(self.act_compare_results)

        self.menu_config = menubar.addMenu("")
        self.act_settings = QAction(self)
        self.act_settings.triggered.connect(self.open_settings_dialog)
        self.menu_config.addAction(self.act_settings)

        self.menu_help = menubar.addMenu("")
        self.act_about = QAction(self)
        self.act_about.triggered.connect(self.show_about_dialog)
        self.menu_help.addAction(self.act_about)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)

        self.proj_group = QGroupBox()
        proj_vbox = QVBoxLayout(self.proj_group)
        proj_btn_row = QHBoxLayout()
        self.btn_save_setup = QPushButton()
        self.btn_save_setup.clicked.connect(self.save_project_setup)
        self.btn_load_setup = QPushButton()
        self.btn_load_setup.clicked.connect(self.load_project_setup)
        proj_btn_row.addWidget(self.btn_save_setup)
        proj_btn_row.addWidget(self.btn_load_setup)
        proj_vbox.addLayout(proj_btn_row)
        control_layout.addWidget(self.proj_group)

        self.file_group = QGroupBox()
        file_layout = QVBoxLayout(self.file_group)
        self.btn_frd = QPushButton()
        self.btn_frd.clicked.connect(lambda: self.load_frd())
        self.lbl_frd = QLabel()
        self.lbl_frd.setWordWrap(True)

        self.btn_csv = QPushButton()
        self.btn_csv.clicked.connect(lambda: self.load_csv())

        self.btn_rem_csv = QPushButton("Block entfernen" if self.lang == "de" else "Remove Block")
        self.btn_rem_csv.clicked.connect(self._remove_selected_csv_block)

        csv_btn_row = QHBoxLayout()
        csv_btn_row.addWidget(self.btn_csv)
        csv_btn_row.addWidget(self.btn_rem_csv)

        self.lbl_csv = QLabel()
        self.lbl_csv.setWordWrap(True)

        self.table_csv_blocks = QTableWidget(0, 3)
        self.table_csv_blocks.setHorizontalHeaderLabels([
            "CSV-Datei / Block" if self.lang == "de" else "CSV File / Block",
            "Zeilen" if self.lang == "de" else "Rows",
            "Repeats"
        ])
        hdr_csv = self.table_csv_blocks.horizontalHeader()
        hdr_csv.setSectionResizeMode(QHeaderView.Interactive)
        hdr_csv.setStretchLastSection(True)
        self.table_csv_blocks.setColumnWidth(0, 210)
        self.table_csv_blocks.setColumnWidth(1, 65)

        self.table_csv_blocks.setMaximumHeight(110)
        self.table_csv_blocks.currentCellChanged.connect(self._on_csv_block_selected)

        file_layout.addWidget(self.btn_frd)
        file_layout.addWidget(self.lbl_frd)
        file_layout.addSpacing(4)
        file_layout.addLayout(csv_btn_row)
        file_layout.addWidget(self.lbl_csv)
        file_layout.addWidget(self.table_csv_blocks)
        control_layout.addWidget(self.file_group)


        self.map_group = QGroupBox()
        map_layout = QVBoxLayout(self.map_group)

        # 1. Interpolationsmodus wählen
        mode_row = QHBoxLayout()
        self.lbl_interp_mode = QLabel("Modus:" if self.lang == "de" else "Mode:")
        self.combo_interp_mode = QComboBox()
        self.combo_interp_mode.addItem("Linear (Superposition)", "linear_superpos")
        self.combo_interp_mode.addItem("1D-Interpolation (Stückweise linear)", "1d_linear")
        self.combo_interp_mode.addItem("1D-Interpolation (PCHIP-Spline)", "1d_pchip")
        self.combo_interp_mode.addItem("2D-Bilinear (Reguläres Gitter)", "2d_bilinear")
        self.combo_interp_mode.addItem("2D-Interpolation (Trianguliert)", "2d_scattered")
        self.combo_interp_mode.currentIndexChanged.connect(self._on_interp_mode_changed)
        mode_row.addWidget(self.lbl_interp_mode)
        mode_row.addWidget(self.combo_interp_mode, stretch=1)
        map_layout.addLayout(mode_row)

        # 2. Globale CSV-Kanalwahl & Repeats für 1D / 2D
        self.nl_channels_widget = QWidget()
        nl_layout = QFormLayout(self.nl_channels_widget)
        nl_layout.setContentsMargins(0, 2, 0, 2)

        self.combo_nl_ch1 = QComboBox()
        self.combo_nl_ch2 = QComboBox()
        self.lbl_nl_ch2 = QLabel("CSV-Kanal Y:")
        self.spin_nl_repeats = QDoubleSpinBox()
        self.spin_nl_repeats.setRange(0.001, 1e12)
        self.spin_nl_repeats.setDecimals(2)
        self.spin_nl_repeats.setValue(1.0)

        self.btn_fill_from_time = QPushButton("Stützwerte aus Step-Zeit (t)" if self.lang == "de" else "Fill from Step Time (t)")
        self.btn_fill_from_time.clicked.connect(self._fill_support_from_step_time)

        nl_layout.addRow("CSV-Kanal X:", self.combo_nl_ch1)
        nl_layout.addRow(self.lbl_nl_ch2, self.combo_nl_ch2)
        self.nl_channels_widget.setVisible(False)
        map_layout.addWidget(self.nl_channels_widget)

        # 3. Tabelle (5 Spalten: Step | CSV-Spalte | Repeats | Stützwert X | Stützwert Y)
        self.table_mapping = QTableWidget(0, 5)
        hdr_map = self.table_mapping.horizontalHeader()
        hdr_map.setSectionResizeMode(QHeaderView.Interactive)
        hdr_map.setStretchLastSection(True)
        self.table_mapping.setColumnWidth(0, 140)
        self.table_mapping.setColumnWidth(1, 140)
        self.table_mapping.setColumnWidth(3, 95)
        self.table_mapping.setColumnWidth(4, 95)

        self.table_mapping.setMinimumHeight(130)
        map_layout.addWidget(self.table_mapping)
        control_layout.addWidget(self.map_group)

        self.mat_group = QGroupBox()
        mat_layout = QVBoxLayout(self.mat_group)

        # Unsichtbare Zustandshalter für bestehende Berechnungs- & Plot-Funktionen
        self.spin_k1 = QDoubleSpinBox()
        self.spin_k1.setRange(1.0, 25.0)
        self.spin_k1.setValue(5.0)
        self.spin_k1.setDecimals(2)
        self.spin_k1.valueChanged.connect(self._on_slope_mode_changed)

        self.spin_nd = QDoubleSpinBox()
        self.spin_nd.setRange(1e4, 1e9)
        self.spin_nd.setValue(1e6)
        self.spin_nd.setDecimals(0)

        self.spin_sd = QDoubleSpinBox()
        self.spin_sd.setRange(1.0, 2000.0)
        self.spin_sd.setValue(150.0)

        self.combo_slope_mode = QComboBox()
        self.combo_slope_mode.currentIndexChanged.connect(self._on_slope_mode_changed)

        self.spin_k2 = QDoubleSpinBox()
        self.spin_k2.setRange(1.0, 50.0)
        self.spin_k2.setValue(9.0)
        self.spin_k2.setDecimals(2)

        self.combo_ms_method = QComboBox()
        self.combo_ms_method.currentIndexChanged.connect(self._on_ms_method_changed)

        self.spin_m_fkm = QDoubleSpinBox()
        self.spin_m_fkm.setRange(0.0, 1.0)
        self.spin_m_fkm.setValue(0.30)
        self.spin_m_fkm.setDecimals(2)

        self.spin_rm = QDoubleSpinBox()
        self.spin_rm.setRange(100.0, 3000.0)
        self.spin_rm.setValue(500.0)

        self.spin_rp02 = QDoubleSpinBox()
        self.spin_rp02.setRange(50.0, 3000.0)
        self.spin_rp02.setValue(355.0)

        self.spin_jp = QDoubleSpinBox()
        self.spin_jp.setRange(1.0, 5.0)
        self.spin_jp.setDecimals(2)
        self.spin_jp.setValue(1.50)

        # Dummy-Labels für apply_language()-Kompatibilität
        self.lbl_k1 = QLabel()
        self.lbl_nd = QLabel()
        self.lbl_sd = QLabel()
        self.lbl_slope_mode = QLabel()
        self.lbl_k2 = QLabel()
        self.lbl_ms_method = QLabel()
        self.lbl_m_fkm = QLabel()
        self.lbl_rm = QLabel()
        self.lbl_rp02 = QLabel()
        self.lbl_jp = QLabel()

        self.chk_close_res = QCheckBox()
        self.chk_close_res.setChecked(True)

        self.chk_surface_only = QCheckBox()
        self.chk_surface_only.setChecked(True)

        # 1. Zeile: Spannungshypothese
        hyp_row = QHBoxLayout()
        self.lbl_stress_hyp = QLabel()
        self.combo_stress_hyp = QComboBox()
        hyp_row.addWidget(self.lbl_stress_hyp)
        hyp_row.addWidget(self.combo_stress_hyp, stretch=1)
        mat_layout.addLayout(hyp_row)

        # 2. Zeile: Dynamisch wachsende und schrumpfende Bauteil-Tabelle (stretch=1!)
        self.parts_data = []
        self.table_parts = QTableWidget(0, 3)
        self.table_parts.setHorizontalHeaderLabels([
            "Bauteil (Aktiv)" if self.lang == "de" else "Part (Active)",
            "Norm / Werkstoff" if self.lang == "de" else "Code / Material",
            "S_D,zul"
        ])
        hdr_parts = self.table_parts.horizontalHeader()
        hdr_parts.setSectionResizeMode(QHeaderView.Interactive)
        hdr_parts.setStretchLastSection(True)
        self.table_parts.setColumnWidth(0, 130)
        self.table_parts.setColumnWidth(1, 175)
        self.table_parts.setMinimumHeight(60)
        self.table_parts.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.table_parts.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_parts.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table_parts.currentCellChanged.connect(self._on_part_selected)
        self.table_parts.itemChanged.connect(self._on_part_check_changed)

        mat_layout.addWidget(self.table_parts, stretch=1)

        # 3. Zeile: Norm-Buttons (FKM, DNV, SW-Naht)
        norm_btn_layout = QHBoxLayout()
        self.btn_fkm_dlg = QPushButton("FKM")
        self.btn_fkm_dlg.clicked.connect(self.open_fkm_dialog)
        self.btn_dnv_dlg = QPushButton("DNV")
        self.btn_dnv_dlg.clicked.connect(self.open_dnv_dialog)
        self.btn_weld_hs = QPushButton("SW-Naht" if self.lang == "de" else "Weld")
        self.btn_weld_hs.setStyleSheet("padding: 4px 8px;")
        self.btn_weld_hs.clicked.connect(self.open_weld_hotspot_dialog)

        norm_btn_layout.addWidget(self.btn_fkm_dlg)
        norm_btn_layout.addWidget(self.btn_dnv_dlg)
        norm_btn_layout.addWidget(self.btn_weld_hs)
        mat_layout.addLayout(norm_btn_layout)

        # 4. Zeile: Info-Text & Checkboxen
        self.lbl_norm_info = QLabel()
        self.lbl_norm_info.setStyleSheet(
            "color: #2e7d32; font-weight: bold; font-size: 8.5pt; padding: 3px 0px;"
        )
        self.lbl_norm_info.setWordWrap(True)
        mat_layout.addWidget(self.lbl_norm_info)

        self.chk_auto_neuber = QCheckBox(
            "Auto-Neuber Kerbdehnung (bei σ > Rp0,2)" if self.lang == "de"
            else "Auto-Neuber notch strain (if σ > Rp0.2)"
        )
        self.chk_auto_neuber.setChecked(True)

        mat_layout.addWidget(self.chk_close_res)
        mat_layout.addWidget(self.chk_surface_only)
        mat_layout.addWidget(self.chk_auto_neuber)
        control_layout.addWidget(self.mat_group, stretch=1)

        self._active_norm_code = "FKM"
        self._set_active_norm_button("FKM")
        self._update_material_summary_line()

        control_panel.setFixedWidth(430)
        main_layout.addWidget(control_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()

        tab_3d = QWidget()
        tab_3d_layout = QVBoxLayout(tab_3d)
        toolbar_3d = QHBoxLayout()
        self.lbl_3d_field = QLabel()
        toolbar_3d.addWidget(self.lbl_3d_field)
        self.combo_field = QComboBox()
        self.combo_field.setMinimumWidth(230)
        self.combo_field.currentTextChanged.connect(self.update_3d_view)
        toolbar_3d.addWidget(self.combo_field)

        toolbar_3d.addSpacing(12)
        self.lbl_bg = QLabel()
        toolbar_3d.addWidget(self.lbl_bg)
        self.combo_bg = QComboBox()
        self.combo_bg.currentIndexChanged.connect(self._on_bg_changed)
        toolbar_3d.addWidget(self.combo_bg)

        toolbar_3d.addSpacing(12)
        self.lbl_cmap = QLabel("Farbskala:")
        toolbar_3d.addWidget(self.lbl_cmap)
        self.combo_cmap = QComboBox()
        self.combo_cmap.addItems(["turbo", "jet", "viridis", "plasma", "inferno", "coolwarm"])
        self.combo_cmap.currentTextChanged.connect(lambda _: self.update_3d_view(self.combo_field.currentText()))
        toolbar_3d.addWidget(self.combo_cmap)
        toolbar_3d.addSpacing(12)
        self.lbl_edges = QLabel()
        toolbar_3d.addWidget(self.lbl_edges)
        self.combo_edges = QComboBox()
        self.combo_edges.currentIndexChanged.connect(
            lambda _: self.update_3d_view(self.combo_field.currentText(), keep_camera=True)
        )
        toolbar_3d.addWidget(self.combo_edges)

        toolbar_3d.addSpacing(12)
        self.lbl_pick_mode = QLabel()
        toolbar_3d.addWidget(self.lbl_pick_mode)
        self.combo_pick_mode = QComboBox()
        self.combo_pick_mode.currentIndexChanged.connect(self._on_pick_mode_changed)
        toolbar_3d.addWidget(self.combo_pick_mode)

        toolbar_3d.addSpacing(12)
        self.lbl_thresh = QLabel()
        toolbar_3d.addWidget(self.lbl_thresh)
        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(0, 99)
        self.slider_thresh.setValue(0)
        self.slider_thresh.setFixedWidth(100)
        self.slider_thresh.valueChanged.connect(self._on_thresh_changed)
        toolbar_3d.addWidget(self.slider_thresh)
        self.lbl_thresh_val = QLabel("0%")
        self.lbl_thresh_val.setFixedWidth(32)
        toolbar_3d.addWidget(self.lbl_thresh_val)

        toolbar_3d.addStretch()
        tab_3d_layout.addLayout(toolbar_3d)

        self.plotter = QtInteractor(self)
        self.plotter.set_background(self.bg_color)
        self.plotter.add_axes(color=get_contrast_text_color(self.bg_color))

        self._vtk_picker = vtk.vtkPointPicker()
        self._vtk_picker.SetTolerance(0.025)
        self._cell_picker = vtk.vtkCellPicker()
        self._cell_picker.SetTolerance(0.005)
        self._last_hover_node = -1
        self.plotter.iren.add_observer("MouseMoveEvent", self._on_3d_mouse_move)
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_3d_left_click)

        tab_3d_layout.addWidget(self.plotter.interactor)
        self.tabs.addTab(tab_3d, "")

        tab_haigh = QWidget()
        tab_haigh_layout = QVBoxLayout(tab_haigh)

        toolbar_haigh = QHBoxLayout()
        self.lbl_haigh_node = QLabel()
        toolbar_haigh.addWidget(self.lbl_haigh_node)
        self.spin_haigh_node = QSpinBox()
        self.spin_haigh_node.setRange(0, 0)
        self.spin_haigh_node.valueChanged.connect(self.update_haigh_plot)
        toolbar_haigh.addWidget(self.spin_haigh_node)

        self.spin_k1.valueChanged.connect(self.update_woehler_plot)
        self.spin_k2.valueChanged.connect(self.update_woehler_plot)
        self.spin_nd.valueChanged.connect(self.update_woehler_plot)
        self.spin_sd.valueChanged.connect(self.update_woehler_plot)
        self.combo_slope_mode.currentIndexChanged.connect(self.update_woehler_plot)
        self.spin_haigh_node.valueChanged.connect(self.update_woehler_plot)

        self.btn_haigh_hotspot = QPushButton()
        self.btn_haigh_hotspot.clicked.connect(self.jump_to_hotspot_haigh)
        toolbar_haigh.addWidget(self.btn_haigh_hotspot)
        toolbar_haigh.addStretch()
        tab_haigh_layout.addLayout(toolbar_haigh)

        self.haigh_fig = Figure(figsize=(7, 5), dpi=100)
        self.haigh_canvas = FigureCanvas(self.haigh_fig)
        self.haigh_toolbar = NavigationToolbar(self.haigh_canvas, self)
        tab_haigh_layout.addWidget(self.haigh_toolbar)
        tab_haigh_layout.addWidget(self.haigh_canvas)

        self.haigh_canvas.mpl_connect("motion_notify_event", self._on_haigh_hover)
        self.haigh_canvas.mpl_connect("button_press_event", self._on_haigh_click)

        self.tabs.addTab(tab_haigh, "")

        tab_woehler = QWidget()
        tab_woehler_layout = QVBoxLayout(tab_woehler)

        self.woehler_fig = Figure(figsize=(7, 5), dpi=100)
        self.woehler_canvas = FigureCanvas(self.woehler_fig)
        self.woehler_toolbar = NavigationToolbar(self.woehler_canvas, self)
        tab_woehler_layout.addWidget(self.woehler_toolbar)
        tab_woehler_layout.addWidget(self.woehler_canvas)

        self.tabs.addTab(tab_woehler, "")

        tab_loads = QWidget()
        tab_loads_layout = QVBoxLayout(tab_loads)

        self.loads_fig = Figure(figsize=(7, 5), dpi=100)
        self.loads_canvas = FigureCanvas(self.loads_fig)
        self.loads_toolbar = NavigationToolbar(self.loads_canvas, self)
        tab_loads_layout.addWidget(self.loads_toolbar)
        tab_loads_layout.addWidget(self.loads_canvas)
        tab_rfm = QWidget()
        tab_rfm_layout = QVBoxLayout(tab_rfm)

        toolbar_rfm = QHBoxLayout()
        self.lbl_rfm_mode = QLabel()
        toolbar_rfm.addWidget(self.lbl_rfm_mode)
        self.combo_rfm_mode = QComboBox()
        self.combo_rfm_mode.currentIndexChanged.connect(self.update_rfm_plot)
        toolbar_rfm.addWidget(self.combo_rfm_mode)

        toolbar_rfm.addSpacing(12)
        self.lbl_rfm_bins = QLabel()
        toolbar_rfm.addWidget(self.lbl_rfm_bins)
        self.spin_rfm_bins = QSpinBox()
        self.spin_rfm_bins.setRange(5, 64)
        self.spin_rfm_bins.setValue(16)
        self.spin_rfm_bins.valueChanged.connect(self.update_rfm_plot)
        toolbar_rfm.addWidget(self.spin_rfm_bins)
        toolbar_rfm.addStretch()
        tab_rfm_layout.addLayout(toolbar_rfm)

        self.rfm_fig = Figure(figsize=(7, 5), dpi=100)
        self.rfm_canvas = FigureCanvas(self.rfm_fig)
        self.rfm_toolbar = NavigationToolbar(self.rfm_canvas, self)
        tab_rfm_layout.addWidget(self.rfm_toolbar)
        tab_rfm_layout.addWidget(self.rfm_canvas)

        self.tabs.addTab(tab_loads, "")
        self.tabs.addTab(tab_rfm, "")

        tab_dmg_time = QWidget()
        tab_dmg_time_layout = QVBoxLayout(tab_dmg_time)

        self.dmg_time_fig = Figure(figsize=(7, 5), dpi=100)
        self.dmg_time_canvas = FigureCanvas(self.dmg_time_fig)
        self.dmg_time_toolbar = NavigationToolbar(self.dmg_time_canvas, self)
        tab_dmg_time_layout.addWidget(self.dmg_time_toolbar)
        tab_dmg_time_layout.addWidget(self.dmg_time_canvas)

        self.tabs.addTab(tab_dmg_time, "")

        right_layout.addWidget(self.tabs, stretch=1)

        bottom_bar = QGroupBox()
        bottom_layout = QHBoxLayout(bottom_bar)

        self.btn_calc = QPushButton()
        self.btn_calc.setStyleSheet("font-weight: bold; padding: 10px 18px; background-color: #1f4e78; color: white;")
        self.btn_calc.clicked.connect(self.run_fatigue_analysis)
        bottom_layout.addWidget(self.btn_calc)

        self.btn_cancel = QPushButton()
        self.btn_cancel.setStyleSheet("font-weight: bold; padding: 10px 14px; background-color: #8b2635; color: white;")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_fatigue_analysis)
        bottom_layout.addWidget(self.btn_cancel)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFixedWidth(160)
        bottom_layout.addWidget(self.progress)

        self.lbl_result = QLabel()
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setStyleSheet("padding-left: 8px; font-weight: bold;")
        bottom_layout.addWidget(self.lbl_result, stretch=1)

        right_layout.addWidget(bottom_bar)
        main_layout.addWidget(right_panel, stretch=1)

        popout_title_style = """
            QGroupBox {
                margin-top: 14px;
                padding-top: 6px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 8px;
                padding: 2px 8px;
                border: 2px solid #2e7d32;
                border-radius: 4px;
                font-weight: bold;
            }
            QGroupBox::title:hover {
                background-color: rgba(46, 125, 50, 0.15);
            }
        """

        for grp in (self.file_group, self.map_group, self.mat_group):
            grp.setStyleSheet(popout_title_style)
            grp.setCursor(Qt.PointingHandCursor)
            grp.setToolTip(
                "Doppelklick zum Vergrößern" if self.lang == "de"
                else "Double-click to expand"
            )
            grp.installEventFilter(self)

    def _popout_group_box(self, group_box):
        """Öffnet den Inhalt einer QGroupBox temporär in einem großen Pop-up-Dialog."""
        orig_layout = group_box.layout()
        if orig_layout is None:
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(group_box.title())
        dlg.resize(760, 620)

        dlg_layout = QVBoxLayout(dlg)
        entries = []
        saved_max_h = {}

        while orig_layout.count():
            item = orig_layout.takeAt(0)
            w = item.widget()
            l = item.layout()
            if w is not None:
                entries.append(("widget", w))
                if isinstance(w, QTableWidget):
                    saved_max_h[w] = w.maximumHeight()
                    w.setMaximumHeight(16777215)
                    dlg_layout.addWidget(w, stretch=1)
                else:
                    dlg_layout.addWidget(w)
            elif l is not None:
                entries.append(("layout", l))
                l.setParent(None)
                dlg_layout.addLayout(l)

        btn_box = QDialogButtonBox(QDialogButtonBox.Close)
        btn_box.rejected.connect(dlg.accept)
        dlg_layout.addWidget(btn_box)

        self._in_popout_dialog = True
        dlg.exec()
        self._in_popout_dialog = False

        # Alle Elemente sauber vom Dialog lösen, BEVOR dlg zerstört wird!
        dlg_layout.removeWidget(btn_box)
        btn_box.deleteLater()

        for kind, obj in entries:
            if kind == "widget":
                dlg_layout.removeWidget(obj)
                if obj in saved_max_h:
                    obj.setMaximumHeight(saved_max_h[obj])
                if obj is getattr(self, "table_parts", None):
                    orig_layout.addWidget(obj, stretch=1)
                else:
                    orig_layout.addWidget(obj)
            elif kind == "layout":
                dlg_layout.removeItem(obj)
                obj.setParent(None)
                orig_layout.addLayout(obj)

        if group_box is getattr(self, "mat_group", None):
            self.update_3d_view(self.combo_field.currentText(), keep_camera=True)

    def eventFilter(self, obj, event):
        if event.type() == event.Type.MouseButtonDblClick and event.button() == Qt.LeftButton:
            if obj in (getattr(self, "file_group", None),
                       getattr(self, "map_group", None),
                       getattr(self, "mat_group", None)):
                self._popout_group_box(obj)
                return True
        return super().eventFilter(obj, event)


    def _setup_app_icon(self):
        base_dir = sys._MEIPASS if getattr(sys, "frozen", False) else os.path.dirname(os.path.abspath(__file__))
        icon_file = None
        for fname in ("icon.png", "icon.svg", "icon.ico"):
            cand = os.path.join(base_dir, fname)
            if os.path.exists(cand):
                icon_file = cand
                break

        if icon_file is None:
            from PySide6.QtGui import QPixmap, QPen
            pix = QPixmap(64, 64)
            pix.fill(Qt.transparent)
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(QColor("#1f4e78"))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(2, 2, 60, 60, 12, 12)

            pen = QPen(QColor("#ffffff"), 4.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(14, 18, 34, 38)
            painter.drawLine(34, 38, 50, 44)
            painter.end()

            icon_file = os.path.join(base_dir, "app_icon.png")
            try:
                pix.save(icon_file, "PNG")
            except Exception:
                pass
            icon = QIcon(pix)
        else:
            icon = QIcon(icon_file)

        self.setWindowIcon(icon)
        QApplication.setWindowIcon(icon)

        # Unter Linux (Wayland/KDE/GNOME) .desktop-Datei für die Taskleiste registrieren
        if sys.platform.startswith("linux") and os.path.exists(icon_file):
            try:
                apps_dir = os.path.expanduser("~/.local/share/applications")
                os.makedirs(apps_dir, exist_ok=True)
                desktop_path = os.path.join(apps_dir, f"{APP_NAME}.desktop")
                script_abs = os.path.abspath(__file__)
                py_exec = sys.executable
                content = (
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    f"Name={APP_NAME}\n"
                    f"Exec={py_exec} {script_abs}\n"
                    f"Icon={icon_file}\n"
                    "Terminal=false\n"
                    "Categories=Science;Engineering;\n"
                )
                with open(desktop_path, "w", encoding="utf-8") as f:
                    f.write(content)
            except Exception:
                pass


    def _create_hotspot_path_widgets(self):
        if not hasattr(self, "_hs_state"):
            self._hs_state = {"n0": 0, "ndir": 0, "rule": 0, "t": 12.0}
        if getattr(self, "_last_hover_node", -1) >= 0:
            self._hs_state["n0"] = self._last_hover_node

        spin_n0 = QSpinBox()
        spin_n0.setRange(0, self.base_mesh.n_points - 1)
        spin_n0.setValue(min(self._hs_state["n0"], self.base_mesh.n_points - 1))

        spin_ndir = QSpinBox()
        spin_ndir.setRange(0, self.base_mesh.n_points - 1)
        spin_ndir.setValue(min(self._hs_state["ndir"], self.base_mesh.n_points - 1))

        btn_pick_n0 = QPushButton("3D-Pick")
        btn_pick_ndir = QPushButton("3D-Pick")

        def _activate_pick(target_spin, active_btn, other_btn):
            active_btn.setText("Klick im 3D..." if self.lang == "de" else "Click in 3D...")
            active_btn.setStyleSheet("background-color: #d32f2f; color: white; font-weight: bold;")
            other_btn.setText("3D-Pick")
            other_btn.setStyleSheet("")

            def _on_picked(nid):
                target_spin.setValue(nid)
                active_btn.setText("3D-Pick")
                active_btn.setStyleSheet("")

            self._hs_pick_callback = _on_picked

        btn_pick_n0.clicked.connect(lambda: _activate_pick(spin_n0, btn_pick_n0, btn_pick_ndir))
        btn_pick_ndir.clicked.connect(lambda: _activate_pick(spin_ndir, btn_pick_ndir, btn_pick_n0))

        row_n0 = QWidget()
        l_n0 = QHBoxLayout(row_n0)
        l_n0.setContentsMargins(0, 0, 0, 0)
        l_n0.addWidget(spin_n0, stretch=1)
        l_n0.addWidget(btn_pick_n0)

        row_ndir = QWidget()
        l_ndir = QHBoxLayout(row_ndir)
        l_ndir.setContentsMargins(0, 0, 0, 0)
        l_ndir.addWidget(spin_ndir, stretch=1)
        l_ndir.addWidget(btn_pick_ndir)

        combo_rule = QComboBox()
        combo_rule.addItems([
            "Typ A: 0,5·t & 1,5·t (Standard-Netz, linear)" if self.lang == "de" else "Type A: 0.5·t & 1.5·t (Standard mesh, linear)",
            "Typ A: 0,4·t & 1,0·t (Feines Netz, linear)" if self.lang == "de" else "Type A: 0.4·t & 1.0·t (Fine mesh, linear)",
            "Typ B: 4 mm, 8 mm, 12 mm (Plattenkante, quadratisch)" if self.lang == "de" else "Type B: 4 mm, 8 mm, 12 mm (Plate edge, quadratic)"
        ])

        combo_rule.setCurrentIndex(self._hs_state["rule"])

        spin_t = QDoubleSpinBox()
        spin_t.setRange(1.0, 500.0)
        spin_t.setValue(self._hs_state["t"])
        spin_t.setSuffix(" mm")

        def _get_geom():
            self._hs_state.update({
                "n0": spin_n0.value(),
                "ndir": spin_ndir.value(),
                "rule": combo_rule.currentIndex(),
                "t": spin_t.value()
            })
            p0 = np.asarray(self.base_mesh.points[spin_n0.value()], dtype=float)
            p1 = np.asarray(self.base_mesh.points[spin_ndir.value()], dtype=float)
            vec = p1 - p0
            dist_total = np.linalg.norm(vec)
            if dist_total < 1e-6:
                return None
            u_dir = vec / dist_total
            rule_idx = combo_rule.currentIndex()
            t_val = spin_t.value()
            if rule_idx == 0:
                x_eval = np.array([0.5 * t_val, 1.5 * t_val])
                weights = np.array([1.5, -0.5])
            elif rule_idx == 1:
                x_eval = np.array([0.4 * t_val, 1.0 * t_val])
                weights = np.array([5.0 / 3.0, -2.0 / 3.0])
            else:
                x_eval = np.array([4.0, 8.0, 12.0])
                weights = np.array([3.0, -3.0, 1.0])
            pts_eval = p0[None, :] + x_eval[:, None] * u_dir[None, :]
            return p0, u_dir, dist_total, x_eval, weights, pts_eval

        return spin_n0, spin_ndir, row_n0, row_ndir, combo_rule, spin_t, _get_geom

    def _update_principal_vectors_3d(self, show_vectors=True, scale_mm=15.0):
        self.plotter.remove_actor("hs_principal_vecs", render=False)
        if not show_vectors or self.base_mesh is None or not self.step_meshes:
            self.plotter.render()
            return

        # Step mit maximaler Vergleichsspannung wählen (oder aktiven Step)
        cur_txt = self.combo_field.currentText()
        step_key = None
        if cur_txt.startswith("Step_"):
            idx = int(cur_txt.split("_")[1]) - 1
            keys = list(self.step_meshes.keys())
            if 0 <= idx < len(keys):
                step_key = keys[idx]
        if step_key is None:
            step_key = max(
                self.step_meshes.keys(),
                key=lambda k: float(np.max(self.step_meshes[k].point_data["S_Mises"]))
            )

        mesh_s = self.step_meshes[step_key]
        tensor = np.asarray(mesh_s.point_data["S"], dtype=np.float64)
        surf_ids = getattr(self, "surface_node_ids", np.arange(self.base_mesh.n_points))

        # Nur relevante Oberflächenknoten (> 15 % der Maximalspannung) darstellen
        mises = np.asarray(mesh_s.point_data["S_Mises"], dtype=np.float64)[surf_ids]
        m_max = float(np.max(mises))
        if m_max <= 1e-6:
            self.plotter.render()
            return

        keep = mises >= (0.15 * m_max)
        sel_ids = surf_ids[keep]
        t_sel = tensor[sel_ids]

        # Symmetrische 3x3-Tensoren aufbauen & Eigenvektoren berechnen
        mat = np.zeros((len(t_sel), 3, 3), dtype=np.float64)
        mat[:, 0, 0] = t_sel[:, 0]
        mat[:, 1, 1] = t_sel[:, 1]
        mat[:, 2, 2] = t_sel[:, 2]
        mat[:, 0, 1] = mat[:, 1, 0] = t_sel[:, 3]
        mat[:, 1, 2] = mat[:, 2, 1] = t_sel[:, 4]
        mat[:, 0, 2] = mat[:, 2, 0] = t_sel[:, 5]

        eigvals, eigvecs = np.linalg.eigh(mat)
        # Größte betragsmäßige Hauptspannung (s1 oder s3) und zugehöriger Richtungsvektor
        use_s1 = np.abs(eigvals[:, 2]) >= np.abs(eigvals[:, 0])
        dom_val = np.where(use_s1, eigvals[:, 2], eigvals[:, 0])
        dom_vec = np.where(use_s1[:, None], eigvecs[:, :, 2], eigvecs[:, :, 0])

        # Doppelpfeile (+v und -v) an den Knoten für Zug (rot) und Druck (blau)
        pts = self.base_mesh.points[sel_ids]
        mag = np.abs(dom_val) / m_max
        vecs_pos = dom_vec * (mag[:, None] * scale_mm)
        vecs_neg = -vecs_pos

        all_pts = np.vstack([pts, pts])
        all_vecs = np.vstack([vecs_pos, vecs_neg])
        # Vorzeichen als Skalar für Farbe (+1 = Zug/Rot, -1 = Druck/Blau)
        signs = np.concatenate([np.sign(dom_val), np.sign(dom_val)])

        cloud = pv.PolyData(all_pts)
        cloud["vec"] = all_vecs
        cloud["sign"] = signs
        arrows = cloud.glyph(orient="vec", scale=False, factor=1.0)

        self.plotter.add_mesh(
            arrows,
            scalars="sign",
            cmap=["#1976d2", "#d32f2f"],
            clim=[-1.0, 1.0],
            show_scalar_bar=False,
            name="hs_principal_vecs",
            reset_camera=False,
            pickable=False
        )
        self.plotter.render()

    def open_weld_hotspot_dialog(self):
        if self.base_mesh is None:
            QMessageBox.warning(
                self,
                "Hinweis" if self.lang == "de" else "Notice",
                "Bitte zuerst eine .frd-Datei laden." if self.lang == "de" else "Please load an .frd file first."
            )
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(
            "Schweißnaht-Auswertung (Hot-Spot-Pfad & Lebensdauer)" if self.lang == "de"
            else "Weld Evaluation (Hot-Spot Path & Fatigue Life)"
        )
        dlg.setMinimumWidth(580)
        layout = QVBoxLayout(dlg)

        # --- OBERER BEREICH: Pfad-Definition & Spannungskurve ---
        grp_path = QGroupBox(
            "1. Hot-Spot-Pfad & Extrapolation" if self.lang == "de"
            else "1. Hot-Spot Path & Extrapolation"
        )
        path_vbox = QVBoxLayout(grp_path)
        form = QFormLayout()

        combo_field = QComboBox()
        avail_fields = [
            k for k in self.base_mesh.point_data.keys()
            if not k.startswith("_") and self.base_mesh.point_data[k].ndim == 1
        ]
        combo_field.addItems(avail_fields)
        if self.combo_field.currentText() in avail_fields:
            combo_field.setCurrentText(self.combo_field.currentText())

        spin_n0, spin_ndir, row_n0, row_ndir, combo_rule, spin_t, _get_geom = self._create_hotspot_path_widgets()
        form.addRow("Auswertefeld (Vorschau):" if self.lang == "de" else "Preview Field:", combo_field)
        form.addRow("Knoten Nahtübergang (x=0):" if self.lang == "de" else "Weld Toe Node (x=0):", row_n0)
        form.addRow("Richtungsknoten (senkrecht):" if self.lang == "de" else "Direction Node (normal):", row_ndir)
        form.addRow("Extrapolationsregel:" if self.lang == "de" else "Extrapolation Rule:", combo_rule)
        form.addRow("Blechdicke t:" if self.lang == "de" else "Plate Thickness t:", spin_t)
        chk_vecs = QCheckBox(
            "Hauptspannungsvektoren im 3D anzeigen (Rot=Zug, Blau=Druck)" if self.lang == "de"
            else "Show principal stress vectors in 3D (Red=Tension, Blue=Compression)"
        )
        chk_vecs.setChecked(True)
        form.addRow("", chk_vecs)

        path_vbox.addLayout(form)

        fig = Figure(figsize=(5.4, 2.8), dpi=100)
        canvas = FigureCanvas(fig)
        path_vbox.addWidget(canvas)

        lbl_res = QLabel()
        lbl_res.setStyleSheet("font-weight: bold; font-size: 9.5pt; color: #1f4e78;")
        lbl_res.setWordWrap(True)
        path_vbox.addWidget(lbl_res)
        layout.addWidget(grp_path)

        # --- UNTERER BEREICH: Lebensdauerberechnung (Zeitreihe) ---
        grp_life = QGroupBox(
            "2. Hot-Spot-Lebensdauerberechnung (Zeitreihe)" if self.lang == "de"
            else "2. Hot-Spot Fatigue Life (Time Series)"
        )
        life_vbox = QVBoxLayout(grp_life)

        lbl_fatigue_res = QLabel()
        lbl_fatigue_res.setStyleSheet(
            "background-color: #f4f7fa; color: #111111; border-left: 4px solid #2e7d32; "
            "padding: 8px; font-weight: bold;"
        )
        lbl_fatigue_res.setWordWrap(True)
        lbl_fatigue_res.setVisible(False)

        btn_calc_path = QPushButton(
            "Hot-Spot-Lebensdauer berechnen" if self.lang == "de" else "Calculate Hot-Spot Fatigue Life"
        )
        btn_calc_path.setStyleSheet("font-weight: bold; padding: 8px 14px; background-color: #1f4e78; color: white;")
        btn_calc_path.setEnabled(bool(self.csv_blocks))
        if not self.csv_blocks:
            btn_calc_path.setToolTip(
                "Bitte zuerst eine CSV-Lastzeitreihe laden." if self.lang == "de"
                else "Please load a CSV load time series first."
            )

        life_vbox.addWidget(btn_calc_path)
        life_vbox.addWidget(lbl_fatigue_res)
        layout.addWidget(grp_life)

        def _evaluate_path():
            spin_t.setEnabled(combo_rule.currentIndex() in (0, 1))
            geom = _get_geom()
            if geom is None:
                lbl_res.setText(
                    "Fehler: Start- und Richtungsknoten sind identisch!" if self.lang == "de"
                    else "Error: Start and direction nodes are identical!"
                )
                return
            p0, u_dir, dist_total, x_eval, weights, pts_eval = geom
            field = combo_field.currentText()

            x_dense = np.linspace(0.0, max(x_eval[-1] * 1.2, dist_total), 60)
            pts_dense = p0[None, :] + x_dense[:, None] * u_dir[None, :]

            tmp_mesh = pv.UnstructuredGrid(self.base_mesh.cells, self.base_mesh.celltypes, self.base_mesh.points)
            tmp_mesh.point_data[field] = np.asarray(self.base_mesh.point_data[field], dtype=float)

            sampled_eval = pv.PolyData(pts_eval).sample(tmp_mesh)
            s_eval = np.asarray(sampled_eval.point_data[field], dtype=float)
            v_eval = np.asarray(sampled_eval.point_data.get("vtkValidPointMask", np.ones(len(pts_eval))), dtype=int) > 0
            for i in range(len(pts_eval)):
                if not v_eval[i]:
                    s_eval[i] = float(tmp_mesh.point_data[field][self.base_mesh.find_closest_point(pts_eval[i])])

            sampled_dense = pv.PolyData(pts_dense).sample(tmp_mesh)
            s_dense = np.asarray(sampled_dense.point_data[field], dtype=float)
            v_dense = np.asarray(sampled_dense.point_data.get("vtkValidPointMask", np.ones(len(pts_dense))), dtype=int) > 0
            for i in range(len(pts_dense)):
                if not v_dense[i]:
                    s_dense[i] = float(tmp_mesh.point_data[field][self.base_mesh.find_closest_point(pts_dense[i])])

            sig_hs = float(np.dot(weights, s_eval))
            sig_fem_toe = float(s_dense[0])
            scf_notch = sig_fem_toe / max(abs(sig_hs), 1e-6)
            lbl_res.setText(
                f"σ_HS (x=0) = {sig_hs:.2f} MPa  |  σ_FE({'Knoten' if self.lang == 'de' else 'Node'}) = {sig_fem_toe:.2f} MPa  |  "
                f"{'Faktor' if self.lang == 'de' else 'Factor'} = {scf_notch:.2f}"
            )

            fig.clear()
            ax = fig.add_subplot(111)
            ax.plot(
                x_dense, s_dense, "-", color="#1f4e78", lw=1.5,
                label="FE-Spannungsverlauf" if self.lang == "de" else "FE Stress Distribution"
            )
            ax.plot(
                x_eval, s_eval, "ro", ms=7,
                label="Auslesepunkte (IIW/DNV)" if self.lang == "de" else "Readout Points (IIW/DNV)"
            )
            ax.plot(
                [0.0, x_eval[-1]], [sig_hs, s_eval[-1]], "--", color="#d32f2f", lw=1.2,
                label="Extrapolation"
            )
            ax.plot([0.0], [sig_hs], "s", color="#2e7d32", ms=8, label=f"σ_HS = {sig_hs:.1f} MPa")

            ax.set_xlabel("Abstand von Schweißnaht x [mm]" if self.lang == "de" else "Distance from Weld Toe x [mm]")
            ax.set_ylabel("Spannung [MPa]" if self.lang == "de" else "Stress [MPa]")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            canvas.draw()

            line_mesh = pv.Line(p0, p0 + u_dir * x_eval[-1])
            self.plotter.add_mesh(line_mesh, color="magenta", line_width=4, name="hs_path_line", reset_camera=False, pickable=False)
            self.plotter.add_points(pts_eval, color="yellow", point_size=12, render_points_as_spheres=True, name="hs_path_pts", reset_camera=False, pickable=False)
            self._update_principal_vectors_3d(chk_vecs.isChecked())

        def _run_path_fatigue():
            try:
                geom = _get_geom()
                if geom is None:
                    QMessageBox.warning(dlg, "Fehler", "Start- und Richtungsknoten dürfen nicht identisch sein.")
                    return
                _, _, _, _, weights, pts_eval = geom

                active_block_indices = [
                    i for i in range(len(self.csv_blocks))
                    if self.table_csv_blocks.item(i, 0) is None
                    or self.table_csv_blocks.item(i, 0).checkState() == Qt.Checked
                ]
                if not active_block_indices:
                    QMessageBox.warning(dlg, "Hinweis", "Bitte mindestens einen CSV-Lastblock aktivieren.")
                    return

                active_mappings, interp_cfg = self._collect_mapping_and_interp_cfg()

                if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                    raw_tensors = interp_cfg["all_step_tensors"]
                else:
                    raw_tensors = [
                        self._extract_stress_tensor(self.step_meshes[s]).astype(np.float32)
                        for s, _, _ in active_mappings
                    ]

                hs_unit_tensors = []
                probe_cloud = pv.PolyData(pts_eval)
                tmp_grid = pv.UnstructuredGrid(self.base_mesh.cells, self.base_mesh.celltypes, self.base_mesh.points)

                for u_tensor in raw_tensors:
                    tmp_grid.point_data["S_tmp"] = u_tensor
                    sampled_pts = probe_cloud.sample(tmp_grid)
                    s_pts = np.asarray(sampled_pts.point_data["S_tmp"], dtype=np.float32)
                    valid_mask = np.asarray(
                        sampled_pts.point_data.get("vtkValidPointMask", np.ones(len(pts_eval))), dtype=int
                    ) > 0

                    for p_i in range(len(pts_eval)):
                        if not valid_mask[p_i]:
                            closest_id = self.base_mesh.find_closest_point(pts_eval[p_i])
                            s_pts[p_i] = u_tensor[closest_id]

                    s_hs_step = np.tensordot(weights.astype(np.float32), s_pts, axes=(0, 0))
                    hs_unit_tensors.append(s_hs_step[None, :])

                hyp_keys = ("signed_mises_trace", "signed_mises_principal", "max_principal", "critical_plane")
                hyp_key = hyp_keys[self.combo_stress_hyp.currentIndex()]
                k1, k2, nd = self.spin_k1.value(), self.spin_k2.value(), self.spin_nd.value()
                sd = self.spin_sd.value() * self.fkm_factor
                slope_mode = self._get_slope_mode_key()
                ms_method = self._get_ms_method_key()
                m_fkm, rm = self.spin_m_fkm.value(), self.spin_rm.value()
                close_res = self.chk_close_res.isChecked()

                total_dmg = 0.0
                max_sig_hs = 0.0

                for b_idx in active_block_indices:
                    blk = self.csv_blocks[b_idx]
                    df_b = blk["df"]
                    rep_w = self.table_csv_blocks.cellWidget(b_idx, 2)
                    blk_repeats = rep_w.value() if rep_w is not None else blk["repeats"]

                    if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                        load_vecs = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                    elif interp_cfg["mode"] in ("1d_linear", "1d_pchip"):
                        load_vecs = [df_b[active_mappings[0][1]].to_numpy(dtype=np.float32)]
                    else:
                        load_vecs = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]

                    if hyp_key == "critical_plane":
                        t_1d = _evaluate_tensor_block(interp_cfg, hs_unit_tensors, load_vecs, np.array([0]))[0]
                        d_blk, (m_abs, _, _, _, _) = evaluate_critical_plane_node(
                            t_1d, close_res, ms_method, m_fkm, rm, k1, k2, nd, sd, slope_mode, need_plot=False
                        )
                        max_sig_hs = max(max_sig_hs, m_abs)
                    else:
                        sig_1d, abs_1d = compute_chunk_stress_history(
                            hs_unit_tensors, load_vecs, slice(0, 1), hyp_key, interp_cfg=interp_cfg
                        )
                        max_sig_hs = max(max_sig_hs, float(np.max(abs_1d)))
                        col = extract_closed_collective(sig_1d[0], close_residuals=close_res)
                        d_blk = 0.0
                        if len(col) > 0:
                            f_v, t_v = col["from"].to_numpy(), col["to"].to_numpy()
                            sa = 0.5 * np.abs(t_v - f_v)
                            sm = 0.5 * (t_v + f_v)
                            sa_eq = transform_mean_stress(sa, sm, ms_method, m_fkm, rm)
                            d_blk = float(np.sum(compute_cycle_damage(sa_eq, k1, k2, nd, sd, slope_mode)))

                    total_dmg += d_blk * blk_repeats

                util_pct = self._calc_utilization_percent(total_dmg)
                rep_fail = (1.0 / total_dmg) if total_dmg > 0.0 else np.inf
                rep_str = f"{rep_fail:.3e}" if np.isfinite(rep_fail) else "∞"

                if self.lang == "de":
                    lbl_fatigue_res.setText(
                        f"Zeitreihen-Ergebnis am Hotspot (x=0):\n"
                        f"• Max. Hotspot-Spannung: {max_sig_hs:.2f} MPa\n"
                        f"• Gesamtschädigung D: {total_dmg:.4e}  |  Auslastung a_BK: {util_pct:.1f}%\n"
                        f"• Ertragbare Durchläufe: {rep_str}"
                    )
                else:
                    lbl_fatigue_res.setText(
                        f"Time Series Result at Hot-Spot (x=0):\n"
                        f"• Max. Hot-Spot Stress: {max_sig_hs:.2f} MPa\n"
                        f"• Total Damage D: {total_dmg:.4e}  |  Utilization a_BK: {util_pct:.1f}%\n"
                        f"• Repeats to Failure: {rep_str}"
                    )
                lbl_fatigue_res.setVisible(True)
                dlg.adjustSize()

            except Exception as err:
                QMessageBox.critical(
                    dlg,
                    "Fehler bei Hotspot-Berechnung" if self.lang == "de" else "Hot-Spot Calculation Error",
                    str(err)
                )


        for w in (combo_field, spin_n0, spin_ndir, combo_rule, spin_t):
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged).connect(_evaluate_path)
        chk_vecs.stateChanged.connect(_evaluate_path)
        btn_calc_path.clicked.connect(_run_path_fatigue)

        btn_box = QDialogButtonBox(QDialogButtonBox.Close)
        btn_box.rejected.connect(dlg.reject)
        layout.addWidget(btn_box)

        def _cleanup_hs_dialog():
            self._hs_pick_callback = None
            self.plotter.remove_actor("hs_path_line", render=False)
            self.plotter.remove_actor("hs_path_pts", render=False)
            self.plotter.remove_actor("hs_principal_vecs", render=True)

        _evaluate_path()
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.finished.connect(_cleanup_hs_dialog)
        dlg.show()
        self._active_hs_dlg = dlg



    def _calc_dnvgl_0361_m(self, mat_type="steel"):
        rm = self.spin_rm.value()
        if mat_type == "gs":
            m_val = 0.00035 * rm + 0.05
        elif mat_type == "gjs":
            m_val = 0.00035 * rm + 0.08
        else:  # Stahl (Forged / Rolled Steel)
            m_val = 0.00035 * rm - 0.10
        self.spin_m_fkm.setValue(round(max(m_val, 0.0), 3))

    def _on_language_changed(self, idx):
        new_lang = self.combo_lang.itemData(idx)
        if new_lang and new_lang != self.lang:
            self.lang = new_lang
            self.apply_language()

    def apply_language(self):
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.proj_group.setTitle(self.tr_txt("grp_proj"))
        self.btn_save_setup.setText(self.tr_txt("btn_save_setup"))
        self.btn_load_setup.setText(self.tr_txt("btn_load_setup"))

        self.file_group.setTitle(self.tr_txt("grp_files"))
        self.btn_frd.setText(self.tr_txt("btn_frd"))
        if self.frd_path:
            self.lbl_frd.setText(self.tr_txt("lbl_frd_loaded").format(name=os.path.basename(self.frd_path)))
        else:
            self.lbl_frd.setText(self.tr_txt("lbl_no_frd"))

        self.btn_csv.setText(self.tr_txt("btn_csv"))
        if self.csv_path and self.df_csv is not None:
            self.lbl_csv.setText(self.tr_txt("lbl_csv_loaded").format(name=os.path.basename(self.csv_path), rows=len(self.df_csv)))
        else:
            self.lbl_csv.setText(self.tr_txt("lbl_no_csv"))

        self.map_group.setTitle(self.tr_txt("grp_map"))
        self.table_mapping.setHorizontalHeaderLabels([
            self.tr_txt("tbl_hdr_step"),
            self.tr_txt("tbl_hdr_col"),
            self.tr_txt("tbl_hdr_repeats"),
            "Stützwert X" if self.lang == "de" else "Support X",
            "Stützwert Y" if self.lang == "de" else "Support Y"
        ])

        self._update_mapping_table_language()

        self.menu_config.setTitle("Konfiguration" if self.lang == "de" else "Configuration")
        self.act_settings.setText("Einstellungen..." if self.lang == "de" else "Settings...")

        self.mat_group.setTitle(self.tr_txt("grp_mat"))
        self.lbl_k1.setText(self.tr_txt("lbl_k1"))
        self.lbl_nd.setText(self.tr_txt("lbl_nd"))
        self.lbl_sd.setText(self.tr_txt("lbl_sd"))
        self.lbl_slope_mode.setText(self.tr_txt("lbl_slope_mode"))
        self.lbl_k2.setText(self.tr_txt("lbl_k2"))
        self.lbl_ms_method.setText(self.tr_txt("lbl_ms_method"))
        self.lbl_m_fkm.setText(self.tr_txt("lbl_m_fkm"))
        self.lbl_rm.setText(self.tr_txt("lbl_rm"))
        self.lbl_rp02.setText("Streckgrenze Rp0,2:" if self.lang == "de" else "Yield Strength Rp0.2:")
        self.lbl_jp.setText("Stat. Sicherheit j_p:" if self.lang == "de" else "Static Safety j_p:")
        self.btn_weld_hs.setText("SW-Naht" if self.lang == "de" else "Weld")
        self.table_parts.setHorizontalHeaderLabels([
            "Bauteil (Aktiv)" if self.lang == "de" else "Part (Active)",
            "Norm / Werkstoff" if self.lang == "de" else "Code / Material",
            "S_D,zul" if self.lang == "de" else "S_D,adm"
        ])
        for p in getattr(self, "parts_data", []):
            lbl = p.get("label", "")
            if self.lang == "en":
                lbl = (lbl.replace("Dehnung SWT", "Strain SWT")
                          .replace("FKM-Naht", "FKM-Weld")
                          .replace("FKM (Manuell)", "FKM (Manual)"))
            else:
                lbl = (lbl.replace("Strain SWT", "Dehnung SWT")
                          .replace("FKM-Weld", "FKM-Naht")
                          .replace("FKM (Manual)", "FKM (Manuell)"))
            p["label"] = lbl
        self._refresh_parts_table()

        cur_txt = self.lbl_norm_info.text()
        if self.lang == "en":
            self.lbl_norm_info.setText(cur_txt.replace("Dehnung SWT", "Strain SWT").replace("FKM-Naht", "FKM-Weld"))
        else:
            self.lbl_norm_info.setText(cur_txt.replace("Strain SWT", "Dehnung SWT").replace("FKM-Weld", "FKM-Naht"))

        self.chk_close_res.setText(self.tr_txt("chk_close_res"))
        self.chk_surface_only.setText(
            "Nur Oberflächenknoten auswerten" if self.lang == "de" else "Evaluate surface nodes only")
        self.chk_auto_neuber.setText(
            "Auto-Neuber Kerbdehnung (bei σ > Rp0,2)" if self.lang == "de"
            else "Auto-Neuber notch strain (if σ > Rp0.2)"
        )
        self.lbl_stress_hyp.setText(self.tr_txt("lbl_stress_hyp"))
        idx_hyp = max(self.combo_stress_hyp.currentIndex(), 0)
        self.combo_stress_hyp.blockSignals(True)
        self.combo_stress_hyp.clear()
        self.combo_stress_hyp.addItems(self.tr_txt("stress_hyps"))
        self.combo_stress_hyp.setCurrentIndex(idx_hyp)
        self.combo_stress_hyp.blockSignals(False)


        idx_slope = max(self.combo_slope_mode.currentIndex(), 0)
        self.combo_slope_mode.blockSignals(True)
        self.combo_slope_mode.clear()
        self.combo_slope_mode.addItems(self.tr_txt("slope_modes"))
        self.combo_slope_mode.setCurrentIndex(idx_slope)
        self.combo_slope_mode.blockSignals(False)

        idx_ms = max(self.combo_ms_method.currentIndex(), 0)
        self.combo_ms_method.blockSignals(True)
        self.combo_ms_method.clear()
        ms_items = list(self.tr_txt("ms_methods"))
        if "DNVGL-ST-0361" not in ms_items:
            ms_items.append("DNVGL-ST-0361")
        self.combo_ms_method.addItems(ms_items)
        self.combo_ms_method.setCurrentIndex(idx_ms)
        self.combo_ms_method.blockSignals(False)


        self.btn_calc.setText(self.tr_txt("btn_calc"))
        self.btn_cancel.setText(self.tr_txt("btn_cancel"))
        if not self.analysis_done:
            if self.base_mesh is not None:
                self.lbl_result.setText(
                    self.tr_txt("status_frd_done").format(steps=len(self.step_meshes), nodes=self.base_mesh.n_points)
                )
            else:
                self.lbl_result.setText(self.tr_txt("status_ready"))
        else:
            dmg = self.base_mesh.point_data.get("Damage_D")
            rep = self.base_mesh.point_data.get("Repeats_to_Failure")
            self.lbl_result.setText(
                self.tr_txt("status_done").format(
                    node=int(np.argmax(dmg)),
                    max_d=float(np.max(dmg)),
                    min_rep=float(np.min(rep))
                )
            )

        self.lbl_3d_field.setText(self.tr_txt("lbl_3d_field"))
        self.lbl_bg.setText(self.tr_txt("lbl_bg"))

        idx_bg = max(self.combo_bg.currentIndex(), 0)
        self.combo_bg.blockSignals(True)
        self.combo_bg.clear()
        self.combo_bg.addItems(self.tr_txt("bg_options"))
        self.combo_bg.setCurrentIndex(idx_bg)
        self.combo_bg.blockSignals(False)

        self.tabs.setTabText(0, self.tr_txt("tab_3d"))
        self.tabs.setTabText(1, self.tr_txt("tab_haigh"))
        self.tabs.setTabText(2, self.tr_txt("tab_woehler"))
        self.tabs.setTabText(3, self.tr_txt("tab_loads"))
        self.tabs.setTabText(4, "Rainflow-Matrix" if self.lang == "de" else "Rainflow Matrix")
        self.tabs.setTabText(5, "Schädigungs-Zeitverlauf" if self.lang == "de" else "Damage Time History")
        self.update_damage_time_plot()
        self.lbl_rfm_mode.setText("Darstellung:" if self.lang == "de" else "Display:")
        idx_rfm = max(self.combo_rfm_mode.currentIndex(), 0)
        self.combo_rfm_mode.blockSignals(True)
        self.combo_rfm_mode.clear()
        self.combo_rfm_mode.addItems(
            ["Amplitude vs. Mittelwert (Häufigkeit)", "Amplitude vs. Mittelwert (Schaden D)", "Von-Klasse vs. Nach-Klasse"]
            if self.lang == "de" else
            ["Amplitude vs. Mean (Cycle Count)", "Amplitude vs. Mean (Damage D)", "From-Class vs. To-Class"]
        )
        self.combo_rfm_mode.setCurrentIndex(idx_rfm)
        self.combo_rfm_mode.blockSignals(False)
        self.lbl_rfm_bins.setText("Klassen:" if self.lang == "de" else "Bins:")
        self.update_rfm_plot()

        self.update_woehler_plot()
        self.update_loads_plot()

        self.lbl_haigh_node.setText(self.tr_txt("lbl_haigh_node"))
        self.btn_haigh_hotspot.setText(self.tr_txt("btn_haigh_hotspot"))

        self.lbl_bg.setText(self.tr_txt("lbl_bg"))


        self.lbl_cmap.setText(self.tr_txt("lbl_cmap"))

        self.lbl_edges.setText("Kanten:" if self.lang == "de" else "Edges:")
        idx_ed = max(self.combo_edges.currentIndex(), 0)
        self.combo_edges.blockSignals(True)
        self.combo_edges.clear()
        self.combo_edges.addItems(
            ["Außenkanten", "Netzgitter"] if self.lang == "de"
            else ["Feature Edges", "Full Mesh"]
        )
        self.combo_edges.setCurrentIndex(idx_ed)
        self.combo_edges.blockSignals(False)

        self.lbl_pick_mode.setText("Anzeige:" if self.lang == "de" else "Inspect:")
        self.lbl_thresh.setText("Filter:" if self.lang == "de" else "Threshold:")
        idx_pm = self.combo_pick_mode.currentIndex()
        if idx_pm < 0:
            idx_pm = 1
        self.combo_pick_mode.blockSignals(True)
        self.combo_pick_mode.clear()
        self.combo_pick_mode.addItems(
            ["Hover (Mauszeiger)", "Linksklick", "Aus"] if self.lang == "de"
            else ["Hover", "Left Click", "Off"]
        )
        self.combo_pick_mode.setCurrentIndex(idx_pm)
        self.combo_pick_mode.blockSignals(False)

        self.menu_file.setTitle(self.tr_txt("menu_file"))
        self.act_export_vtu.setText(self.tr_txt("btn_export_vtu"))
        self.act_export_hotspots.setText(self.tr_txt("btn_export_hotspots"))
        self.act_export_report.setText("Zweisprachiger Report (DE/EN)..." if self.lang == "de" else "Bilingual Report (DE/EN)...")
        self.act_save_results.setText("Ergebnisse speichern (.npz)..." if self.lang == "de" else "Save Results (.npz)...")
        self.act_load_results.setText("Ergebnisse laden (.npz)..." if self.lang == "de" else "Load Results (.npz)...")
        self.act_compare_results.setText("Mit Referenz vergleichen (Δa_BK)..." if self.lang == "de" else "Compare with Reference (Δa_BK)...")
        self.menu_help.setTitle(self.tr_txt("menu_help"))
        self.act_about.setText(self.tr_txt("act_about"))
        self.act_export_matrix.setText(
            "Rainflow- / Markov-Matrix exportieren..." if self.lang == "de"
            else "Export Rainflow / Markov Matrix..."
        )

        if getattr(self, "active_unit_tensors", None):
            self.update_haigh_plot()

    def _update_mapping_table_language(self):
        unused_labels = {self.translations["de"]["opt_unused"], self.translations["en"]["opt_unused"]}
        current_unused = self.tr_txt("opt_unused")
        for row in range(self.table_mapping.rowCount()):
            combo = self.table_mapping.cellWidget(row, 1)
            if combo and combo.count() > 0:
                if combo.itemText(0) in unused_labels:
                    combo.setItemText(0, current_unused)

    def _on_slope_mode_changed(self):
        idx = self.combo_slope_mode.currentIndex()
        if idx == 0:
            self.spin_k2.blockSignals(True)
            self.spin_k2.setValue(2.0 * self.spin_k1.value() - 1.0)
            self.spin_k2.blockSignals(False)
            self.spin_k2.setEnabled(False)
        elif idx == 1:
            self.spin_k2.setEnabled(True)
        else:
            self.spin_k2.setEnabled(False)

    def _on_ms_method_changed(self):
        idx = self.combo_ms_method.currentIndex()
        # Index 0 = FKM, Index 1 = Goodman, Index 2 = Keine, Index 3 = DNVGL-ST-0361
        self.spin_m_fkm.setEnabled(idx in (0, 3))
        self.spin_rm.setEnabled(idx in (0, 1))

    def _prepare_subsurface_probe(self):
        """Berechnet fuer ALLE Oberflaechenknoten (inkl. Seitenmittenknoten) den Innenpunkt entlang -n."""
        if self.base_mesh is None:
            self._probe_cache = None
            return

        from scipy.spatial import cKDTree

        # Standard-Oberflächenextraktion (trianguliert quadratische Zellen sauber in Polygone)
        surf = self.base_mesh.extract_surface(algorithm=None, nonlinear_subdivision=1).triangulate()

        if surf.n_cells == 0:
            self._probe_cache = None
            return

        surf = surf.compute_normals(
            point_normals=True,
            cell_normals=False,
            auto_orient_normals=True,
            consistent_normals=True
        )

        all_surf_ids = getattr(self, "surface_node_ids", None)
        if all_surf_ids is None or len(all_surf_ids) == 0:
            all_surf_ids = np.arange(self.base_mesh.n_points, dtype=np.int64)

        surf_pts = np.asarray(self.base_mesh.points[all_surf_ids], dtype=np.float64)
        surf_tree = cKDTree(np.asarray(surf.points, dtype=np.float64))
        _, closest_in_surf = surf_tree.query(surf_pts, k=1)
        normals = np.asarray(surf.point_normals[closest_in_surf], dtype=np.float64)

        sized = surf.compute_cell_sizes(length=True, area=True, volume=False)
        cell_areas = np.asarray(sized.cell_data["Area"], dtype=np.float64)
        mean_elem_size = float(np.median(np.sqrt(np.maximum(cell_areas * 4.0, 1e-12))))
        ds = float(np.clip(0.65 * mean_elem_size, 0.25, 3.0))

        probe_pts = surf_pts - ds * normals

        self._probe_cache = {
            "surf_node_ids": all_surf_ids,
            "probe_pts": probe_pts,
            "ds": ds,
        }

    def _compute_nodal_support_factor(self, mat_idx=None, field_override=None, rm_override=None, force_recompute=False):
        """Berechnet G_sigma und n_sigma glatt aus dem Tiefengradienten entlang der Oberflaechennormalen."""
        if self.base_mesh is None:
            return None

        if mat_idx is None:
            mat_idx = self.fkm_params.get("mat_type", 0)

        # G_sigma nur berechnen, wenn noch nicht gecacht oder erzwungen
        if force_recompute or "FKM_Gradient_G" not in self.base_mesh.point_data:
            if getattr(self, "_probe_cache", None) is None or not isinstance(self._probe_cache, dict):
                self._prepare_subsurface_probe()
            if not isinstance(self._probe_cache, dict):
                return None

            from scipy.spatial import cKDTree

            if field_override and field_override in self.base_mesh.point_data:
                field_name = field_override
            else:
                step_fields = [k for k in self.base_mesh.point_data.keys() if k.startswith("Step_") and k.endswith("_S_Mises")]
                if not step_fields:
                    return None
                field_name = max(step_fields, key=lambda k: float(np.max(self.base_mesh.point_data[k])))

            s_arr = np.abs(np.asarray(self.base_mesh.point_data[field_name], dtype=np.float64))
            s_max_global = float(np.max(s_arr))
            if s_max_global <= 1e-6:
                return None

            surf_ids = self._probe_cache["surf_node_ids"]
            probe_pts = self._probe_cache["probe_pts"]
            ds = self._probe_cache["ds"]

            tmp_mesh = pv.UnstructuredGrid(self.base_mesh.cells, self.base_mesh.celltypes, self.base_mesh.points)
            tmp_mesh.point_data["_s_depth"] = s_arr
            sampled = pv.PolyData(probe_pts).sample(tmp_mesh)
            s_in = np.asarray(sampled.point_data["_s_depth"], dtype=np.float64)
            valid_mask = np.asarray(sampled.point_data.get("vtkValidPointMask", np.ones(len(probe_pts))), dtype=int) > 0

            # Falls Normalen invertiert waren (probe_pts sticht nach außen): Gegenrichtung testen
            if np.mean(valid_mask) < 0.5:
                surf_pts = np.asarray(self.base_mesh.points[surf_ids], dtype=np.float64)
                probe_pts_flip = 2.0 * surf_pts - probe_pts
                sampled_flip = pv.PolyData(probe_pts_flip).sample(tmp_mesh)
                valid_flip = np.asarray(sampled_flip.point_data.get("vtkValidPointMask", np.zeros(len(probe_pts))), dtype=int) > 0
                if np.mean(valid_flip) > np.mean(valid_mask):
                    s_in = np.asarray(sampled_flip.point_data["_s_depth"], dtype=np.float64)
                    valid_mask = valid_flip

            s_surf = s_arr[surf_ids]
            weight = np.clip((s_surf / s_max_global - 0.25) / 0.25, 0.0, 1.0)
            delta_s = np.maximum(s_surf - s_in, 0.0)
            g_surf = np.where(valid_mask & (s_surf > 1e-6), weight * (delta_s / (s_surf * ds)), 0.0)

            surf_clean = self.base_mesh.extract_surface(algorithm=None, nonlinear_subdivision=1)
            all_surf_pts = np.asarray(self.base_mesh.points[surf_ids], dtype=np.float64)
            all_surf_tree = cKDTree(all_surf_pts)
            _, idx_to_all = all_surf_tree.query(np.asarray(surf_clean.points, dtype=np.float64), k=1)
            surf_clean.point_data["_g_s"] = g_surf[idx_to_all]

            surf_smooth = surf_clean.point_data_to_cell_data().cell_data_to_point_data()
            smooth_tree = cKDTree(np.asarray(surf_smooth.points, dtype=np.float64))
            _, idx_from_smooth = smooth_tree.query(all_surf_pts, k=1)
            g_surf_smooth = np.asarray(surf_smooth.point_data["_g_s"], dtype=np.float64)[idx_from_smooth]

            g_sigma = np.zeros(self.base_mesh.n_points, dtype=np.float64)
            g_sigma[surf_ids] = g_surf_smooth
            self.base_mesh.point_data["FKM_Gradient_G"] = g_sigma
        else:
            g_sigma = np.asarray(self.base_mesh.point_data["FKM_Gradient_G"], dtype=np.float64)

        # Schnelle analytische Formel für n_sigma (dauert < 1 ms)
        a_g, b_g = [(0.5, 2700.0), (0.05, 3200.0), (0.05, 850.0)][mat_idx]
        rm = float(rm_override) if rm_override is not None else float(self.spin_rm.value())

        n_arr = np.ones_like(g_sigma)
        m1 = (g_sigma > 1e-6) & (g_sigma <= 0.1)
        m2 = (g_sigma > 0.1) & (g_sigma <= 1.0)
        m3 = g_sigma > 1.0

        if np.any(m1):
            n_arr[m1] = 1.0 + g_sigma[m1] * (10.0 ** -(a_g - 0.5 + rm / b_g))
        if np.any(m2):
            n_arr[m2] = 1.0 + np.sqrt(g_sigma[m2]) * (10.0 ** -(a_g + rm / b_g))
        if np.any(m3):
            n_arr[m3] = 1.0 + (g_sigma[m3] ** 0.25) * (10.0 ** -(a_g + rm / b_g))

        return np.clip(n_arr, 1.0, 3.0), g_sigma

    def _compute_static_fkm_utilization(self, max_mises, rp02_arr, rm_arr, jp_arr, mat_type_arr,
                                        unit_tensors, load_vectors, interp_cfg, npl_max_arr):
        """
        Berechnet die plastische Stützzahl n_pl und den statischen Auslastungsgrad a_SK nach FKM Kap. 3.
        Berücksichtigt Mehrachsigkeit h = sigma_H / sigma_vM am Zeitpunkt der maximalen Vergleichsspannung.
        """
        n_nodes = len(max_mises)
        n_pl = np.ones(n_nodes, dtype=np.float64)
        triax_h = np.full(n_nodes, 1.0 / 3.0, dtype=np.float64)

        # Nur für hochausgelastete Knoten (> 50% Rp0,2) den 3D-Spannungszustand am Peak-Zeitpunkt auswerten
        cand = np.flatnonzero(max_mises > (0.5 * rp02_arr))
        if len(cand) > 0:
            blk = _evaluate_tensor_block(interp_cfg, unit_tensors, load_vectors, cand)
            sxx, syy, szz = blk[:, :, 0], blk[:, :, 1], blk[:, :, 2]
            sxy, syz, sxz = blk[:, :, 3], blk[:, :, 4], blk[:, :, 5]
            vm = np.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2)
                         + 3.0 * (sxy**2 + syz**2 + sxz**2))
            peak_t = np.argmax(vm, axis=1)
            idx_r = np.arange(len(cand))

            vm_pk = np.maximum(vm[idx_r, peak_t], 1e-6)
            sh_pk = (sxx[idx_r, peak_t] + syy[idx_r, peak_t] + szz[idx_r, peak_t]) / 3.0
            h_val = sh_pk / vm_pk
            triax_h[cand] = h_val

            # Werkstoff-Kennwerte: E-Modul & ertragbare Dehnung eps_ertr (Stahl: 5%, Guss: 0.5%, Alu: 2%)
            e_mod = np.where(mat_type_arr[cand] == 1, 170000.0,
                    np.where(mat_type_arr[cand] == 2, 70000.0, 210000.0))
            eps_0 = np.where(mat_type_arr[cand] == 1, 0.005,
                    np.where(mat_type_arr[cand] == 2, 0.020, 0.050))

            # FKM-Abminderung der ertragbaren Dehnung bei mehrachsigem Zug (h > 1/3)
            # Bei GJL (mat_type == 1) keine plastische Stützwirkung (n_pl = 1.0)
            eps_ertr = np.where(
                h_val <= (1.0 / 3.0),
                eps_0,
                eps_0 * np.exp(-1.5 * (h_val - 1.0 / 3.0))
            )
            n_pl_raw = np.sqrt(np.maximum((e_mod * eps_ertr) / np.maximum(rp02_arr[cand], 1.0), 1.0))
            n_pl_cand = np.where(mat_type_arr[cand] == 1, 1.0, np.clip(n_pl_raw, 1.0, npl_max_arr[cand]))
            n_pl[cand] = n_pl_cand

        # Örtliche statische Bauteilfestigkeit sigma_SK = min(Rp0,2 * n_pl, Rm)
        sigma_sk = np.minimum(rp02_arr * n_pl, rm_arr)
        sigma_zul_stat = np.maximum(sigma_sk / np.maximum(jp_arr, 1e-6), 1e-6)
        stat_util = (max_mises / sigma_zul_stat) * 100.0
        return stat_util, n_pl, sigma_sk, triax_h

    def _get_writable_dir(self):
        if getattr(sys, "frozen", False):
            return os.path.dirname(sys.executable)
        return os.path.dirname(os.path.abspath(__file__))

    def _get_app_settings_path(self):
        return os.path.join(self._get_writable_dir(), "app_settings.json")

    def _load_app_settings(self):
        path = self._get_app_settings_path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("lang") in self.translations:
                self.lang = data["lang"]
            if "info_font_size" in data:
                self.info_font_size = int(data["info_font_size"])
            if "cp_step_deg" in data:
                set_critical_plane_step(float(data["cp_step_deg"]))
        except Exception:
            pass

    def _save_app_settings(self):
        path = self._get_app_settings_path()
        data = {
            "lang": self.lang,
            "info_font_size": int(self.info_font_size),
            "cp_step_deg": float(_CP_STEP_DEG),
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def open_settings_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Konfiguration / Einstellungen" if self.lang == "de" else "Configuration / Settings")
        dlg.setMinimumWidth(400)
        layout = QFormLayout(dlg)

        combo_lang = QComboBox()
        combo_lang.addItem("Deutsch", "de")
        combo_lang.addItem("English", "en")
        lang_idx = combo_lang.findData(self.lang)
        if lang_idx >= 0:
            combo_lang.setCurrentIndex(lang_idx)

        combo_cp = QComboBox()
        cp_options = [
            ("15,0° (73 Ebenen – sehr fein, langsamer)" if self.lang == "de" else "15.0° (73 planes – very fine, slower)", 15.0),
            ("22,5° (37 Ebenen – Standard)" if self.lang == "de" else "22.5° (37 planes – standard)", 22.5),
            ("30,0° (21 Ebenen – schnell)" if self.lang == "de" else "30.0° (21 planes – fast)", 30.0),
        ]
        for label, deg in cp_options:
            combo_cp.addItem(label, deg)

        for i in range(combo_cp.count()):
            if np.isclose(combo_cp.itemData(i), _CP_STEP_DEG):
                combo_cp.setCurrentIndex(i)
                break

        spin_font = QSpinBox()
        spin_font.setRange(6, 36)
        spin_font.setValue(self.info_font_size)
        spin_font.setSuffix(" pt")

        layout.addRow("Sprache / Language:", combo_lang)
        layout.addRow(
            "Schnittebenen (Critical Plane):" if self.lang == "de" else "Cutting Planes (Critical Plane):",
            combo_cp
        )
        layout.addRow(
            "Schriftgröße Knoteninfo:" if self.lang == "de" else "Node Info Font Size:",
            spin_font
        )

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addRow(buttons)

        if dlg.exec() == QDialog.Accepted:
            self.info_font_size = spin_font.value()
            if getattr(self, "_last_hover_node", -1) >= 0:
                self._show_node_info(self._last_hover_node)

            new_step = float(combo_cp.currentData())
            if not np.isclose(new_step, _CP_STEP_DEG):
                set_critical_plane_step(new_step)

            new_lang = combo_lang.currentData()
            if new_lang and new_lang != self.lang:
                self.lang = new_lang
                self.apply_language()

            self._save_app_settings()


    def _get_app_settings_path(self):
        return os.path.join(self._get_writable_dir(), "app_settings.json")

    def _load_custom_fkm_presets(self):
        path = self._get_custom_materials_path()
        if not os.path.exists(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                items = json.load(f)
            return [(name, tuple(vals)) for name, vals in items]
        except Exception:
            return []

    def _get_custom_materials_path(self):
        return os.path.join(self._get_writable_dir(), "custom_materials.json")

    def _save_custom_fkm_preset(self, name, values_tuple):
        path = self._get_custom_materials_path()
        items = self._load_custom_fkm_presets()
        items = [(n, v) for n, v in items if n != name]
        items.append((name, list(values_tuple)))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        self._cached_fkm_presets = None  # Cache nach dem Speichern invalidieren


    def _get_fkm_presets(self, force_reload=False):
        if not force_reload and getattr(self, "_cached_fkm_presets", None) is not None:
            return self._cached_fkm_presets

        # (Name, (mat_idx, fw, a_M, b_M, deff_N, ad_m, deff_max, Rm, Rp02, k1, E, sf_p, ef_p, b, c, K_p, n_p))
        lbl_man = "-- Manuell (Werte aus Hauptfenster / UML) --" if self.lang == "de" else "-- Manual (main window / UML) --"
        builtin = [
            (lbl_man, None),
            ("S235JR (1.0038) – Baustahl",
             (0, 0.45, 0.35, -0.10, 40.0, 0.15, 250.0, 360.0, 235.0, 5.0, 210000.0, 635.0, 0.30, -0.092, -0.52, 680.0, 0.16)),
            ("S355J2 (1.0570) – Feinkornbaustahl",
             (0, 0.45, 0.35, -0.10, 70.0, 0.20, 250.0, 510.0, 355.0, 5.0, 210000.0, 820.0, 0.42, -0.089, -0.55, 860.0, 0.15)),
            ("C45E (1.1191) – Vergütungsstahl",
             (0, 0.45, 0.35, -0.10, 16.0, 0.30, 250.0, 650.0, 430.0, 5.0, 210000.0, 1020.0, 0.45, -0.085, -0.56, 1080.0, 0.14)),
            ("42CrMo4 / 42CrMoS4V (1.7225) – Vergütungsstahl",
             (0, 0.45, 0.35, -0.10, 16.0, 0.30, 250.0, 920.0, 743.0, 5.0, 210000.0, 1420.0, 0.68, -0.080, -0.60, 1450.0, 0.12)),
            ("16MnCr5 (1.7131) – Einsatzstahl",
             (0, 0.40, 0.35, -0.10, 16.0, 0.50, 250.0, 800.0, 600.0, 5.0, 210000.0, 1280.0, 0.55, -0.082, -0.58, 1320.0, 0.13)),
            ("X5CrNi18-10 (1.4301) – Nichtrostender Stahl",
             (0, 0.40, 0.35, -0.10, 7.5, 0.00, 250.0, 520.0, 210.0, 5.0, 195000.0, 1150.0, 0.40, -0.105, -0.48, 1250.0, 0.22)),
            ("GE240 (1.0446) – Stahlguss (GS)",
             (0, 0.34, 0.35, 0.05, 100.0, 0.15, 500.0, 450.0, 240.0, 5.0, 205000.0, 680.0, 0.20, -0.090, -0.52, 740.0, 0.15)),
            ("EN-GJS-400-15 (0.7040) – Sphäroguss (GJS)",
             (1, 0.34, 0.35, 0.08, 60.0, 0.15, 500.0, 400.0, 250.0, 5.0, 170000.0, 610.0, 0.18, -0.085, -0.52, 650.0, 0.14)),
            ("EN-GJS-600-3 (0.7060) – Sphäroguss (GJS)",
             (1, 0.34, 0.35, 0.08, 60.0, 0.15, 500.0, 600.0, 370.0, 5.0, 170000.0, 890.0, 0.14, -0.082, -0.54, 940.0, 0.13)),
            ("EN-GJL-250 (0.6025) – Grauguss (GJL)",
             (1, 0.34, 0.00, 0.50, 7.5, 0.00, 500.0, 250.0, 165.0, 8.0, 115000.0, 350.0, 0.04, -0.085, -0.52, 380.0, 0.14)),
            ("EN AW-6082 T6 – Alu-Knetlegierung",
             (2, 0.30, 1.00, -0.04, 12.0, 0.00, 150.0, 310.0, 260.0, 10.0, 70000.0, 510.0, 0.35, -0.092, -0.68, 490.0, 0.10)),
            ("EN AW-7075 T6 – Alu-Knetlegierung",
             (2, 0.30, 1.00, -0.04, 12.0, 0.00, 150.0, 540.0, 470.0, 10.0, 70000.0, 880.0, 0.28, -0.095, -0.70, 840.0, 0.09)),
            ("EN AC-42100 (AlSi7Mg0.3) – Aluguss",
             (2, 0.30, 1.00, 0.20, 12.0, 0.00, 150.0, 290.0, 210.0, 10.0, 71000.0, 460.0, 0.08, -0.098, -0.62, 470.0, 0.12)),
        ]

        custom_upgraded = []
        for name, vals in self._load_custom_fkm_presets():
            v_list = list(vals)
            if len(v_list) == 9:
                v_list.append(5.0)
            if len(v_list) == 10:
                e_m, sfp, efp, b_e, c_e, kp, np_v = _estimate_uml_strain_params(v_list[7], v_list[0])
                v_list.extend([e_m, sfp, efp, b_e, c_e, kp, np_v])
            if len(v_list) == 17:
                # Fehlende Wöhlerlinien- & Bauteilparameter für alte Einträge ergänzen:
                # (nd, k2, slope_idx, ms_idx, m_fkm, deff, rz, kv, ks, jd, jp)
                k1_v = float(v_list[9])
                v_list.extend([1e6, 2.0 * k1_v - 1.0, 0, 0, -1.0, 7.5, 1.0, 1.0, 1.0, 1.0, 1.50])
            custom_upgraded.append((name, tuple(v_list)))

        self._cached_fkm_presets = builtin + custom_upgraded
        return self._cached_fkm_presets


    def _compute_fkm_kd(self, d_eff, mat_idx, state):
        dn, adm, dmax = state["deff_n"], state["ad_m"], state["deff_max"]
        if d_eff <= dn or adm <= 0.0:
            return 1.0
        if mat_idx == 2 and adm < 0:
            return 0.6 if d_eff >= 150.0 else 1.1 * ((d_eff / 7.5) ** -0.2)
        d_clamped = min(d_eff, dmax)
        num = 1.0 - 0.7686 * adm * np.log10(d_clamped / 7.5)
        den = 1.0 - 0.7686 * adm * np.log10(max(dn, 7.5) / 7.5)
        return float(np.clip(num / max(den, 1e-6), 0.4, 1.0))

    def _compute_fkm_temp_factors(self, temp_c, mat_idx):
        """Berechnet statischen (K_T,m) und zyklischen (K_T,D) Temperaturfaktor nach FKM-Richtlinie."""
        if mat_idx == 0:  # Stahl
            if temp_c <= 100.0:
                return 1.0, 1.0
            kt_m = 1.0 - 1.7e-3 * (temp_c - 100.0)
            kt_d = 1.0 - 1.4e-3 * (temp_c - 100.0)
        elif mat_idx == 1:  # Gusseisen
            if temp_c <= 100.0:
                return 1.0, 1.0
            kt_m = 1.0 - 1.5e-3 * (temp_c - 100.0)
            kt_d = 1.0 - 1.2e-3 * (temp_c - 100.0)
        else:  # Aluminium
            if temp_c <= 50.0:
                return 1.0, 1.0
            kt_m = max(1.0 - 4.5e-3 * (temp_c - 50.0), 0.1)
            kt_d = 1.0 - 1.2e-3 * (temp_c - 50.0)
        return float(np.clip(kt_m, 0.1, 1.0)), float(np.clip(kt_d, 0.1, 1.0))

    def _set_active_norm_button(self, norm_code):
        """Hebt den Button der aktiven Berechnungsnorm mit einem grünen Rahmen hervor."""
        self._active_norm_code = norm_code
        active_style = "border: 2px solid #2e7d32; border-radius: 4px; font-weight: bold; padding: 4px 8px;"
        default_style = "padding: 4px 8px;"
        self.btn_fkm_dlg.setStyleSheet(active_style if norm_code == "FKM" else default_style)
        self.btn_dnv_dlg.setStyleSheet(active_style if norm_code == "DNV" else default_style)

    def _update_material_summary_line(self, prefix=""):
        """Aktualisiert die kompakte Info-Zeile im Hauptfenster."""
        sd_eff = self.spin_sd.value() * self.fkm_factor
        k1 = self.spin_k1.value()
        nd = self.spin_nd.value()
        rm = self.spin_rm.value()
        tag = f"{prefix} | " if prefix else f"{self._active_norm_code} | "
        self.lbl_norm_info.setText(
            f"{tag}S_D,zul = {sd_eff:.1f} MPa | k1 = {k1:.2f} | N_D = {nd:.2e} | Rm = {rm:.0f} MPa"
        )

    def _default_part_profile(self, name="Gesamtmodell", cell_ids=None, node_ids=None):
        return {
            "name": name,
            "active": True,
            "cell_ids": cell_ids,
            "node_ids": node_ids,
            "norm_code": "FKM",
            "label": "Standard (FKM)",
            "k1": 5.0,
            "k2": 9.0,
            "slope_mode": "haibach",
            "slope_idx": 0,
            "nd": 1e6,
            "sd_base": 150.0,
            "fkm_factor": 1.0,
            "ms_method": "fkm",
            "ms_idx": 0,
            "m_fkm": 0.30,
            "rm": 500.0,
            "rp02": 355.0,
            "jp": 1.50,
            "fkm_params": {"mat_type": 0, "rz": 1.0, "kv": 1.0, "ks": 1.0, "n_support": 1.0, "jd": 1.0, "auto_n": True},
        }

    def _get_selected_part_index(self):
        if not getattr(self, "parts_data", None):
            return -1
        row = self.table_parts.currentRow()
        return row if 0 <= row < len(self.parts_data) else 0

    def _get_selected_part_indices(self):
        if not getattr(self, "parts_data", None):
            return []
        rows = sorted({idx.row() for idx in self.table_parts.selectedIndexes()})
        valid_rows = [r for r in rows if 0 <= r < len(self.parts_data)]
        if valid_rows:
            return valid_rows
        fallback = self._get_selected_part_index()
        return [fallback] if fallback >= 0 else []

    def _refresh_parts_table(self):
        sel_rows = [idx.row() for idx in self.table_parts.selectedIndexes()]
        cur = self._get_selected_part_index()
        self.table_parts.blockSignals(True)
        self.table_parts.setRowCount(len(self.parts_data))
        for r, p in enumerate(self.parts_data):
            chk = QTableWidgetItem(p["name"])
            chk.setFlags(chk.flags() | Qt.ItemIsUserCheckable)
            chk.setCheckState(Qt.Checked if p.get("active", True) else Qt.Unchecked)
            self.table_parts.setItem(r, 0, chk)
            self.table_parts.setItem(r, 1, QTableWidgetItem(p.get("label", p["norm_code"])))
            fp = p.get("fkm_params", {})
            if p.get("norm_code") == "STRAIN" or fp.get("is_strain", False):
                val_txt = f"σ'f={fp.get('sf_p', 0):.0f} / ε'f={fp.get('ef_p', 0):.2f}"
            else:
                sd_eff = p["sd_base"] * p.get("fkm_factor", 1.0)
                val_txt = f"{sd_eff:.1f} MPa"
            self.table_parts.setItem(r, 2, QTableWidgetItem(val_txt))

        if self.parts_data:
            if sel_rows:
                self.table_parts.clearSelection()
                for r in set(sel_rows):
                    if 0 <= r < len(self.parts_data):
                        for c in range(self.table_parts.columnCount()):
                            self.table_parts.item(r, c).setSelected(True)
            else:
                self.table_parts.selectRow(max(0, min(cur, len(self.parts_data) - 1)))
        self.table_parts.blockSignals(False)

    def _on_part_check_changed(self, item):
        if item.column() != 0:
            return
        row = item.row()
        if 0 <= row < len(self.parts_data):
            self.parts_data[row]["active"] = (item.checkState() == Qt.Checked)
            # Wenn das Pop-up offen ist, 3D-Update bis zum Schließen aufschieben!
            if not getattr(self, "_in_popout_dialog", False):
                self.update_3d_view(self.combo_field.currentText(), keep_camera=True)


    def _on_part_selected(self, row, _col, _prev_r, _prev_c):
        if not (0 <= row < len(self.parts_data)):
            return
        p = self.parts_data[row]
        self.fkm_factor = p.get("fkm_factor", 1.0)
        self.fkm_params = dict(p.get("fkm_params", self.fkm_params))
        self.spin_k1.setValue(p["k1"])
        self.combo_slope_mode.setCurrentIndex(p["slope_idx"])
        self.spin_k2.setValue(p["k2"])
        self.spin_nd.setValue(p["nd"])
        self.spin_sd.setValue(p["sd_base"])
        self.combo_ms_method.setCurrentIndex(p["ms_idx"])
        self.spin_m_fkm.setValue(p["m_fkm"])
        self.spin_rm.setValue(p["rm"])
        self.spin_rp02.setValue(p["rp02"])
        self.spin_jp.setValue(p["jp"])

        self._set_active_norm_button(p["norm_code"])
        self._update_material_summary_line(prefix=f"{p['name']} ({p['norm_code']})")
        self.update_woehler_plot()
        if getattr(self, "active_unit_tensors", None):
            self.update_haigh_plot()

    def _get_fkm_weld_database(self):
        # (FAT_MPa, k1, k2, nd, n_thick_exp)
        return [
            ("FAT 225 – Kerbspannung (r = 1 mm, FKM / IIW)", (225.0, 3.0, 5.0, 5e6, 0.00)),
            ("FAT 160 – Grundwerkstoff / beschliffene Stumpfnaht", (160.0, 3.0, 5.0, 5e6, 0.00)),
            ("FAT 125 – Stumpfnaht beidseitig, 100% ZfP", (125.0, 3.0, 5.0, 5e6, 0.10)),
            ("FAT 112 – Stumpfnaht beidseitig (hohe Güte)", (112.0, 3.0, 5.0, 5e6, 0.10)),
            ("FAT 100 – Strukturspannung (Hot-Spot, Stumpf-/Kehlnaht)", (100.0, 3.0, 5.0, 5e6, 0.20)),
            ("FAT 90 – Strukturspannung (Hot-Spot, lasttragende Kehlnaht)", (90.0, 3.0, 5.0, 5e6, 0.20)),
            ("FAT 80 – Stumpfnaht Standard / T-Stoß durchgeschweißt", (80.0, 3.0, 5.0, 5e6, 0.20)),
            ("FAT 71 – Kreuzstoß / Kehlnaht querbelastet (abgeschrägt)", (71.0, 3.0, 5.0, 5e6, 0.25)),
            ("FAT 63 – Kehlnaht querbelastet / Steifenanschluss", (63.0, 3.0, 5.0, 5e6, 0.25)),
            ("FAT 50 – Überlappstoß / Teilanschluss / Nahtende", (50.0, 3.0, 5.0, 5e6, 0.30)),
            ("FAT 40 – Kehlnaht (Wurzelversagen, einseitig)", (40.0, 3.0, 5.0, 5e6, 0.30)),
            ("FAT 100 (Schub) – Schweißnaht unter Schubbeanspruchung", (100.0, 5.0, 9.0, 1e8, 0.00)),
            ("FAT 80 (Schub) – Kehlnaht unter Schubbeanspruchung", (80.0, 5.0, 9.0, 1e8, 0.00)),
        ]

    def open_fkm_dialog(self):
        mat_presets = self._get_fkm_presets()
        weld_presets = self._get_fkm_weld_database()

        dlg = QDialog(self)
        dlg.setWindowTitle("FKM-Richtlinie: Werkstoff, Schweißnaht & Wöhlerlinie" if self.lang == "de" else "FKM Guideline: Material, Weld & S-N Curve")
        dlg.setMinimumWidth(820)
        dlg.setUpdatesEnabled(False)
        main_vbox = QVBoxLayout(dlg)
        cols_hbox = QHBoxLayout()

        grp_fkm = QGroupBox("FKM-Nachweiskonzept & Parameter" if self.lang == "de" else "FKM Concept & Parameters")
        left_form = QFormLayout(grp_fkm)

        combo_concept = QComboBox()
        combo_concept.addItems([
            "Grundwerkstoff (FKM Kap. 3 / 4)" if self.lang == "de" else "Base Material (FKM Ch. 3 / 4)",
            "Schweißnaht (FKM Kap. 5 – FAT-Klassen)" if self.lang == "de" else "Welded Joint (FKM Ch. 5 – FAT Classes)",
            "Örtliches Dehnungskonzept (Manson-Coffin-Basquin / P_SWT)" if self.lang == "de" else "Local Strain-Life (Manson-Coffin-Basquin / P_SWT)"
        ])
        combo_concept.setCurrentIndex(
            2 if self.fkm_params.get("is_strain", False) else (1 if self.fkm_params.get("is_weld", False) else 0)
        )

        combo_mat = QComboBox()
        combo_mat.addItems(["Stahl", "Gusseisen", "Aluminium"] if self.lang == "de" else ["Steel", "Cast Iron", "Aluminum"])
        combo_mat.setCurrentIndex(self.fkm_params.get("mat_type", 0))

        combo_preset = QComboBox()

        combo_weld_fat = QComboBox()
        for w_lbl, w_data in weld_presets:
            combo_weld_fat.addItem(w_lbl, w_data)
        saved_w_idx = self.fkm_params.get("weld_idx", 6)
        if 0 <= saved_w_idx < combo_weld_fat.count():
            combo_weld_fat.setCurrentIndex(saved_w_idx)

        spin_weld_t = QDoubleSpinBox()
        spin_weld_t.setRange(1.0, 500.0)
        spin_weld_t.setValue(self.fkm_params.get("weld_t", 25.0))
        spin_weld_t.setSuffix(" mm")

        combo_res_stress = QComboBox()
        combo_res_stress.addItems([
            "Hoch (ungeschweißt / hohe Eigenspannung, M=0,00)" if self.lang == "de" else "High residual stress (as-welded, M=0.00)",
            "Mittel (günstige Nahtfolge, M=0,15)" if self.lang == "de" else "Moderate residual stress (M=0.15)",
            "Niedrig (spannungsarm geglüht / PWHT, M=0,30)" if self.lang == "de" else "Low residual stress (PWHT, M=0.30)"
        ])
        combo_res_stress.setCurrentIndex(self.fkm_params.get("weld_res_idx", 0))

        spin_rm_n = QDoubleSpinBox(); spin_rm_n.setRange(100.0, 3000.0); spin_rm_n.setValue(self.fkm_params.get("rm_n", self.spin_rm.value())); spin_rm_n.setSuffix(" MPa")
        spin_rp_n = QDoubleSpinBox(); spin_rp_n.setRange(50.0, 3000.0);  spin_rp_n.setValue(self.fkm_params.get("rp_n", self.spin_rp02.value())); spin_rp_n.setSuffix(" MPa")
        spin_deff = QDoubleSpinBox(); spin_deff.setRange(1.0, 1000.0);   spin_deff.setValue(self.fkm_params.get("deff", 7.5)); spin_deff.setSuffix(" mm")
        spin_temp = QDoubleSpinBox(); spin_temp.setRange(-40.0, 500.0);  spin_temp.setValue(self.fkm_params.get("temp", 20.0)); spin_temp.setSuffix(" °C")
        spin_rz = QDoubleSpinBox();   spin_rz.setRange(0.1, 500.0);      spin_rz.setValue(self.fkm_params.get("rz", 1.0)); spin_rz.setSuffix(" µm")
        spin_kv = QDoubleSpinBox();   spin_kv.setRange(0.5, 2.0);        spin_kv.setSingleStep(0.05); spin_kv.setValue(self.fkm_params.get("kv", 1.0))
        spin_ks = QDoubleSpinBox();   spin_ks.setRange(0.5, 1.2);        spin_ks.setSingleStep(0.05); spin_ks.setValue(self.fkm_params.get("ks", 1.0))

        chk_auto_n = QCheckBox("Knotenweise aus FE-Gradient berechnen" if self.lang == "de" else "Node-wise from FE gradient")
        chk_auto_n.setChecked(self.fkm_params.get("auto_n", True) and (self.base_mesh is not None))
        chk_auto_n.setEnabled(self.base_mesh is not None)

        spin_n = QDoubleSpinBox(); spin_n.setRange(1.0, 3.0); spin_n.setSingleStep(0.02); spin_n.setDecimals(2); spin_n.setValue(self.fkm_params.get("n_support", 1.0))
        spin_n.setEnabled(not chk_auto_n.isChecked())
        spin_jd = QDoubleSpinBox(); spin_jd.setRange(1.0, 3.0); spin_jd.setSingleStep(0.05); spin_jd.setDecimals(2); spin_jd.setValue(self.fkm_params.get("jd", 1.15 if self.fkm_params.get("is_weld", False) else 1.0))
        spin_npl_max = QDoubleSpinBox(); spin_npl_max.setRange(1.0, 2.5); spin_npl_max.setSingleStep(0.05); spin_npl_max.setDecimals(2); spin_npl_max.setValue(self.fkm_params.get("n_pl_max", 1.50))

        left_form.addRow("Nachweiskonzept:" if self.lang == "de" else "Verification Mode:", combo_concept)
        left_form.addRow("Werkstoffgruppe:" if self.lang == "de" else "Material Group:", combo_mat)
        left_form.addRow("Werkstoff-DB (FKM):" if self.lang == "de" else "Material DB (FKM):", combo_preset)
        left_form.addRow("FKM FAT-Klasse:" if self.lang == "de" else "FKM FAT Class:", combo_weld_fat)
        left_form.addRow("Wandstärke t:" if self.lang == "de" else "Wall Thickness t:", spin_weld_t)
        left_form.addRow("Eigenspannungen:" if self.lang == "de" else "Residual Stress:", combo_res_stress)
        left_form.addRow("Zugfestigkeit Rm,N:" if self.lang == "de" else "Tensile Strength Rm,N:", spin_rm_n)
        left_form.addRow("Streckgrenze Rp0,2,N:" if self.lang == "de" else "Yield Strength Rp0.2,N:", spin_rp_n)
        left_form.addRow("Eff. Durchmesser deff:" if self.lang == "de" else "Eff. Diameter deff:", spin_deff)
        left_form.addRow("Bauteiltemperatur T:" if self.lang == "de" else "Component Temp. T:", spin_temp)
        left_form.addRow("Rauheit Rz:" if self.lang == "de" else "Roughness Rz:", spin_rz)
        left_form.addRow("Randschichtfaktor K_V:" if self.lang == "de" else "Surface Layer K_V:", spin_kv)
        left_form.addRow("Schutzschichtfaktor K_S:" if self.lang == "de" else "Coating Factor K_S:", spin_ks)
        left_form.addRow("", chk_auto_n)
        left_form.addRow("Stützzahl n_σ (manuell):" if self.lang == "de" else "Support Factor n_σ (manual):", spin_n)
        left_form.addRow("Sicherheitsfaktor j_D:" if self.lang == "de" else "Safety Factor j_D:", spin_jd)
        left_form.addRow("Max. plast. Stützzahl K_p:" if self.lang == "de" else "Max. Plastic Factor K_p:", spin_npl_max)
        grp_sn = QGroupBox()
        right_form = QFormLayout(grp_sn)
        was_dnv = (getattr(self, "_active_norm_code", "FKM") == "DNV")

        dlg_k1 = QDoubleSpinBox(); dlg_k1.setRange(1.0, 25.0); dlg_k1.setDecimals(2); dlg_k1.setValue(5.0 if was_dnv else self.spin_k1.value())
        dlg_nd = QDoubleSpinBox(); dlg_nd.setRange(1e4, 1e9); dlg_nd.setDecimals(0); dlg_nd.setValue(1e6 if was_dnv else self.spin_nd.value())
        dlg_sd = QDoubleSpinBox(); dlg_sd.setRange(1.0, 2000.0); dlg_sd.setSuffix(" MPa")
        dlg_sd.setValue(float(self.fkm_params.get("sd_base_saved", 150.0)) if was_dnv else self.spin_sd.value())

        dlg_slope = QComboBox(); dlg_slope.addItems(self.tr_txt("slope_modes")); dlg_slope.setCurrentIndex(0 if was_dnv else self.combo_slope_mode.currentIndex())
        dlg_k2 = QDoubleSpinBox(); dlg_k2.setRange(1.0, 50.0); dlg_k2.setDecimals(2); dlg_k2.setValue(9.0 if was_dnv else self.spin_k2.value())

        dlg_ms = QComboBox()
        ms_items = list(self.tr_txt("ms_methods"))
        if "DNVGL-ST-0361" not in ms_items:
            ms_items.append("DNVGL-ST-0361")
        dlg_ms.addItems(ms_items)
        dlg_ms.setCurrentIndex(0 if was_dnv else self.combo_ms_method.currentIndex())

        dlg_m_fkm = QDoubleSpinBox(); dlg_m_fkm.setRange(0.0, 1.0); dlg_m_fkm.setSingleStep(0.05); dlg_m_fkm.setDecimals(2); dlg_m_fkm.setValue(self.spin_m_fkm.value())
        dlg_jp = QDoubleSpinBox(); dlg_jp.setRange(1.0, 5.0); dlg_jp.setSingleStep(0.05); dlg_jp.setDecimals(2); dlg_jp.setValue(self.spin_jp.value())

        dlg_emod = QDoubleSpinBox(); dlg_emod.setRange(1e4, 5e5); dlg_emod.setSuffix(" MPa"); dlg_emod.setValue(self.fkm_params.get("e_mod", 210000.0))
        dlg_sfp = QDoubleSpinBox();  dlg_sfp.setRange(50.0, 5000.0); dlg_sfp.setSuffix(" MPa"); dlg_sfp.setValue(self.fkm_params.get("sf_p", 900.0))
        dlg_efp = QDoubleSpinBox();  dlg_efp.setRange(0.001, 5.0); dlg_efp.setDecimals(3); dlg_efp.setSingleStep(0.05); dlg_efp.setValue(self.fkm_params.get("ef_p", 0.59))
        dlg_b = QDoubleSpinBox();    dlg_b.setRange(-0.5, -0.01); dlg_b.setDecimals(4); dlg_b.setSingleStep(0.005); dlg_b.setValue(self.fkm_params.get("b_exp", -0.087))
        dlg_c = QDoubleSpinBox();    dlg_c.setRange(-1.5, -0.1);  dlg_c.setDecimals(4); dlg_c.setSingleStep(0.01);  dlg_c.setValue(self.fkm_params.get("c_exp", -0.58))
        dlg_kp = QDoubleSpinBox();   dlg_kp.setRange(50.0, 5000.0); dlg_kp.setSuffix(" MPa"); dlg_kp.setValue(self.fkm_params.get("k_p", 990.0))
        dlg_np = QDoubleSpinBox();   dlg_np.setRange(0.01, 0.5);   dlg_np.setDecimals(3); dlg_np.setSingleStep(0.01); dlg_np.setValue(self.fkm_params.get("n_p", 0.15))

        btn_est_uml = QPushButton("Aus Rm & Werkstoff abschätzen (UML)" if self.lang == "de" else "Estimate from Rm (UML)")
        def _fill_uml():
            e_m, sfp, efp, b_e, c_e, kp, np_v = _estimate_uml_strain_params(spin_rm_n.value(), combo_mat.currentIndex())
            for w, v in ((dlg_emod, e_m), (dlg_sfp, sfp), (dlg_efp, efp), (dlg_b, b_e), (dlg_c, c_e), (dlg_kp, kp), (dlg_np, np_v)):
                w.setValue(v)
        btn_est_uml.clicked.connect(_fill_uml)

        right_form.addRow(self.tr_txt("lbl_k1"), dlg_k1)
        right_form.addRow(self.tr_txt("lbl_sd"), dlg_sd)
        right_form.addRow(self.tr_txt("lbl_slope_mode"), dlg_slope)
        right_form.addRow(self.tr_txt("lbl_k2"), dlg_k2)
        right_form.addRow(self.tr_txt("lbl_ms_method"), dlg_ms)
        right_form.addRow(self.tr_txt("lbl_m_fkm"), dlg_m_fkm)

        for lbl_txt, wid in (
            ("E-Modul E:", dlg_emod), ("Schwingfestigkeitskoeff. σ'f:", dlg_sfp),
            ("Schwingduktilitätskoeff. ε'f:", dlg_efp), ("Schwingfestigkeitsexp. b:", dlg_b),
            ("Schwingduktilitätsexp. c:", dlg_c), ("Zykl. Verfestigung K':", dlg_kp),
            ("Zykl. Exponent n':", dlg_np), ("", btn_est_uml),
        ):
            right_form.addRow(lbl_txt, wid)

        right_form.addRow(self.tr_txt("lbl_nd"), dlg_nd)
        right_form.addRow("Stat. Sicherheit j_p:" if self.lang == "de" else "Static Safety j_p:", dlg_jp)

        cols_hbox.addWidget(grp_fkm, stretch=1)
        cols_hbox.addWidget(grp_sn, stretch=1)
        main_vbox.addLayout(cols_hbox)

        lbl_preview = QLabel()
        lbl_preview.setStyleSheet("font-weight: bold; padding-top: 6px; color: #1f4e78;")
        main_vbox.addWidget(lbl_preview)
        state = {
            "fw": self.fkm_params.get("fw", 0.45), "am": self.fkm_params.get("am", 0.35),
            "bm": self.fkm_params.get("bm", -0.10), "deff_n": self.fkm_params.get("deff_n", 40.0),
            "ad_m": self.fkm_params.get("ad_m", 0.15), "deff_max": self.fkm_params.get("deff_max", 250.0),
            "k1": self.fkm_params.get("k1", self.spin_k1.value()),
        }

        base_widgets = (combo_preset, spin_deff, spin_rz, spin_kv, spin_ks, chk_auto_n, spin_n, spin_npl_max)
        weld_widgets = (combo_weld_fat, spin_weld_t, combo_res_stress)
        sn_stress_widgets = (dlg_k1, dlg_sd, dlg_slope, dlg_k2, dlg_ms, dlg_m_fkm)
        sn_strain_widgets = (dlg_emod, dlg_sfp, dlg_efp, dlg_b, dlg_c, dlg_kp, dlg_np, btn_est_uml)

        def _toggle_concept_rows():
            idx_c = combo_concept.currentIndex()
            is_weld = (idx_c == 1)
            is_strain = (idx_c == 2)
            grp_sn.setTitle(
                ("Dehnungswöhlerlinie (Manson-Coffin-Basquin)" if self.lang == "de" else "Strain-Life Curve (Manson-Coffin-Basquin)") if is_strain
                else (("Schweißnaht-Wöhlerlinie (FAT) & Mittelspannung" if self.lang == "de" else "Weld S-N Curve (FAT) & Mean Stress") if is_weld
                      else ("Wöhlerlinie & Mittelspannung" if self.lang == "de" else "S-N Curve & Mean Stress"))
            )
            for w in base_widgets:
                w.setVisible(not is_weld)
                if left_form.labelForField(w): left_form.labelForField(w).setVisible(not is_weld)
            for w in weld_widgets:
                w.setVisible(is_weld)
                if left_form.labelForField(w): left_form.labelForField(w).setVisible(is_weld)
            for w in sn_stress_widgets:
                w.setVisible(not is_strain)
                if right_form.labelForField(w): right_form.labelForField(w).setVisible(not is_strain)
            for w in sn_strain_widgets:
                w.setVisible(is_strain)
                if right_form.labelForField(w): right_form.labelForField(w).setVisible(is_strain)

        def _on_concept_changed():
            _toggle_concept_rows()
            if combo_concept.currentIndex() == 1:
                if spin_jd.value() < 1.15:
                    spin_jd.setValue(1.15)
                _on_weld_changed()
            else:
                _recalc()

        def _on_weld_changed():
            if combo_concept.currentIndex() != 1:
                return
            w_data = combo_weld_fat.currentData()
            if not w_data:
                return
            fat_val, k1_w, k2_w, nd_w, n_exp = w_data
            t_w = spin_weld_t.value()
            ft = ((25.0 / t_w) ** n_exp) if (t_w > 25.0 and n_exp > 0.0) else 1.0
            sd_amp = 0.5 * fat_val * ((2e6 / nd_w) ** (1.0 / k1_w)) * ft
            res_idx = combo_res_stress.currentIndex()
            m_w = [0.0, 0.15, 0.30][res_idx]
            for w, val in ((dlg_k1, k1_w), (dlg_k2, k2_w), (dlg_nd, nd_w), (dlg_sd, sd_amp), (dlg_m_fkm, m_w)):
                w.blockSignals(True); w.setValue(val); w.blockSignals(False)
            dlg_slope.blockSignals(True); dlg_slope.setCurrentIndex(1); dlg_slope.blockSignals(False)
            dlg_ms.blockSignals(True); dlg_ms.setCurrentIndex(2 if res_idx == 0 else 0); dlg_ms.blockSignals(False)
            _recalc()

        def _update_sn_ui_states():
            s_idx = dlg_slope.currentIndex()
            if s_idx == 0:
                dlg_k2.blockSignals(True); dlg_k2.setValue(2.0 * dlg_k1.value() - 1.0); dlg_k2.blockSignals(False); dlg_k2.setEnabled(False)
            elif s_idx == 1:
                dlg_k2.setEnabled(True)
            else:
                dlg_k2.setEnabled(False)
            dlg_m_fkm.setEnabled(dlg_ms.currentIndex() in (0, 3))

        def _populate_presets(select_name=""):
            m_i = combo_mat.currentIndex()
            combo_preset.blockSignals(True); combo_preset.clear()
            for label, data in mat_presets:
                if data is None:
                    combo_preset.addItem(label, None)
                elif data[0] == m_i:
                    combo_preset.addItem(label, data)
            if select_name and not select_name.startswith("--") and combo_preset.findText(select_name) >= 0:
                combo_preset.setCurrentText(select_name)
            else:
                combo_preset.setCurrentIndex(0)
            combo_preset.blockSignals(False)

        def _on_preset(idx):
            data = combo_preset.itemData(idx)
            if data is None:
                if combo_concept.currentIndex() == 2:
                    _fill_uml()
                _recalc(True)
                return

            m_i, fw, am, bm, dn, adm, dmax, rm_d, rp_d, k1_d, e_m, sfp, efp, b_e, c_e, kp, np_v, *extra = data
            state.update({"fw": fw, "am": am, "bm": bm, "deff_n": dn, "ad_m": adm, "deff_max": dmax, "k1": k1_d})
            for w, val in ((spin_rm_n, rm_d), (spin_rp_n, rp_d), (dlg_k1, k1_d)):
                w.blockSignals(True)
                w.setValue(val)
                w.blockSignals(False)

            if len(extra) >= 11:
                nd_d, k2_d, sl_idx, ms_idx, m_d, deff_d, rz_d, kv_d, ks_d, jd_d, jp_d = extra[:11]
                for w, val in (
                    (spin_deff, deff_d), (spin_rz, rz_d), (spin_kv, kv_d), (spin_ks, ks_d),
                    (spin_jd, jd_d), (dlg_jp, jp_d), (dlg_nd, nd_d), (dlg_k2, k2_d)
                ):
                    w.blockSignals(True)
                    w.setValue(val)
                    w.blockSignals(False)
                dlg_slope.blockSignals(True); dlg_slope.setCurrentIndex(int(sl_idx)); dlg_slope.blockSignals(False)
                dlg_ms.blockSignals(True); dlg_ms.setCurrentIndex(int(ms_idx)); dlg_ms.blockSignals(False)
                if m_d >= 0.0:
                    dlg_m_fkm.blockSignals(True); dlg_m_fkm.setValue(m_d); dlg_m_fkm.blockSignals(False)
            else:
                dlg_nd.setValue(1e6); dlg_slope.setCurrentIndex(0); dlg_ms.setCurrentIndex(0)

            for w, v in ((dlg_emod, e_m), (dlg_sfp, sfp), (dlg_efp, efp), (dlg_b, b_e), (dlg_c, c_e), (dlg_kp, kp), (dlg_np, np_v)):
                w.blockSignals(True); w.setValue(v); w.blockSignals(False)
            _recalc(True)

        def _on_mat_changed():
            _populate_presets()
            if combo_concept.currentIndex() == 2 and combo_preset.currentData() is None:
                _fill_uml()
            _recalc(True)

        def _recalc(update_from_db=True):
            _update_sn_ui_states()
            m_i = combo_mat.currentIndex()
            kt_m, kt_d = self._compute_fkm_temp_factors(spin_temp.value(), m_i)
            spin_n.setEnabled(not chk_auto_n.isChecked())
            is_manual = (combo_preset.currentData() is None)
            if is_manual:
                defs = [(0.45, 0.35, -0.10, 40.0, 0.15, 250.0), (0.34, 0.35, 0.08, 60.0, 0.15, 500.0), (0.30, 1.00, -0.04, 12.0, 0.00, 150.0)]
                state.update(dict(zip(("fw", "am", "bm", "deff_n", "ad_m", "deff_max"), defs[m_i])))
            kd = self._compute_fkm_kd(spin_deff.value(), m_i, state)
            rm, rp = spin_rm_n.value() * kd * kt_m, spin_rp_n.value() * kd * kt_m
            rz = spin_rz.value()
            a_r, rm_min = [(0.22, 400.0), (0.06, 400.0), (0.22, 133.0)][m_i]
            k_r = 1.0 if rz <= 1.0 else float(np.clip(1.0 - a_r * np.log10(rz) * np.log10(2.0 * max(rm, rm_min) / rm_min), 0.2, 1.0))

            n_eff = spin_n.value()
            n_tag = f"n={n_eff:.2f}"
            if chk_auto_n.isChecked() and self.base_mesh is not None:
                if "FKM_Gradient_G" in self.base_mesh.point_data:
                    res = self._compute_nodal_support_factor(mat_idx=m_i, rm_override=rm, force_recompute=False)
                    if res is not None:
                        n_arr, _ = res
                        if self.analysis_done and "Damage_D" in self.base_mesh.point_data:
                            h_idx = int(np.argmax(self.base_mesh.point_data["Damage_D"]))
                        else:
                            s_fields = [k for k in self.base_mesh.point_data.keys() if k.startswith("Step_") and k.endswith("_S_Mises")]
                            h_idx = int(np.argmax(self.base_mesh.point_data[max(s_fields, key=lambda k: float(np.max(self.base_mesh.point_data[k])))]))
                        n_eff = float(n_arr[h_idx])
                        n_tag = f"n(Hotspot)={n_eff:.2f}"
                else:
                    n_tag = "n=FE (wird bei Berechnung ermittelt)" if self.lang == "de" else "n=FE (computed on run)"

            f_tot = (k_r * spin_kv.value() * spin_ks.value() * n_eff) / spin_jd.value()
            if combo_concept.currentIndex() == 2:
                e_m, sfp, efp, b_e, c_e, n_ref = dlg_emod.value(), dlg_sfp.value(), dlg_efp.value(), dlg_b.value(), dlg_c.value(), dlg_nd.value()
                eps_tot_pct = ((sfp / e_m) * ((2.0 * n_ref) ** b_e) + efp * ((2.0 * n_ref) ** c_e)) * f_tot * 100.0
                lbl_preview.setText(f"SWT: E={e_m:.0f} MPa, σ'f={sfp:.0f} MPa, ε'f={efp:.3f} | KR={k_r:.2f}, {n_tag}, jD={spin_jd.value():.2f} -> f_tot={f_tot:.2f} | ε_zul(N_D)={eps_tot_pct:.3f}%")
                return f_tot, rm, rp, dlg_sd.value(), dlg_m_fkm.value(), kd, kt_m, kt_d

            # S_D und M nur dann aus der DB überschreiben, wenn update_from_db=True ist!
            if update_from_db and not is_manual and combo_concept.currentIndex() == 0:
                if state["fw"] < 0:
                    sd_base = abs(state["fw"])
                else:
                    sd_base = state["fw"] * spin_rm_n.value() * kd * kt_d
                m_fkm = max(state["am"] * rm * 1e-3 + state["bm"], 0.0)
                for w, val in ((dlg_sd, sd_base), (dlg_m_fkm, round(m_fkm, 2))):
                    w.blockSignals(True); w.setValue(val); w.blockSignals(False)
            else:
                sd_base, m_fkm = dlg_sd.value(), dlg_m_fkm.value()

            lbl_preview.setText(f"Rm={rm:.0f} MPa | Rp0,2={rp:.0f} MPa | Kd={kd:.2f} | KT,D={kt_d:.2f} | KR={k_r:.2f} | {n_tag} -> SD,zul={sd_base * f_tot:.1f} MPa | Kp={spin_npl_max.value():.2f}")
            return f_tot, rm, rp, sd_base, m_fkm, kd, kt_m, kt_d

        _populate_presets(select_name=self.fkm_params.get("preset_name", ""))
        cur_data = combo_preset.currentData()
        if cur_data is not None:
            m_i, fw, am, bm, dn, adm, dmax, rm_d, rp_d, k1_d, *_ = cur_data
            state.update({"fw": fw, "am": am, "bm": bm, "deff_n": dn, "ad_m": adm, "deff_max": dmax, "k1": k1_d})
            if fw < 0:
                dlg_sd.blockSignals(True)
                dlg_sd.setValue(abs(fw))
                dlg_sd.blockSignals(False)
        _toggle_concept_rows()

        combo_concept.currentIndexChanged.connect(_on_concept_changed)
        combo_weld_fat.currentIndexChanged.connect(_on_weld_changed)
        spin_weld_t.valueChanged.connect(_on_weld_changed)
        combo_res_stress.currentIndexChanged.connect(_on_weld_changed)
        combo_mat.currentIndexChanged.connect(_on_mat_changed)
        combo_preset.currentIndexChanged.connect(_on_preset)

        for w in (spin_rm_n, spin_deff, spin_temp):
            w.valueChanged.connect(lambda _: _recalc(True))

        for w in (chk_auto_n, spin_rp_n, spin_rz, spin_kv, spin_ks, spin_n, spin_jd, spin_npl_max,
                  dlg_k1, dlg_nd, dlg_sd, dlg_slope, dlg_k2, dlg_ms, dlg_m_fkm, dlg_jp,
                  dlg_emod, dlg_sfp, dlg_efp, dlg_b, dlg_c, dlg_kp, dlg_np):
            sig = w.stateChanged if isinstance(w, QCheckBox) else (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged)
            sig.connect(lambda _: _recalc(False))

        btn_row = QHBoxLayout()
        btn_add_mat = QPushButton("Aktuelle Werte als Werkstoff speichern..." if self.lang == "de" else "Save current values as material...")

        def _save_new_material():
            current_preset = combo_preset.currentText()
            default_name = "" if combo_preset.currentData() is None else current_preset

            name, ok = QInputDialog.getText(
                dlg,
                "Werkstoff speichern" if self.lang == "de" else "Save Material",
                "Werkstoffbezeichnung:" if self.lang == "de" else "Material Name:",
                text=default_name
            )
            name = name.strip()
            if not ok or not name:
                return

            m_i = combo_mat.currentIndex()
            rm_val, rp_val = spin_rm_n.value(), spin_rp_n.value()
            # Negativer Wert signalisiert: S_D ist direkt in MPa gespeichert (kein fw * Kd nötig)
            fw_val = -float(dlg_sd.value())
            new_tuple = (
                m_i, fw_val, state["am"], state["bm"], state["deff_n"], state["ad_m"], state["deff_max"],
                rm_val, rp_val, dlg_k1.value(),
                dlg_emod.value(), dlg_sfp.value(), dlg_efp.value(), dlg_b.value(), dlg_c.value(), dlg_kp.value(), dlg_np.value(),
                dlg_nd.value(), dlg_k2.value(), dlg_slope.currentIndex(), dlg_ms.currentIndex(), dlg_m_fkm.value(),
                spin_deff.value(), spin_rz.value(), spin_kv.value(), spin_ks.value(), spin_jd.value(), dlg_jp.value()
            )

            self._save_custom_fkm_preset(name, new_tuple)
            nonlocal mat_presets
            mat_presets = self._get_fkm_presets()
            _populate_presets(select_name=name); _recalc(False)

        btn_add_mat.clicked.connect(_save_new_material)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept); buttons.rejected.connect(dlg.reject)
        btn_row.addWidget(btn_add_mat); btn_row.addStretch(); btn_row.addWidget(buttons)
        main_vbox.addLayout(btn_row)

        _recalc(False)
        dlg.setUpdatesEnabled(True)
        if dlg.exec() == QDialog.Accepted:
            f_tot, rm, rp, sd_base, m_fkm, kd, kt_m, kt_d = _recalc(False)
            is_weld, is_strain = (combo_concept.currentIndex() == 1), (combo_concept.currentIndex() == 2)
            self.fkm_factor = f_tot
            if is_weld: self.combo_stress_hyp.setCurrentIndex(2)
            self.spin_k1.setValue(dlg_k1.value()); self.combo_slope_mode.setCurrentIndex(dlg_slope.currentIndex())
            self.spin_k2.setValue(dlg_k2.value()); self.spin_nd.setValue(dlg_nd.value()); self.spin_sd.setValue(sd_base)
            self.combo_ms_method.setCurrentIndex(dlg_ms.currentIndex()); self.spin_m_fkm.setValue(dlg_m_fkm.value())
            self.spin_rm.setValue(rm); self.spin_rp02.setValue(rp); self.spin_jp.setValue(dlg_jp.value())

            self.fkm_params = {
                "is_weld": is_weld, "weld_idx": combo_weld_fat.currentIndex(),
                "e_mod": dlg_emod.value(), "sf_p": dlg_sfp.value(), "ef_p": dlg_efp.value(),
                "b_exp": dlg_b.value(), "c_exp": dlg_c.value(), "k_p": dlg_kp.value(), "n_p": dlg_np.value(),
                "weld_t": spin_weld_t.value(), "weld_res_idx": combo_res_stress.currentIndex(),
                "preset_name": combo_preset.currentText(), "mat_type": combo_mat.currentIndex(),
                "rm_n": spin_rm_n.value(), "rp_n": spin_rp_n.value(), "deff": spin_deff.value(),
                "temp": spin_temp.value(), "kd": kd, "kt_m": kt_m, "kt_d": kt_d,
                "rz": spin_rz.value(), "kv": spin_kv.value(), "ks": spin_ks.value(),
                "n_support": spin_n.value(), "jd": spin_jd.value(), "n_pl_max": 1.0 if is_weld else spin_npl_max.value(),
                "sd_base_saved": sd_base, "auto_n": (chk_auto_n.isChecked() and not is_weld), "is_strain": is_strain, **state
            }

            if self.base_mesh is not None:
                if chk_auto_n.isChecked() and not is_weld:
                    res_n = self._compute_nodal_support_factor(mat_idx=combo_mat.currentIndex(), rm_override=rm)
                    if res_n is not None: self.base_mesh.point_data["FKM_Support_Factor_n"] = res_n[0]
                else:
                    self.base_mesh.point_data["FKM_Support_Factor_n"] = np.full(self.base_mesh.n_points, 1.0 if is_weld else spin_n.value(), dtype=float)
                self._refresh_field_dropdown(); self.combo_field.setCurrentText("FKM_Support_Factor_n")

            w_data = combo_weld_fat.currentData() or (80.0, 3.0, 5.0, 5e6, 0.20)
            s_prefix, w_prefix = ("Dehnung SWT" if self.lang == "de" else "Strain SWT"), ("FKM-Naht" if self.lang == "de" else "FKM-Weld")
            m_lbl = "FKM (Manuell)" if self.lang == "de" else "FKM (Manual)"
            mat_short = combo_preset.currentText()[:24] if combo_preset.currentData() else ""
            s_db_name = f"SWT: {mat_short}" if mat_short else f"SWT (σ'f={dlg_sfp.value():.0f}, ε'f={dlg_efp.value():.2f})"
            part_lbl = s_db_name if is_strain else (f"{w_prefix} FAT {w_data:g}" if is_weld else (mat_short or m_lbl))

            sel_indices = self._get_selected_part_indices()
            for p_idx in sel_indices:
                self.parts_data[p_idx].update({
                    "norm_code": "STRAIN" if is_strain else "FKM", "label": part_lbl,
                    "k1": dlg_k1.value(), "k2": dlg_k2.value(), "slope_mode": self._get_slope_mode_key(), "slope_idx": dlg_slope.currentIndex(),
                    "nd": dlg_nd.value(), "sd_base": sd_base, "fkm_factor": f_tot, "ms_method": self._get_ms_method_key(), "ms_idx": dlg_ms.currentIndex(),
                    "m_fkm": dlg_m_fkm.value(), "rm": rm, "rp02": rp, "jp": dlg_jp.value(), "fkm_params": dict(self.fkm_params),
                })
            if sel_indices:
                self._refresh_parts_table()

            self._set_active_norm_button("FKM")

            if is_strain:
                self._update_material_summary_line(prefix=f"{s_prefix} (E={dlg_emod.value():.0f} MPa, σ'f={dlg_sfp.value():.0f} MPa)")
            elif is_weld:
                self._update_material_summary_line(prefix=f"{w_prefix} FAT {w_data:g} (t={spin_weld_t.value():g} mm)")
            else:
                self._update_material_summary_line(prefix=f"FKM ({'n=FE' if chk_auto_n.isChecked() else f'n={spin_n.value():.2f}'}, T={spin_temp.value():g}°C)")

            self.update_woehler_plot()
            if getattr(self, "active_unit_tensors", None):
                self.update_haigh_plot()


    def _get_dnv_database(self):
        # (m1, m2, nd, log_a1, k_exp, Beschreibung DE, Beschreibung EN)
        return {
            "In Air": {
                "B1": (4.0, 5.0, 1e7, 15.117, 0.00, "Grundwerkstoff / beschliffene Naht", "Base material / ground weld"),
                "B2": (4.0, 5.0, 1e7, 14.885, 0.00, "Grundwerkstoff (brenngeschnitten)", "Base material (flame cut)"),
                "C":  (3.0, 5.0, 1e7, 12.592, 0.15, "Stumpfnaht beschliffen / Längsnaht", "Flush ground butt weld / long. weld"),
                "C1": (3.0, 5.0, 1e7, 12.449, 0.15, "Stumpfnaht einseitig (wurzelgeprüft)", "Single-sided butt weld (NDT)"),
                "C2": (3.0, 5.0, 1e7, 12.301, 0.15, "Stumpfnaht beidseitig (hohe Güte)", "Double-sided butt weld (high quality)"),
                "D":  (3.0, 5.0, 1e7, 12.164, 0.20, "Stumpfnaht beidseitig / T-Stoß", "Double-sided butt weld / T-joint"),
                "E":  (3.0, 5.0, 1e7, 12.010, 0.20, "Stumpfnaht auf Badsicherung", "Butt weld on backing strip"),
                "F":  (3.0, 5.0, 1e7, 11.855, 0.25, "Kehlnaht querbelastet / Steife", "Transverse fillet weld / stiffener"),
                "F1": (3.0, 5.0, 1e7, 11.699, 0.25, "Kreuzstoß / Kehlnaht (hohe Kerbe)", "Cruciform joint / fillet weld"),
                "F3": (3.0, 5.0, 1e7, 11.546, 0.25, "Überlappstoß / Teilanschluss", "Lap joint / partial penetration"),
                "G":  (3.0, 5.0, 1e7, 11.398, 0.25, "Nahtende / Knotenblech-Auslauf", "Weld end / gusset plate termination"),
                "W1": (3.0, 5.0, 1e7, 11.261, 0.25, "Kehlnaht (Wurzelversagen)", "Fillet weld (weld root failure)"),
                "W2": (3.0, 5.0, 1e7, 11.107, 0.25, "Kehlnaht (einseitig, geringere Güte)", "Single fillet weld (lower quality)"),
                "W3": (3.0, 5.0, 1e7, 10.970, 0.25, "Kehlnaht (schlecht zugänglich)", "Fillet weld (poor accessibility)"),
            },
            "Seawater (CP)": {
                "B1": (4.0, 5.0, 1e6, 14.917, 0.00, "Grundwerkstoff (kath. Schutz)", "Base material (cathodic protection)"),
                "C":  (3.0, 5.0, 1e6, 12.192, 0.15, "Stumpfnaht beschliffen (kath. Schutz)", "Ground butt weld (CP)"),
                "D":  (3.0, 5.0, 1e6, 11.764, 0.20, "Stumpfnaht beidseitig (kath. Schutz)", "Double-sided butt weld (CP)"),
                "E":  (3.0, 5.0, 1e6, 11.610, 0.20, "Stumpfnaht Badsicherung (kath. Schutz)", "Backing strip butt weld (CP)"),
                "F":  (3.0, 5.0, 1e6, 11.455, 0.25, "Kehlnaht querbelastet (kath. Schutz)", "Transverse fillet weld (CP)"),
                "W3": (3.0, 5.0, 1e6, 10.570, 0.25, "Kehlnaht schlecht zugänglich (CP)", "Fillet weld poor access (CP)"),
            },
            "Free Corrosion": {
                "B1": (3.0, 3.0, 1e7, 12.436, 0.00, "Grundwerkstoff (freie Korrosion)", "Base material (free corrosion)"),
                "C":  (3.0, 3.0, 1e7, 12.115, 0.15, "Stumpfnaht beschliffen (Korrosion)", "Ground butt weld (free corrosion)"),
                "D":  (3.0, 3.0, 1e7, 11.687, 0.20, "Stumpfnaht beidseitig (Korrosion)", "Double-sided butt weld (corrosion)"),
                "E":  (3.0, 3.0, 1e7, 11.533, 0.20, "Stumpfnaht Badsicherung (Korrosion)", "Backing strip weld (corrosion)"),
                "F":  (3.0, 3.0, 1e7, 11.378, 0.25, "Kehlnaht querbelastet (Korrosion)", "Transverse fillet weld (corrosion)"),
                "W3": (3.0, 3.0, 1e7, 10.493, 0.25, "Kehlnaht schlecht zugänglich (Korr.)", "Fillet weld poor access (corr.)"),
            }
        }


    def open_dnv_dialog(self):
        dnv_db = self._get_dnv_database()

        dlg = QDialog(self)
        dlg.setWindowTitle("DNV-RP-C203 Wöhlerkurven & Werkstoff" if self.lang == "de" else "DNV-RP-C203 S-N Curves & Material")
        dlg.setMinimumWidth(780)
        main_vbox = QVBoxLayout(dlg)
        cols_hbox = QHBoxLayout()

        # --- LINKE SPALTE: DNV Detailkategorie ---
        grp_dnv = QGroupBox("DNV-RP-C203 Detailkategorie" if self.lang == "de" else "DNV-RP-C203 Detail Category")
        left_form = QFormLayout(grp_dnv)

        combo_env = QComboBox()
        combo_env.addItems(list(dnv_db.keys()))
        combo_cat = QComboBox()

        spin_thick = QDoubleSpinBox()
        spin_thick.setRange(1.0, 500.0)
        spin_thick.setValue(25.0)
        spin_thick.setSuffix(" mm")

        combo_dff = QComboBox()
        dff_options = [
            ("1,0 (Standard / inspizierbar)" if self.lang == "de" else "1.0 (Standard / accessible)", 1.0),
            ("2,0 (Normal / erschwert zugänglich)" if self.lang == "de" else "2.0 (Normal / limited access)", 2.0),
            ("3,0 (Nicht inspizierbar / kritisch)" if self.lang == "de" else "3.0 (Non-accessible / critical)", 3.0),
            ("10,0 (Extrem kritisch / Unterwasser)" if self.lang == "de" else "10.0 (Highly critical / subsea)", 10.0),
        ]
        for label, val in dff_options:
            combo_dff.addItem(label, val)

        chk_no_ms = QCheckBox("Mittelspannung deaktivieren (Schweißnaht)" if self.lang == "de" else "Disable mean stress (weld)")
        chk_no_ms.setChecked(True)

        left_form.addRow("Umgebung:" if self.lang == "de" else "Environment:", combo_env)
        left_form.addRow("Detailkategorie:" if self.lang == "de" else "Detail Category:", combo_cat)
        left_form.addRow("Wandstärke t:" if self.lang == "de" else "Thickness t:", spin_thick)
        left_form.addRow("Design Fatigue Factor (DFF):" if self.lang == "de" else "Design Fatigue Factor (DFF):", combo_dff)
        left_form.addRow(chk_no_ms)

        # --- RECHTE SPALTE: Wöhlerlinie, Mittelspannung & Statik ---
        grp_sn = QGroupBox("Wöhlerlinie & Mittelspannung" if self.lang == "de" else "S-N Curve & Mean Stress")
        right_form = QFormLayout(grp_sn)

        dlg_k1 = QDoubleSpinBox()
        dlg_k1.setRange(1.0, 25.0)
        dlg_k1.setDecimals(2)
        dlg_k1.setValue(3.0)

        dlg_nd = QDoubleSpinBox()
        dlg_nd.setRange(1e4, 1e9)
        dlg_nd.setDecimals(0)
        dlg_nd.setValue(1e7)

        dlg_sd = QDoubleSpinBox()
        dlg_sd.setRange(1.0, 2000.0)
        dlg_sd.setSuffix(" MPa")
        dlg_sd.setValue(50.0)

        dlg_slope = QComboBox()
        dlg_slope.addItems(self.tr_txt("slope_modes"))
        dlg_slope.setCurrentIndex(1)

        dlg_k2 = QDoubleSpinBox()
        dlg_k2.setRange(1.0, 50.0)
        dlg_k2.setDecimals(2)
        dlg_k2.setValue(5.0)

        dlg_ms = QComboBox()
        ms_items = list(self.tr_txt("ms_methods"))
        if "DNVGL-ST-0361" not in ms_items:
            ms_items.append("DNVGL-ST-0361")
        dlg_ms.addItems(ms_items)
        dlg_ms.setCurrentIndex(2)

        dlg_m_fkm = QDoubleSpinBox()
        dlg_m_fkm.setRange(0.0, 1.0)
        dlg_m_fkm.setSingleStep(0.05)
        dlg_m_fkm.setDecimals(2)
        dlg_m_fkm.setValue(self.spin_m_fkm.value())

        dlg_rm = QDoubleSpinBox()
        dlg_rm.setRange(100.0, 3000.0)
        dlg_rm.setSuffix(" MPa")
        dlg_rm.setValue(self.spin_rm.value())

        dlg_rp02 = QDoubleSpinBox()
        dlg_rp02.setRange(50.0, 3000.0)
        dlg_rp02.setSuffix(" MPa")
        dlg_rp02.setValue(self.spin_rp02.value())

        dlg_jp = QDoubleSpinBox()
        dlg_jp.setRange(1.0, 5.0)
        dlg_jp.setSingleStep(0.05)
        dlg_jp.setDecimals(2)
        dlg_jp.setValue(self.spin_jp.value())

        dlg_m_fkm = QDoubleSpinBox()
        dlg_m_fkm.setRange(0.0, 1.0)
        dlg_m_fkm.setSingleStep(0.05)
        dlg_m_fkm.setDecimals(2)
        dlg_m_fkm.setValue(self.spin_m_fkm.value())

        dlg_jp = QDoubleSpinBox()
        dlg_jp.setRange(1.0, 5.0)
        dlg_jp.setSingleStep(0.05)
        dlg_jp.setDecimals(2)
        dlg_jp.setValue(self.spin_jp.value())

        right_form.addRow(self.tr_txt("lbl_k1"), dlg_k1)
        right_form.addRow(self.tr_txt("lbl_nd"), dlg_nd)
        right_form.addRow(self.tr_txt("lbl_sd"), dlg_sd)
        right_form.addRow(self.tr_txt("lbl_slope_mode"), dlg_slope)
        right_form.addRow(self.tr_txt("lbl_k2"), dlg_k2)
        right_form.addRow(self.tr_txt("lbl_ms_method"), dlg_ms)
        right_form.addRow(self.tr_txt("lbl_m_fkm"), dlg_m_fkm)
        right_form.addRow(self.tr_txt("lbl_rm"), dlg_rm)
        right_form.addRow("Streckgrenze Rp0,2:" if self.lang == "de" else "Yield Strength Rp0.2:", dlg_rp02)
        right_form.addRow("Stat. Sicherheit j_p:" if self.lang == "de" else "Static Safety j_p:", dlg_jp)

        cols_hbox.addWidget(grp_dnv, stretch=1)
        cols_hbox.addWidget(grp_sn, stretch=1)
        main_vbox.addLayout(cols_hbox)

        lbl_preview = QLabel()
        lbl_preview.setStyleSheet("font-weight: bold; padding-top: 6px; color: #1f4e78;")
        main_vbox.addWidget(lbl_preview)

        def _update_sn_ui_states():
            s_idx = dlg_slope.currentIndex()
            if s_idx == 0:
                dlg_k2.blockSignals(True)
                dlg_k2.setValue(2.0 * dlg_k1.value() - 1.0)
                dlg_k2.blockSignals(False)
                dlg_k2.setEnabled(False)
            elif s_idx == 1:
                dlg_k2.setEnabled(True)
            else:
                dlg_k2.setEnabled(False)

            if chk_no_ms.isChecked():
                dlg_ms.blockSignals(True)
                dlg_ms.setCurrentIndex(2)
                dlg_ms.blockSignals(False)
                dlg_ms.setEnabled(False)
            else:
                dlg_ms.setEnabled(True)

            ms_idx = dlg_ms.currentIndex()
            dlg_m_fkm.setEnabled(ms_idx in (0, 3))
            dlg_rm.setEnabled(ms_idx in (0, 1))

        def _update_cats():
            env = combo_env.currentText()
            combo_cat.blockSignals(True)
            combo_cat.clear()
            default_idx = 0
            for idx, (cat, vals) in enumerate(dnv_db[env].items()):
                desc = vals[5] if self.lang == "de" else vals[6]
                combo_cat.addItem(f"{cat} – {desc}", cat)
                if cat == "D":
                    default_idx = idx
            combo_cat.setCurrentIndex(default_idx)
            combo_cat.blockSignals(False)
            _recalc_from_db()

        def _recalc_from_db():
            env = combo_env.currentText()
            cat = combo_cat.currentData()
            if not cat:
                return
            m1, m2, nd_base, log_a1, k_exp, _, _ = dnv_db[env][cat]
            dff = float(combo_dff.currentData() or 1.0)

            nd_eff = nd_base / dff
            sd_amp = 0.5 * (10.0 ** ((log_a1 - np.log10(nd_base)) / m1))
            if spin_thick.value() > 25.0 and k_exp > 0.0:
                sd_amp *= (25.0 / spin_thick.value()) ** k_exp

            for w, val in ((dlg_k1, m1), (dlg_k2, m2), (dlg_nd, nd_eff), (dlg_sd, sd_amp)):
                w.blockSignals(True)
                w.setValue(val)
                w.blockSignals(False)
            dlg_slope.blockSignals(True)
            dlg_slope.setCurrentIndex(1)
            dlg_slope.blockSignals(False)
            _refresh_preview()

        def _refresh_preview():
            _update_sn_ui_states()
            cat = combo_cat.currentData() or "-"
            dff = float(combo_dff.currentData() or 1.0)
            lbl_preview.setText(
                f"DNV {cat} | m1={dlg_k1.value():.1f}, m2={dlg_k2.value():.1f}, "
                f"N_D,zul={dlg_nd.value():.2e} (DFF={dff:g}) | S_D={dlg_sd.value():.2f} MPa"
            )

        combo_env.currentIndexChanged.connect(_update_cats)
        combo_cat.currentIndexChanged.connect(_recalc_from_db)
        spin_thick.valueChanged.connect(_recalc_from_db)
        combo_dff.currentIndexChanged.connect(_recalc_from_db)

        for w in (chk_no_ms, dlg_k1, dlg_nd, dlg_sd, dlg_slope, dlg_k2, dlg_ms, dlg_m_fkm, dlg_rm, dlg_rp02, dlg_jp):
            (w.stateChanged if isinstance(w, QCheckBox) else (w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged)).connect(_refresh_preview)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        main_vbox.addWidget(buttons)

        _update_cats()
        if dlg.exec() == QDialog.Accepted:
            cat = combo_cat.currentData()
            dff = float(combo_dff.currentData() or 1.0)
            self.fkm_factor = 1.0
            self.fkm_params["auto_n"] = False
            self.combo_stress_hyp.setCurrentIndex(2)
            self.spin_k1.setValue(dlg_k1.value())
            self.combo_slope_mode.setCurrentIndex(dlg_slope.currentIndex())
            self.spin_k2.setValue(dlg_k2.value())
            self.spin_nd.setValue(dlg_nd.value())
            self.spin_sd.setValue(dlg_sd.value())
            self.combo_ms_method.setCurrentIndex(dlg_ms.currentIndex())
            self.spin_m_fkm.setValue(dlg_m_fkm.value())
            self.spin_rm.setValue(dlg_rm.value())
            self.spin_rp02.setValue(dlg_rp02.value())
            self.spin_jp.setValue(dlg_jp.value())

            sel_indices = self._get_selected_part_indices()
            for p_idx in sel_indices:
                self.parts_data[p_idx].update({
                    "norm_code": "DNV",
                    "label": f"DNV {cat} (DFF={dff:g})",
                    "k1": dlg_k1.value(), "k2": dlg_k2.value(),
                    "slope_mode": self._get_slope_mode_key(), "slope_idx": dlg_slope.currentIndex(),
                    "nd": dlg_nd.value(), "sd_base": dlg_sd.value(), "fkm_factor": 1.0,
                    "ms_method": self._get_ms_method_key(), "ms_idx": dlg_ms.currentIndex(),
                    "m_fkm": dlg_m_fkm.value(), "rm": dlg_rm.value(),
                    "rp02": dlg_rp02.value(), "jp": dlg_jp.value(),
                })
            if sel_indices:
                self._refresh_parts_table()

            self._set_active_norm_button("DNV")
            self._update_material_summary_line(prefix=f"DNV {cat} (t={spin_thick.value():g} mm, DFF={dff:g})")
            self.update_woehler_plot()
            if getattr(self, "active_unit_tensors", None):
                self.update_haigh_plot()



    def _get_slope_mode_key(self):
        modes = ("haibach", "custom", "dauerfest")
        return modes[self.combo_slope_mode.currentIndex()]

    def _get_ms_method_key(self):
        methods = ("fkm", "goodman", "none", "dnvgl_0361")
        return methods[self.combo_ms_method.currentIndex()]

    def _on_bg_changed(self, idx):
        if idx == 0:
            self.bg_color = "#1e1e1e"
        elif idx == 1:
            self.bg_color = "#ffffff"
        else:
            col = QColorDialog.getColor(QColor(self.bg_color), self, self.tr_txt("dlg_bg_color"))
            if col.isValid():
                self.bg_color = col.name()
        self.plotter.set_background(self.bg_color)
        self.update_3d_view(self.combo_field.currentText())

    def load_frd(self, preset_path=None):
        path = preset_path
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self,
                self.tr_txt("dlg_open_frd"),
                "",
                "FE Results (*.frd *.rst);;CalculiX Results (*.frd);;Ansys Results (*.rst)"
            )
        if not path or not os.path.exists(path):
            return
        self.frd_path = path
        self.lbl_frd.setText(self.tr_txt("lbl_frd_loaded").format(name=os.path.basename(path)))
        self.lbl_result.setText(self.tr_txt("status_reading_frd"))
        QApplication.processEvents()

        try:
            ext = os.path.splitext(path)[1].lower()
            if ext == ".rst":
                self.step_meshes = parse_rst_to_meshes(path)
            else:
                self.step_meshes = parse_frd_to_meshes(path)

            first_key = next(iter(self.step_meshes))
            self.base_mesh = self.step_meshes[first_key].copy()
            self._cached_feature_edges = None

            from scipy.spatial import cKDTree
            self.surface_node_ids = _extract_true_surface_nodes(self.base_mesh)
            self._surface_kdtree = cKDTree(
                np.asarray(self.base_mesh.points[self.surface_node_ids], dtype=np.float64)
            )

            # Komponenten / Bauteile aus .inp (CalculiX) oder .dat/.cdb (Ansys) laden
            base_no_ext, ext_raw = os.path.splitext(path)
            ext = ext_raw.lower()
            folder = os.path.dirname(path)
            filename_lower = os.path.basename(path).lower()
            raw_parts = []

            if ext == ".rst":
                # Immer zuerst nach gleichnamiger .dat/.cdb suchen (z. B. name.rst -> name.dat)
                candidates = [base_no_ext + ".dat", base_no_ext + ".cdb"]

                # Nur wenn die Datei noch 'file.rst' heißt, zusätzlich nach 'ds.dat' suchen
                if filename_lower == "file.rst":
                    candidates.append(os.path.join(folder, "ds.dat"))

                for cand in candidates:
                    if os.path.exists(cand):
                        raw_parts = _parse_ansys_dat_components(cand, self.base_mesh)
                        if raw_parts:
                            break
            else:
                inp_path = base_no_ext + ".inp"
                raw_parts = _parse_inp_elsets(inp_path, self.base_mesh)

                # Step-Namen nur aus gleichnamiger .inp-Datei im selben Verzeichnis übernehmen
                if os.path.isfile(inp_path):
                    inp_step_names = _parse_inp_step_names(inp_path)
                    if inp_step_names:
                        renamed_meshes = {}
                        for idx_s, (old_lbl, s_mesh) in enumerate(self.step_meshes.items()):
                            s_name = inp_step_names[idx_s] if idx_s < len(inp_step_names) else ""
                            if s_name:
                                m_t = re.search(r"\(t=[^)]+\)", old_lbl)
                                t_part = f" {m_t.group(0)}" if m_t else ""
                                new_lbl = f"{s_name}{t_part}"
                            else:
                                new_lbl = old_lbl
                            if new_lbl in renamed_meshes:
                                new_lbl = f"{new_lbl} #{idx_s + 1}"
                            renamed_meshes[new_lbl] = s_mesh
                        self.step_meshes = renamed_meshes

            self.parts_data = []
            part_id_cell = np.zeros(self.base_mesh.n_cells, dtype=np.int32)

            if raw_parts:
                for p_idx, rp in enumerate(raw_parts):
                    self.parts_data.append(
                        self._default_part_profile(name=rp["name"], cell_ids=rp["cell_ids"], node_ids=rp["node_ids"])
                    )
                    part_id_cell[rp["cell_ids"]] = p_idx + 1
                self.base_mesh.cell_data["Part_ID"] = part_id_cell
            else:
                all_nodes = np.arange(self.base_mesh.n_points, dtype=np.int64)
                self.parts_data.append(self._default_part_profile(name="Gesamtmodell", node_ids=all_nodes))

            self._refresh_parts_table()
            self._on_part_selected(0, 0, -1, -1)

            for idx, (s_name, s_mesh) in enumerate(self.step_meshes.items(), start=1):
                if "S_Mises" in s_mesh.point_data:
                    self.base_mesh.point_data[f"Step_{idx}_S_Mises"] = s_mesh.point_data["S_Mises"]

            self._prepare_subsurface_probe()

            self.analysis_done = False
            self.act_export_vtu.setEnabled(False)
            self.act_export_hotspots.setEnabled(False)
            self.act_export_report.setEnabled(False)
            self.act_save_results.setEnabled(False)
            self.act_load_results.setEnabled(True)
            self.act_compare_results.setEnabled(False)
            self.spin_haigh_node.setMaximum(max(0, self.base_mesh.n_points - 1))
            self._refresh_mapping_table()
            self._fill_support_from_inp_forces()
            self.update_loads_plot()
            self._refresh_field_dropdown()
            self.lbl_result.setText(self.tr_txt("status_frd_done").format(
                nodes=self.base_mesh.n_points,
                steps=len(self.step_meshes)
            ))
        except Exception as e:
            QMessageBox.critical(self, "FE Result Error", str(e))
            self.lbl_result.setText("")

    def _is_standard_timeseries_csv(self, path):
        """Prüft, ob eine CSV-Datei dem Standard-Zeitreihenformat (Zeile 1 = Repeats, Zeile 2 = Header) entspricht."""
        ext = os.path.splitext(path)[1].lower()
        if ext in (".xlsx", ".xls"):
            return False
        try:
            r0 = pd.read_csv(path, header=None, nrows=1).iloc[0]
            r1 = pd.read_csv(path, header=1, nrows=1)
            all_num_r0 = all(np.isfinite(float(x)) for x in r0)
            has_str_hdr = any(
                isinstance(c, str) and not c.replace(".", "", 1).replace("-", "", 1).isdigit()
                for c in r1.columns
            )
            return all_num_r0 and has_str_hdr
        except Exception:
            return False

    def _read_tabular_file(self, path, sheet_name=0, header=None):
        ext = os.path.splitext(path)[1].lower()
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path, sheet_name=sheet_name, header=header)
        return pd.read_csv(path, sep=None, engine="python", header=header)

    def _build_matrix_cycle_block(self, path, display_name, channel_name, df_raw, mat_type, is_range=True, repeat_mult=1.0):
        """Wandelt Windkraft-Markov-Matrizen (Range/Amp x Mean) oder FATLab-Rainflow-Matrizen (From x To) in Zyklen um."""
        arr = df_raw.to_numpy(dtype=str)
        row_headers, valid_rows = [], []
        for r_i in range(1, arr.shape[0]):
            try:
                val = float(str(arr[r_i, 0]).replace(",", ".").strip())
                if np.isfinite(val):
                    row_headers.append(val)
                    valid_rows.append(r_i)
            except ValueError:
                continue

        col_headers, valid_cols = [], []
        for c_i in range(1, arr.shape[1]):
            try:
                val = float(str(arr[0, c_i]).replace(",", ".").strip())
                if np.isfinite(val):
                    col_headers.append(val)
                    valid_cols.append(c_i)
            except ValueError:
                continue

        if not valid_rows or not valid_cols:
            raise ValueError("Konnte keine numerischen Klassen-Achsen in Zeile 1 / Spalte 1 erkennen.")

        counts = np.zeros((len(valid_rows), len(valid_cols)), dtype=float)
        for i, r_i in enumerate(valid_rows):
            for j, c_i in enumerate(valid_cols):
                s_val = str(arr[r_i, c_i]).replace(",", ".").strip()
                if s_val and s_val.lower() not in ("nan", "none", "-"):
                    try:
                        v = float(s_val)
                        if np.isfinite(v) and v > 0.0:
                            counts[i, j] = v
                    except ValueError:
                        pass

        nz_r, nz_c = np.nonzero(counts > 0.0)
        if len(nz_r) == 0:
            raise ValueError("Die Matrix enthält keine Schwingspiele > 0.")

        u_vals = np.array([row_headers[i] for i in nz_r], dtype=float)
        v_vals = np.array([col_headers[j] for j in nz_c], dtype=float)
        w_vals = counts[nz_r, nz_c]

        if mat_type == "markov":
            amp = (0.5 * np.abs(u_vals)) if is_range else np.abs(u_vals)
            l_min = v_vals - amp
            l_max = v_vals + amp
        else:
            l_min = u_vals
            l_max = v_vals

        n_cells = len(w_vals)
        seq = np.empty(2 * n_cells, dtype=np.float32)
        seq[0::2] = l_min.astype(np.float32)
        seq[1::2] = l_max.astype(np.float32)

        df_synthetic = pd.DataFrame({
            "Cycle_ID": np.arange(2 * n_cells, dtype=float),
            channel_name: seq
        })

        self.csv_blocks.append({
            "path": path,
            "name": display_name,
            "df": df_synthetic,
            "repeats": float(repeat_mult),
            "col_repeats": {channel_name: float(repeat_mult)},
            "is_matrix": True,
            "matrix_weights": w_vals.astype(np.float64),
            "matrix_meta": {
                "mat_type": mat_type,
                "is_range": is_range,
                "channel_name": channel_name,
                "total_cycles": float(np.sum(w_vals)),
                "active_bins": int(n_cells),
            }
        })

        row = self.table_csv_blocks.rowCount()
        self.table_csv_blocks.insertRow(row)
        item_blk = QTableWidgetItem(display_name)
        item_blk.setFlags(item_blk.flags() | Qt.ItemIsUserCheckable)
        item_blk.setCheckState(Qt.Checked)
        self.table_csv_blocks.setItem(row, 0, item_blk)
        self.table_csv_blocks.setItem(row, 1, QTableWidgetItem(f"{n_cells} Bins"))

        rep_spin = QDoubleSpinBox()
        rep_spin.setRange(0.001, 1e12)
        rep_spin.setDecimals(2)
        rep_spin.setValue(float(repeat_mult))
        self.table_csv_blocks.setCellWidget(row, 2, rep_spin)

        self.csv_path = path
        self.df_csv = df_synthetic
        self.csv_repeats = {channel_name: float(repeat_mult)}
        self.table_csv_blocks.setCurrentCell(row, 0)

    def _import_excel_or_matrix_interactive(self, path, repeat_override=None, preset_cfg=None):
        """Dialog & Loader für Excel-Zeitreihen, Windkraft-Markov-Matrizen und FATLab-Rainflow-Matrizen."""
        ext = os.path.splitext(path)[1].lower()
        sheets = []
        if ext in (".xlsx", ".xls"):
            xl = pd.ExcelFile(path)
            sheets = xl.sheet_names

        if preset_cfg is None:
            from PySide6.QtWidgets import QLineEdit
            dlg = QDialog(self)
            dlg.setWindowTitle(
                f"Last-Import: {os.path.basename(path)}" if self.lang == "de"
                else f"Load Import: {os.path.basename(path)}"
            )
            dlg.setMinimumWidth(460)
            form = QFormLayout(dlg)

            combo_type = QComboBox()
            if sheets:
                combo_type.addItem("Excel-Zeitreihe (Spalten = Lastkanäle)" if self.lang == "de" else "Excel Time Series (Columns = Channels)", "ts")
            else:
                combo_type.addItem("Text/CSV-Zeitreihe (ohne Repeat-Zeile)" if self.lang == "de" else "Text/CSV Time Series (no repeat row)", "ts")
            combo_type.addItem("Markov-Matrix (Windkraft: Range/Amp × Mean)" if self.lang == "de" else "Markov Matrix (Wind: Range/Amp × Mean)", "markov")
            combo_type.addItem("Rainflow-Matrix (FATLab: From × To)" if self.lang == "de" else "Rainflow Matrix (FATLab: From × To)", "rainflow")

            combo_sheet = QComboBox()
            if sheets:
                combo_sheet.addItems(sheets)
            else:
                combo_sheet.addItem("(CSV / Text)")
                combo_sheet.setEnabled(False)

            combo_range_mode = QComboBox()
            combo_range_mode.addItem("Zeilen = Schwingbreite Range (ΔL = 2·La)" if self.lang == "de" else "Rows = Range (ΔL = 2·La)", True)
            combo_range_mode.addItem("Zeilen = Amplitude (La)" if self.lang == "de" else "Rows = Amplitude (La)", False)

            edit_channel = QLineEdit()
            base_ch = os.path.splitext(os.path.basename(path))[0]
            edit_channel.setText(base_ch)

            spin_mult = QDoubleSpinBox()
            spin_mult.setRange(0.001, 1e12)
            spin_mult.setDecimals(2)
            spin_mult.setValue(float(repeat_override) if repeat_override is not None else 1.0)

            lbl_range_mode = QLabel("Zeilen-Definition:" if self.lang == "de" else "Row Definition:")
            lbl_channel = QLabel("Kanalname (Mapping):" if self.lang == "de" else "Channel Name:")

            form.addRow("Dateiformat / Typ:" if self.lang == "de" else "Format / Type:", combo_type)
            form.addRow("Tabellenblatt:" if self.lang == "de" else "Sheet:", combo_sheet)
            form.addRow(lbl_range_mode, combo_range_mode)
            form.addRow(lbl_channel, edit_channel)
            form.addRow("Block-Repeats / Faktor:" if self.lang == "de" else "Block Repeats:", spin_mult)

            def _update_fields():
                t = combo_type.currentData()
                is_mat = (t in ("markov", "rainflow"))
                lbl_range_mode.setVisible(t == "markov")
                combo_range_mode.setVisible(t == "markov")
                lbl_channel.setVisible(is_mat)
                edit_channel.setVisible(is_mat)

            combo_type.currentIndexChanged.connect(_update_fields)
            _update_fields()

            buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            buttons.accepted.connect(dlg.accept)
            buttons.rejected.connect(dlg.reject)
            form.addRow(buttons)

            if dlg.exec() != QDialog.Accepted:
                return

            imp_type = combo_type.currentData()
            sheet_sel = combo_sheet.currentText() if sheets else 0
            is_range = bool(combo_range_mode.currentData())
            ch_name = edit_channel.text().strip() or base_ch
            rep_mult = spin_mult.value()
        else:
            imp_type = preset_cfg.get("imp_type", "ts")
            sheet_sel = preset_cfg.get("sheet_sel", 0)
            is_range = preset_cfg.get("is_range", True)
            ch_name = preset_cfg.get("channel_name", os.path.splitext(os.path.basename(path))[0])
            rep_mult = float(repeat_override) if repeat_override is not None else float(preset_cfg.get("repeats", 1.0))


        import_cfg_saved = {
            "imp_type": imp_type,
            "sheet_sel": sheet_sel,
            "is_range": is_range,
            "channel_name": ch_name,
        }

        if imp_type == "ts":
            raw_top = self._read_tabular_file(path, sheet_name=sheet_sel, header=None).iloc[:2]
            first_row_numeric = True
            for v in raw_top.iloc[0]:
                try:
                    float(v)
                except (ValueError, TypeError):
                    first_row_numeric = False
                    break

            if first_row_numeric:
                repeats_row = raw_top.iloc[0]
                df_new = self._read_tabular_file(path, sheet_name=sheet_sel, header=1)
            else:
                repeats_row = None
                df_new = self._read_tabular_file(path, sheet_name=sheet_sel, header=0)

            rep_dict = {}
            for idx, col in enumerate(df_new.columns):
                col_s = str(col)
                if repeats_row is not None:
                    try:
                        val = float(repeats_row.iloc[idx])
                        rep_dict[col_s] = val if (np.isfinite(val) and val > 0) else 1.0
                    except (ValueError, TypeError):
                        rep_dict[col_s] = 1.0
                else:
                    rep_dict[col_s] = 1.0
            df_new.columns = [str(c) for c in df_new.columns]

            disp_name = f"{os.path.basename(path)} [{sheet_sel}]" if sheets else os.path.basename(path)
            self.csv_blocks.append({
                "path": path,
                "name": disp_name,
                "df": df_new,
                "repeats": rep_mult,
                "col_repeats": rep_dict,
                "import_cfg": import_cfg_saved,
            })
            row = self.table_csv_blocks.rowCount()
            self.table_csv_blocks.insertRow(row)
            item_blk = QTableWidgetItem(disp_name)
            item_blk.setFlags(item_blk.flags() | Qt.ItemIsUserCheckable)
            item_blk.setCheckState(Qt.Checked)
            self.table_csv_blocks.setItem(row, 0, item_blk)
            self.table_csv_blocks.setItem(row, 1, QTableWidgetItem(str(len(df_new))))

            rep_spin = QDoubleSpinBox()
            rep_spin.setRange(0.001, 1e12)
            rep_spin.setDecimals(2)
            rep_spin.setValue(rep_mult)
            self.table_csv_blocks.setCellWidget(row, 2, rep_spin)

            self.csv_path = path
            self.df_csv = df_new
            self.csv_repeats = rep_dict
            self.table_csv_blocks.setCurrentCell(row, 0)
        else:
            df_raw = self._read_tabular_file(path, sheet_name=sheet_sel, header=None)
            tag = "Markov" if imp_type == "markov" else "Rainflow"
            disp_name = f"[{tag}] {os.path.basename(path)}"
            self._build_matrix_cycle_block(
                path=path,
                display_name=disp_name,
                channel_name=ch_name,
                df_raw=df_raw,
                mat_type=imp_type,
                is_range=is_range,
                repeat_mult=rep_mult
            )
            self.csv_blocks[-1]["import_cfg"] = import_cfg_saved

    def load_csv(self, preset_path=None, repeat_override=None, import_cfg=None):
        paths = [preset_path] if preset_path else QFileDialog.getOpenFileNames(
            self,
            "Lasten laden (CSV / Excel / Matrix)" if self.lang == "de" else "Load Loads (CSV / Excel / Matrix)",
            "",
            "Lastdateien (*.csv *.txt *.xlsx *.xls *.dat);;Alle Dateien (*.*)"
        )[0]
        if not paths:
            return

        for path in paths:
            if not path or not os.path.exists(path):
                continue
            try:
                if import_cfg is not None or not self._is_standard_timeseries_csv(path):
                    self._import_excel_or_matrix_interactive(
                        path, repeat_override=repeat_override, preset_cfg=import_cfg
                    )
                    continue

                repeats_row = pd.read_csv(path, header=None, nrows=1).iloc[0]
                df_new = pd.read_csv(path, header=1)

                rep_dict = {}
                block_default_rep = 1.0
                for idx, col in enumerate(df_new.columns):
                    try:
                        val = float(repeats_row.iloc[idx])
                        if not np.isfinite(val) or val <= 0:
                            raise ValueError()
                        rep_dict[col] = val
                        if block_default_rep == 1.0 and "time" not in col.lower() and "zeit" not in col.lower():
                            block_default_rep = val
                    except (ValueError, TypeError, IndexError):
                        rep_dict[col] = 1.0

                if repeat_override is not None:
                    block_default_rep = float(repeat_override)

                self.csv_blocks.append({
                    "path": path,
                    "name": os.path.basename(path),
                    "df": df_new,
                    "repeats": block_default_rep,
                    "col_repeats": rep_dict
                })

                row = self.table_csv_blocks.rowCount()
                self.table_csv_blocks.insertRow(row)

                item_blk = QTableWidgetItem(os.path.basename(path))
                item_blk.setFlags(item_blk.flags() | Qt.ItemIsUserCheckable)
                item_blk.setCheckState(Qt.Checked)
                self.table_csv_blocks.setItem(row, 0, item_blk)
                self.table_csv_blocks.setItem(row, 1, QTableWidgetItem(str(len(df_new))))

                rep_spin = QDoubleSpinBox()
                rep_spin.setRange(0.001, 1e12)
                rep_spin.setDecimals(2)
                rep_spin.setValue(block_default_rep)
                self.table_csv_blocks.setCellWidget(row, 2, rep_spin)

                self.csv_path = path
                self.df_csv = df_new
                self.csv_repeats = rep_dict
                self.table_csv_blocks.setCurrentCell(row, 0)
            except Exception as e:
                QMessageBox.critical(self, self.tr_txt("msg_err_csv_title"), self.tr_txt("msg_err_csv") + NL + str(e))

        if self.csv_blocks:
            total_rows = sum(len(b["df"]) for b in self.csv_blocks)
            self.lbl_csv.setText(
                f"{len(self.csv_blocks)} Blöcke ({total_rows} Zeilen)" if self.lang == "de"
                else f"{len(self.csv_blocks)} blocks ({total_rows} rows)"
            )
            self._refresh_mapping_table()
            self.update_loads_plot()
            self.act_export_matrix.setEnabled(bool(self.csv_blocks))


    def _on_csv_block_selected(self, row, _col, _prev_row, _prev_col):
        if 0 <= row < len(self.csv_blocks):
            blk = self.csv_blocks[row]
            self.csv_path = blk["path"]
            self.df_csv = blk["df"]
            self.csv_repeats = blk["col_repeats"]
            self.update_loads_plot()

            # Falls bereits berechnet wurde: active_load_vectors auf den gewählten Block umstellen & alle Plots updaten
            if self.analysis_done and getattr(self, "active_unit_tensors", None):
                try:
                    active_mappings, interp_cfg = self._collect_mapping_and_interp_cfg()
                    df_b = blk["df"]
                    if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                        load_vectors = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                    elif interp_cfg["mode"] in ("1d_linear", "1d_pchip"):
                        load_vectors = [df_b[active_mappings[0][1]].to_numpy(dtype=np.float32)]
                    else:
                        load_vectors = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                        if blk.get("matrix_weights") is None:
                            load_vectors = _reduce_monotone_load_steps(load_vectors)

                    self.active_load_vectors = load_vectors
                    self.active_matrix_weights = blk.get("matrix_weights")
                    self.update_haigh_plot()      # Aktualisiert automatisch auch RFM- & Damage-Time-Plot
                    self.update_woehler_plot()
                except Exception:
                    pass

    def _remove_selected_csv_block(self):
        row = self.table_csv_blocks.currentRow()
        if 0 <= row < len(self.csv_blocks):
            self.csv_blocks.pop(row)
            self.table_csv_blocks.removeRow(row)
            if self.csv_blocks:
                new_row = min(row, len(self.csv_blocks) - 1)
                self.table_csv_blocks.setCurrentCell(new_row, 0)
                total_rows = sum(len(b["df"]) for b in self.csv_blocks)
                self.lbl_csv.setText(f"{len(self.csv_blocks)} Blöcke ({total_rows} Zeilen)")
                self.act_export_matrix.setEnabled(bool(self.csv_blocks))
                self._on_interp_mode_changed()
            else:
                self.csv_path = None
                self.df_csv = None
                self.lbl_csv.setText(self.tr_txt("lbl_no_csv"))
                self.act_export_matrix.setEnabled(False)
                self.update_loads_plot()
                self._on_interp_mode_changed()

    def _refresh_mapping_table(self):
        steps = list(self.step_meshes.keys())
        self.table_mapping.setRowCount(len(steps))
        self.table_mapping.setHorizontalHeaderLabels([
            self.tr_txt("tbl_hdr_step"),
            self.tr_txt("tbl_hdr_col"),
            self.tr_txt("tbl_hdr_repeats"),
            "Stützwert X" if self.lang == "de" else "Support X",
            "Stützwert Y" if self.lang == "de" else "Support Y"
        ])

        num_cols = list(self.df_csv.select_dtypes(include=[np.number]).columns) if self.df_csv is not None else []
        load_cols = [
            c for c in num_cols
            if "time" not in c.lower() and "zeit" not in c.lower() and c != "Cycle_ID"]
        options = [self.tr_txt("opt_unused")] + load_cols


        # Globale Kanal-ComboBoxen (1D/2D) aktualisieren
        for idx_c, cb in enumerate((self.combo_nl_ch1, self.combo_nl_ch2)):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(options)
            if idx_c < len(load_cols):
                cb.setCurrentText(load_cols[idx_c])
            cb.blockSignals(False)

        for row, step_name in enumerate(steps):
            item_step = QTableWidgetItem(step_name)
            item_step.setFlags(item_step.flags() | Qt.ItemIsUserCheckable)
            item_step.setCheckState(Qt.Checked)
            self.table_mapping.setItem(row, 0, item_step)

            combo = QComboBox()
            combo.addItems(options)
            rep_spin = QDoubleSpinBox()
            rep_spin.setRange(0.001, 1e12)
            rep_spin.setDecimals(2)
            rep_spin.setValue(1.0)

            combo.currentTextChanged.connect(lambda txt, s=rep_spin: s.setValue(self.csv_repeats.get(txt, 1.0)))
            if row < len(load_cols):
                combo.setCurrentText(load_cols[row])
                rep_spin.setValue(self.csv_repeats.get(load_cols[row], 1.0))

            spin_x = QDoubleSpinBox()
            spin_x.setRange(-1e9, 1e9)
            spin_x.setDecimals(4)
            spin_x.setValue(float(row))

            spin_y = QDoubleSpinBox()
            spin_y.setRange(-1e9, 1e9)
            spin_y.setDecimals(4)
            spin_y.setValue(0.0)

            self.table_mapping.setCellWidget(row, 1, combo)
            self.table_mapping.setCellWidget(row, 2, rep_spin)
            self.table_mapping.setCellWidget(row, 3, spin_x)
            self.table_mapping.setCellWidget(row, 4, spin_y)

        self._on_interp_mode_changed()
        self._fill_support_from_inp_forces()

    def _on_interp_mode_changed(self):
        mode = self.combo_interp_mode.currentData()
        is_linear = (mode == "linear_superpos")
        is_1d = mode in ("1d_linear", "1d_pchip")
        is_2d = mode in ("2d_bilinear", "2d_scattered")
        has_single_block = len(self.csv_blocks) <= 1

        self.nl_channels_widget.setVisible(not is_linear)
        self.lbl_nl_ch2.setVisible(is_2d)
        self.combo_nl_ch2.setVisible(is_2d)

        # Spalten dynamisch ein-/ausblenden
        self.table_mapping.setColumnHidden(1, not is_linear)                        # CSV-Spalte nur bei linear
        self.table_mapping.setColumnHidden(2, not (is_linear and has_single_block)) # Repeats nur bei 1 Block zeigen
        self.table_mapping.setColumnHidden(3, is_linear)                            # Stützwert X bei 1D & 2D
        self.table_mapping.setColumnHidden(4, not is_2d)                            # Stützwert Y nur bei 2D

    def _fill_support_from_step_time(self):
        """Extrahiert t=... aus 'Step 1 (t=0.5)' und trägt es als Stützwert X ein."""
        for row in range(self.table_mapping.rowCount()):
            txt = self.table_mapping.item(row, 0).text()
            m = re.search(r"t=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", txt)
            spin_x = self.table_mapping.cellWidget(row, 3)
            if m and spin_x is not None:
                spin_x.setValue(float(m.group(1)))

    def _fill_support_from_inp_forces(self):
        """Liest *CLOAD-Kräfte aus der .inp-Datei, trägt sie als Stützwert X ein und wählt nur Step-Enden."""
        if not self.frd_path:
            return
        base_no_ext, _ = os.path.splitext(self.frd_path)
        inp_path = base_no_ext + ".inp"
        steps_info = _parse_inp_step_forces(inp_path)
        if not steps_info:
            return

        row_times = []
        for row in range(self.table_mapping.rowCount()):
            txt = self.table_mapping.item(row, 0).text()
            m = re.search(r"t=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", txt)
            row_times.append(float(m.group(1)) if m else None)

        for row, t_val in enumerate(row_times):
            chk_item = self.table_mapping.item(row, 0)
            spin_x = self.table_mapping.cellWidget(row, 3)
            if t_val is None or spin_x is None:
                continue

            is_step_end = False
            force_val = 0.0
            for t0, t1, f0, f1 in steps_info:
                if t0 - 1e-6 <= t_val <= t1 + 1e-6:
                    frac = (t_val - t0) / max(t1 - t0, 1e-12)
                    force_val = f0 + frac * (f1 - f0)
                    if abs(t_val - t1) <= 1e-5:
                        is_step_end = True
                    break

            spin_x.setValue(round(force_val, 4))
            if chk_item is not None:
                chk_item.setCheckState(Qt.Checked if is_step_end else Qt.Unchecked)


    def _collect_mapping_and_interp_cfg(self):
        """Liest Tabelle aus und baut (active_mappings, interp_cfg) mit Validierung."""
        mode = self.combo_interp_mode.currentData()
        steps = list(self.step_meshes.keys())
        unused_labels = {self.translations["de"]["opt_unused"], self.translations["en"]["opt_unused"]}

        if mode == "linear_superpos":
            active_mappings = []
            for row, step_name in enumerate(steps):
                chk_item = self.table_mapping.item(row, 0)
                if chk_item is None or chk_item.checkState() != Qt.Checked:
                    continue
                col_name = self.table_mapping.cellWidget(row, 1).currentText()
                rep_val = self.table_mapping.cellWidget(row, 2).value()
                if col_name not in unused_labels:
                    active_mappings.append((step_name, col_name, rep_val))
            if not active_mappings:
                raise ValueError(self.tr_txt("msg_warn_map"))
            return active_mappings, {"mode": "linear_superpos"}


        # Nichtlinearer Modus (1D oder 2D)
        ch_x = self.combo_nl_ch1.currentText()
        if not ch_x or ch_x in unused_labels:
            raise ValueError("Bitte einen gültigen CSV-Kanal X auswählen." if self.lang == "de" else "Please select a valid CSV Channel X.")
        rep_val = self.spin_nl_repeats.value()

        if mode in ("1d_linear", "1d_pchip"):
            rows_data = []
            for row, step_name in enumerate(steps):
                chk_item = self.table_mapping.item(row, 0)
                if chk_item.checkState() != Qt.Checked:
                    continue
                x_val = self.table_mapping.cellWidget(row, 3).value()
                rows_data.append((x_val, step_name))

            if len(rows_data) < 2:
                raise ValueError("Für 1D-Interpolation müssen mindestens 2 Steps aktiviert sein." if self.lang == "de" else "At least 2 steps must be checked for 1D interpolation.")

            # Nach Stützlast X sortieren & auf Duplikate prüfen
            rows_data.sort(key=lambda r: r[0])
            support_x = np.array([r[0] for r in rows_data], dtype=np.float32)
            if np.any(np.diff(support_x) <= 1e-9):
                raise ValueError("Die Stützwerte X müssen streng monoton (eindeutig) sein." if self.lang == "de" else "Support values X must be unique.")

            active_mappings = [(s_name, ch_x, rep_val) for _, s_name in rows_data]
            return active_mappings, {"mode": mode, "support_x": support_x}

        # 2D-Modus
        ch_y = self.combo_nl_ch2.currentText()
        if not ch_y or ch_y in unused_labels or ch_y == ch_x:
            raise ValueError("Bitte zwei unterschiedliche CSV-Kanäle X und Y auswählen." if self.lang == "de" else "Please select two different CSV channels X and Y.")

        pts_2d, active_steps = [], []
        for row, step_name in enumerate(steps):
            if self.table_mapping.item(row, 0).checkState() != Qt.Checked:
                continue
            x_val = self.table_mapping.cellWidget(row, 3).value()
            y_val = self.table_mapping.cellWidget(row, 4).value()
            pts_2d.append((x_val, y_val))
            active_steps.append(step_name)

        if len(pts_2d) < 3:
            raise ValueError("Für 2D-Interpolation müssen mindestens 3 Steps aktiviert sein." if self.lang == "de" else "At least 3 steps must be checked for 2D interpolation.")

        pts_arr = np.array(pts_2d, dtype=np.float32)
        if mode == "2d_bilinear":
            ux = np.unique(pts_arr[:, 0])
            uy = np.unique(pts_arr[:, 1])
            if len(ux) < 2 or len(uy) < 2 or len(ux) * len(uy) != len(pts_arr):
                raise ValueError(
                    f"Für 2D-Bilinear müssen die Stützpunkte ein vollständiges Rechteck-Gitter bilden "
                    f"(gefunden: {len(ux)}×{len(uy)} ≠ {len(pts_arr)} Punkte). Nutze alternativ '2D-Trianguliert'."
                )

        # Ersten Eintrag für X, zweiten für Y übergeben
        active_mappings = [(active_steps[0], ch_x, rep_val), (active_steps[1], ch_y, rep_val)]
        # Alle aktiven Step-Tensoren separat in interp_cfg ablegen
        all_step_tensors = [self._extract_stress_tensor(self.step_meshes[s]).astype(np.float32) for s in active_steps]
        return active_mappings, {"mode": mode, "support_xy": pts_arr, "all_step_tensors": all_step_tensors}

    def _refresh_field_dropdown(self):
        if self.base_mesh is None:
            return
        current = self.combo_field.currentText()
        self.combo_field.blockSignals(True)
        self.combo_field.clear()

        preferred = (
            "Damage_D",
            "Utilization_Percent",
            "Delta_Utilization_Percent",
            "Repeats_to_Failure",
            "FKM_Static_Strength_SK_MPa",
            "FKM_Plastic_Support_npl",
            "Static_Utilization_Percent",
            "Max_vonMises_Static_MPa",
            "FKM_Support_Factor_n",
            "Max_Signed_Mises_MPa",
            "Max_Mean_Stress_MPa"
        )


        avail = list(self.base_mesh.point_data.keys())
        sorted_fields = [f for f in preferred if f in avail] + [
            f for f in avail if f not in preferred and f.startswith("Step_")
        ]
        if not sorted_fields:
            sorted_fields = avail

        self.combo_field.addItems(sorted_fields)
        if current in sorted_fields:
            self.combo_field.setCurrentText(current)
        elif "Damage_D" in sorted_fields:
            self.combo_field.setCurrentText("Damage_D")
        self.combo_field.blockSignals(False)
        self.update_3d_view(self.combo_field.currentText())

    def _on_thresh_changed(self, val):
        self.lbl_thresh_val.setText(f"{val}%")
        self.update_3d_view(self.combo_field.currentText(), keep_camera=True)


    def update_3d_view(self, field_name, keep_camera=False):
        if self.base_mesh is None or not field_name or field_name not in self.base_mesh.point_data:
            return

        saved_cam = self.plotter.camera_position if keep_camera else None
        self.plotter.clear()
        txt_color = get_contrast_text_color(self.bg_color)
        self.plotter.add_axes(color=txt_color)

        data = self.base_mesh.point_data[field_name]
        plot_field = field_name
        use_log = False

        if field_name == "Damage_D":
            pos_vals = data[data > 0]
            if len(pos_vals) > 0:
                max_d_val = float(np.max(pos_vals))
                min_floor = max(max_d_val * 1e-4, 1e-8)
            else:
                min_floor = 1e-12
            safe = np.where(data > min_floor, data, min_floor)
            self.base_mesh.point_data["_plot_Damage"] = safe
            plot_field = "_plot_Damage"
            use_log = True

        elif field_name == "Repeats_to_Failure":
            finite_mask = np.isfinite(data) & (data > 0)
            if np.any(finite_mask):
                min_rep_val = float(np.min(data[finite_mask]))
                max_cap = max(min_rep_val * 1e5, 1e7)
            else:
                max_cap = 1e9
            safe = np.where(finite_mask, np.minimum(data, max_cap), max_cap)
            self.base_mesh.point_data["_plot_Repeats"] = safe
            plot_field = "_plot_Repeats"
            use_log = True

        selected_cmap = self.combo_cmap.currentText() if hasattr(self, "combo_cmap") else "turbo"
        cmap = f"{selected_cmap}_r" if field_name == "Repeats_to_Failure" else selected_cmap

        sbar_args = {
            "title": field_name,
            "color": txt_color,
            "title_font_size": 14,
            "label_font_size": 12
        }
        edge_mode = self.combo_edges.currentIndex() if hasattr(self, "combo_edges") else 0
        show_full_mesh = (edge_mode == 1)
        thresh_pct = self.slider_thresh.value() if hasattr(self, "slider_thresh") else 0

        # --- Aktive vs. deaktivierte Bauteile trennen ---
        active_base = self.base_mesh
        inactive_mesh = None
        active_node_mask = np.ones(self.base_mesh.n_points, dtype=bool)

        if "Part_ID" in self.base_mesh.cell_data and len(getattr(self, "parts_data", [])) > 1:
            part_ids = np.asarray(self.base_mesh.cell_data["Part_ID"], dtype=np.int32)
            active_pids = [
                idx + 1 for idx, p in enumerate(self.parts_data)
                if (self.table_parts.item(idx, 0).checkState() == Qt.Checked
                    if self.table_parts.item(idx, 0) is not None else p.get("active", True))
            ]
            act_cell_mask = np.isin(part_ids, active_pids) | (part_ids == 0)

            if not np.all(act_cell_mask):
                active_node_mask = np.zeros(self.base_mesh.n_points, dtype=bool)
                for idx, p in enumerate(self.parts_data):
                    if (idx + 1) in active_pids and p.get("node_ids") is not None:
                        active_node_mask[p["node_ids"]] = True

                inact_cells = np.flatnonzero(~act_cell_mask)
                if len(inact_cells) > 0:
                    inactive_mesh = self.base_mesh.extract_cells(inact_cells)

                act_cells = np.flatnonzero(act_cell_mask)
                active_base = self.base_mesh.extract_cells(act_cells) if len(act_cells) > 0 else None

        ghost_col = "#cccccc" if self.bg_color.lower() != "#ffffff" else "#555555"

        # Deaktivierte Bauteile grau & halbtransparent zeichnen
        if inactive_mesh is not None and inactive_mesh.n_cells > 0:
            self.plotter.add_mesh(
                inactive_mesh,
                color=ghost_col,
                opacity=0.16,
                pickable=False
            )

        # Schwellwert-Filter auf die aktiven Bauteile anwenden
        mesh_to_plot = active_base
        is_filtered = False
        if active_base is not None and active_base.n_cells > 0 and thresh_pct > 0 and np.any(active_node_mask):
            act_data = data[active_node_mask]
            if field_name == "Repeats_to_Failure":
                fin = act_data[np.isfinite(act_data) & (act_data > 0)]
                if len(fin) > 0:
                    d_min, d_max = float(np.min(fin)), float(np.max(fin))
                    cut = d_max - (thresh_pct / 100.0) * (d_max - d_min)
                    sub = active_base.threshold(value=cut, scalars=field_name, invert=True)
                    if sub.n_points > 0:
                        mesh_to_plot = sub
                        is_filtered = True
            else:
                d_min, d_max = float(np.nanmin(act_data)), float(np.nanmax(act_data))
                if d_max > d_min:
                    cut = d_min + (thresh_pct / 100.0) * (d_max - d_min)
                    sub = active_base.threshold(value=cut, scalars=field_name)
                    if sub.n_points > 0:
                        mesh_to_plot = sub
                        is_filtered = True

        # Bei aktivem Filter: Rest der aktiven Bauteile ebenfalls als Hülle zeigen
        if is_filtered and active_base is not None:
            self.plotter.add_mesh(
                active_base,
                color=ghost_col,
                opacity=0.14,
                pickable=False
            )

        # Farbskala an den aktiven Bauteilen ausrichten
        clim = None
        if not use_log and np.any(active_node_mask):
            act_plot = self.base_mesh.point_data[plot_field][active_node_mask]
            if len(act_plot) > 0:
                clim = [float(np.nanmin(act_plot)), float(np.nanmax(act_plot))]

        if mesh_to_plot is not None and mesh_to_plot.n_cells > 0:
            self._main_mesh_actor = self.plotter.add_mesh(
                mesh_to_plot,
                scalars=plot_field,
                cmap=cmap,
                clim=clim,
                log_scale=use_log,
                show_edges=show_full_mesh,
                scalar_bar_args=sbar_args
            )
        else:
            self._main_mesh_actor = None


        # Scharfe Außenkanten (Bohrungen, Kerben, Absätze) ohne innere C3D10-Dreiecke zeichnen
        if edge_mode == 0:
            if not hasattr(self, "_cached_feature_edges") or self._cached_feature_edges is None:
                surf = self.base_mesh.extract_surface(algorithm=None, nonlinear_subdivision=0)
                if surf.n_cells > 0:
                    self._cached_feature_edges = surf.extract_feature_edges(
                        boundary_edges=True,
                        feature_edges=True,
                        manifold_edges=False,
                        non_manifold_edges=False,
                        feature_angle=45.0
                    )
                else:
                    self._cached_feature_edges = pv.PolyData()

            if self._cached_feature_edges.n_points > 0:
                edge_col = "black" if self.bg_color.lower() != "#000000" else "white"
                self.plotter.add_mesh(
                    self._cached_feature_edges,
                    color=edge_col,
                    line_width=1.5,
                    pickable=False
                )

        # Hotspot / Extremwert-Marker je nach gewähltem 3D-Feld setzen (nur aktive Bauteile)
        if np.any(active_node_mask):
            if field_name == "Repeats_to_Failure" and np.any(np.isfinite(data) & active_node_mask):
                finite_vals = np.where(np.isfinite(data) & active_node_mask, data, np.inf)
                h_idx = int(np.argmin(finite_vals))
                if np.isfinite(finite_vals[h_idx]):
                    h_pt = self.base_mesh.points[h_idx]
                    self.plotter.add_points(
                        np.array([h_pt]), color="red", point_size=14, render_points_as_spheres=True
                    )
                    self.plotter.add_point_labels(
                        np.array([h_pt]),
                        [f"Min ID {h_idx} ({finite_vals[h_idx]:.3e})"],
                        text_color=txt_color, font_size=12, show_points=False
                    )
            elif len(data) > 0:
                masked_max_data = np.where(active_node_mask, data, -np.inf)
                if np.max(masked_max_data) > 0:
                    h_idx = int(np.argmax(masked_max_data))
                    h_pt = self.base_mesh.points[h_idx]
                    val_max = float(data[h_idx])
                    lbl_prefix = "Hotspot" if field_name in ("Damage_D", "Utilization_Percent") else "Max"
                    self.plotter.add_points(
                        np.array([h_pt]), color="red", point_size=14, render_points_as_spheres=True
                    )
                    self.plotter.add_point_labels(
                        np.array([h_pt]),
                        [f"{lbl_prefix} ID {h_idx} ({val_max:.4g})"],
                        text_color=txt_color, font_size=12, show_points=False
                    )


        if saved_cam is not None:
            self.plotter.camera_position = saved_cam
        else:
            self.plotter.reset_camera()
            self.plotter.view_isometric()
        self.plotter.render()

    def _on_pick_mode_changed(self):
        self._last_hover_node = -1
        self.plotter.remove_actor("hover_info", render=False)
        self.plotter.remove_actor("hover_sphere", render=False)
        self.plotter.render()

    def _show_node_info(self, node_id):
        txt_color = get_contrast_text_color(self.bg_color)
        if node_id < 0 or node_id >= self.base_mesh.n_points:
            self.plotter.remove_actor("hover_info", render=False)
            self.plotter.remove_actor("hover_sphere", render=False)
            self.plotter.render()
            return

        pt = self.base_mesh.points[node_id]

        self.plotter.add_points(
            np.array([pt]),
            color="cyan",
            point_size=12,
            render_points_as_spheres=True,
            name="hover_sphere",
            reset_camera=False,
            render=False
        )

        lbl_node = "Knoten ID" if self.lang == "de" else "Node ID"
        lines = [f"{lbl_node}: {node_id}  ({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f})"]

        cur_field = self.combo_field.currentText()
        if cur_field in self.base_mesh.point_data:
            val = float(self.base_mesh.point_data[cur_field][node_id])
            lines.append(f"{cur_field}: {val:.4g}")

        if self.analysis_done:
            dmg = float(self.base_mesh.point_data["Damage_D"][node_id])
            rep = float(self.base_mesh.point_data["Repeats_to_Failure"][node_id])
            util = float(self.base_mesh.point_data.get("Utilization_Percent", np.zeros(self.base_mesh.n_points))[node_id])
            n_loc = float(self.base_mesh.point_data.get("FKM_Support_Factor_n", np.ones(self.base_mesh.n_points))[node_id])
            g_loc = float(self.base_mesh.point_data.get("FKM_Gradient_G", np.zeros(self.base_mesh.n_points))[node_id])
            n_pl_loc = float(self.base_mesh.point_data.get("FKM_Plastic_Support_npl", np.ones(self.base_mesh.n_points))[node_id])
            stat_u_loc = float(self.base_mesh.point_data.get("Static_Utilization_Percent", np.zeros(self.base_mesh.n_points))[node_id])
            hint = "Strg+Klick -> Diagramme" if self.lang == "de" else "Ctrl+Click -> Diagrams"
            if self.lang == "de":
                lines.append(f"Schaden D: {dmg:.4e} | Auslastung a_BK: {util:.1f}%")
                lines.append(f"Durchläufe: {rep:.4g} | n_σ: {n_loc:.2f} (G_σ: {g_loc:.2f} 1/mm)")
                lines.append(f"Stat. a_SK: {stat_u_loc:.1f}% (n_pl: {n_pl_loc:.2f})")
            else:
                lines.append(f"Damage D: {dmg:.4e} | Utilization a_BK: {util:.1f}%")
                lines.append(f"Repeats: {rep:.4g} | n_σ: {n_loc:.2f} (G_σ: {g_loc:.2f} 1/mm)")
                lines.append(f"Static a_SK: {stat_u_loc:.1f}% (n_pl: {n_pl_loc:.2f})")
            scfg = getattr(self, "_node_arrays", {}).get("strain_cfg") if getattr(self, "_node_arrays", None) else None
            if scfg is not None and 0 <= node_id < len(scfg["is_strain"]) and scfg["is_strain"][node_id]:
                e_m = float(scfg["e_mod"][node_id])
                kp = float(scfg["k_p"][node_id])
                np_v = float(scfg["n_p"][node_id])
                s_loc = float(self.base_mesh.point_data["Max_Signed_Mises_MPa"][node_id])
                eps_approx = (s_loc / e_m) + ((s_loc / kp) ** (1.0 / max(np_v, 1e-4)))
                lines.append(f"SWT E={e_m:.0f} MPa | ε_max≈{eps_approx*100:.3f}%")
            lines.append(f"[{hint}]")

        self.plotter.add_text(
            "\n".join(lines),
            position="upper_left",
            font_size=self.info_font_size,
            color=txt_color,
            name="hover_info",
            render=False
        )
        self.plotter.render()

    def _pick_surface_node(self, x, y):
        """Findet zuverlässig den nächsten sichtbaren Oberflächenknoten unter (x, y)."""
        if self.base_mesh is None or getattr(self, "_main_mesh_actor", None) is None:
            return -1

        self._cell_picker.InitializePickList()
        self._cell_picker.AddPickList(self._main_mesh_actor)
        self._cell_picker.PickFromListOn()
        self._cell_picker.Pick(x, y, 0, self.plotter.renderer)
        self._cell_picker.PickFromListOff()

        if self._cell_picker.GetCellId() < 0:
            return -1

        hit_pos = np.asarray(self._cell_picker.GetPickPosition(), dtype=np.float64)
        if getattr(self, "_surface_kdtree", None) is not None and len(self.surface_node_ids) > 0:
            _, idx = self._surface_kdtree.query(hit_pos, k=1)
            return int(self.surface_node_ids[idx])

        return int(self.base_mesh.find_closest_point(hit_pos))

    def _on_3d_mouse_move(self, obj, event):
        if self.base_mesh is None or self.combo_pick_mode.currentIndex() != 0:
            return
        if QApplication.mouseButtons() != Qt.NoButton:
            return

        x, y = self.plotter.iren.interactor.GetEventPosition()
        node_id = self._pick_surface_node(x, y)

        if node_id == self._last_hover_node:
            return
        self._last_hover_node = node_id
        self._show_node_info(node_id)

    def _on_3d_left_click(self, obj, event):
        if self.base_mesh is None:
            return

        pick_mode = self.combo_pick_mode.currentIndex()
        has_hs_cb = getattr(self, "_hs_pick_callback", None) is not None
        is_ctrl = bool(self.analysis_done and (QApplication.keyboardModifiers() & Qt.ControlModifier))

        # Im Modus "Aus" (2) ohne Strg-Klick und ohne Hotspot-Pick sofort abbrechen -> 0 Verzögerung beim Drehen!
        if pick_mode != 1 and not has_hs_cb and not is_ctrl:
            return

        x, y = self.plotter.iren.interactor.GetEventPosition()
        node_id = self._pick_surface_node(x, y)

        # Falls Hotspot-Dialog auf einen 3D-Klick wartet:
        if has_hs_cb:
            if 0 <= node_id < self.base_mesh.n_points:
                cb = self._hs_pick_callback
                self._hs_pick_callback = None
                cb(node_id)
            return

        # Strg + Linksklick öffnet direkt die Diagramme
        if is_ctrl:
            if 0 <= node_id < self.base_mesh.n_points:
                self.spin_haigh_node.setValue(node_id)
                self.tabs.setCurrentIndex(1)
            return

        # Im Linksklick-Modus (Index 1) den angeklickten Knoten dauerhaft anzeigen
        if pick_mode == 1:
            if 0 <= node_id < self.base_mesh.n_points:
                self._last_hover_node = node_id
                self._show_node_info(node_id)

    def _extract_stress_tensor(self, mesh):
        zero_idx = 0

        if "S" in mesh.point_data and mesh.point_data["S"].ndim == 2 and mesh.point_data["S"].shape[1] == 6:
            return mesh.point_data["S"].astype(float)
        if "S_Mises" in mesh.point_data:
            tensor = np.zeros((mesh.n_points, 6), dtype=float)
            tensor[:, zero_idx] = mesh.point_data["S_Mises"]
            return tensor
        raise ValueError("Kein Spannungsfeld gefunden / No stress field found in .frd file.")

    def cancel_fatigue_analysis(self):
        self.cancel_requested = True
        self.btn_cancel.setEnabled(False)
        self.lbl_result.setText(self.tr_txt("status_cancelling"))

    def _calc_utilization_percent(self, damage_val):
        if damage_val <= 0.0:
            return 0.0
        slope_mode = self._get_slope_mode_key()
        k1 = self.spin_k1.value()
        if damage_val >= 1.0 or slope_mode == "dauerfest":
            k_eff = k1
        else:
            k_eff = (2.0 * k1 - 1.0) if slope_mode == "haibach" else self.spin_k2.value()
        return float((damage_val ** (1.0 / k_eff)) * 100.0)


    def run_fatigue_analysis(self):

        if not self.step_meshes or not self.csv_blocks:
            QMessageBox.warning(self, self.tr_txt("msg_warn_missing_title"), self.tr_txt("msg_warn_missing"))
            return

        # --- NEU: Prüfen, ob mindestens ein CSV-Block angehakt ist ---
        active_block_indices = [
            i for i in range(len(self.csv_blocks))
            if self.table_csv_blocks.item(i, 0) is None
            or self.table_csv_blocks.item(i, 0).checkState() == Qt.Checked
        ]
        if not active_block_indices:
            QMessageBox.warning(
                self,
                self.tr_txt("msg_warn_missing_title"),
                "Bitte mindestens einen CSV-Lastblock aktivieren." if self.lang == "de" else "Please enable at least one CSV load block."
            )
            return

        try:
            active_mappings, interp_cfg = self._collect_mapping_and_interp_cfg()
        except ValueError as err:
            QMessageBox.warning(self, self.tr_txt("msg_warn_map_title"), str(err))
            return
        self.active_interp_cfg = interp_cfg

        self.cancel_requested = False
        self.btn_calc.setEnabled(False)
        self.btn_cancel.setEnabled(True)

        try:
            self.progress.setValue(5)
            self.lbl_result.setText(self.tr_txt("status_superpos"))
            QApplication.processEvents()

            n_nodes = self.base_mesh.n_points
            hyp_keys = ("signed_mises_trace", "signed_mises_principal", "max_principal", "critical_plane")
            hyp_key = hyp_keys[self.combo_stress_hyp.currentIndex()]
            self.active_hyp_key = hyp_key
            close_res = self.chk_close_res.isChecked()


            if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                unit_tensors = interp_cfg["all_step_tensors"]
            else:
                unit_tensors = [
                    self._extract_stress_tensor(self.step_meshes[s]).astype(np.float32)
                    for s, _, _ in active_mappings
                ]

            npl_max_arr = np.full(n_nodes, float(self.fkm_params.get("n_pl_max", 1.5)), dtype=np.float64)
            k1_arr = np.full(n_nodes, self.spin_k1.value(), dtype=np.float32)
            k2_arr = np.full(n_nodes, self.spin_k2.value(), dtype=np.float32)
            nd_arr = np.full(n_nodes, self.spin_nd.value(), dtype=np.float64)
            sd_arr = np.full(n_nodes, np.inf, dtype=np.float32)
            m_fkm_arr = np.full(n_nodes, self.spin_m_fkm.value(), dtype=np.float32)
            rm_arr = np.full(n_nodes, self.spin_rm.value(), dtype=np.float32)
            rp02_arr = np.full(n_nodes, self.spin_rp02.value(), dtype=np.float32)
            jp_arr = np.full(n_nodes, self.spin_jp.value(), dtype=np.float32)
            mat_type_arr = np.full(n_nodes, self.fkm_params.get("mat_type", 0), dtype=np.int32)
            is_strain_arr = np.zeros(n_nodes, dtype=bool)
            e_mod_arr = np.full(n_nodes, 210000.0, dtype=np.float64)
            sf_p_arr = np.full(n_nodes, 900.0, dtype=np.float64)
            ef_p_arr = np.full(n_nodes, 0.59, dtype=np.float64)
            b_exp_arr = np.full(n_nodes, -0.087, dtype=np.float64)
            c_exp_arr = np.full(n_nodes, -0.58, dtype=np.float64)
            k_p_arr = np.full(n_nodes, 990.0, dtype=np.float64)
            n_p_arr = np.full(n_nodes, 0.15, dtype=np.float64)
            slope_arr = np.full(n_nodes, self._get_slope_mode_key(), dtype=object)
            ms_arr = np.full(n_nodes, self._get_ms_method_key(), dtype=object)
            active_node_mask = np.zeros(n_nodes, dtype=bool)

            # Maximale Vergleichsspannung für optionale FKM-Stützzahl n_sigma vorbereiten
            max_super_mises = None
            if any(p.get("fkm_params", {}).get("auto_n", False) and p["norm_code"] == "FKM" for p in self.parts_data):
                # Nur berechnen, falls FKM_Gradient_G noch nicht im Mesh gecacht ist!
                if "FKM_Gradient_G" not in self.base_mesh.point_data:
                    if interp_cfg["mode"] != "linear_superpos":
                        u_stack = np.stack(unit_tensors, axis=0)
                        sxx, syy, szz = u_stack[:, :, 0], u_stack[:, :, 1], u_stack[:, :, 2]
                        sxy, syz, sxz = u_stack[:, :, 3], u_stack[:, :, 4], u_stack[:, :, 5]
                        max_super_mises = np.max(
                            np.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2)
                                    + 3.0 * (sxy**2 + syz**2 + sxz**2)),
                            axis=0
                        )
                    else:
                        # Maximalen Betrag pro Kanal über alle aktiven Blöcke bestimmen
                        max_scales = np.zeros(len(active_mappings), dtype=np.float32)
                        for b_idx in active_block_indices:
                            df_b = self.csv_blocks[b_idx]["df"]
                            for m_i, (_, c, _) in enumerate(active_mappings):
                                col_max = float(np.max(np.abs(df_b[c].to_numpy(dtype=np.float32))))
                                if col_max > max_scales[m_i]:
                                    max_scales[m_i] = col_max

                        max_super_mises = np.zeros(n_nodes, dtype=np.float32)
                        for unit_t, scale in zip(unit_tensors, max_scales):
                            if scale > 0.0:
                                sxx, syy, szz = unit_t[:, 0] * scale, unit_t[:, 1] * scale, unit_t[:, 2] * scale
                                sxy, syz, sxz = unit_t[:, 3] * scale, unit_t[:, 4] * scale, unit_t[:, 5] * scale
                                max_super_mises = np.maximum(
                                    max_super_mises,
                                    np.sqrt(0.5 * ((sxx - syy)**2 + (syy - szz)**2 + (szz - sxx)**2)
                                            + 3.0 * (sxy**2 + syz**2 + sxz**2))
                                )
                    self.base_mesh.point_data["_Super_Mises_Preview"] = max_super_mises

            # Bauteil-Parameter knotenweise zuweisen (an Grenzflächen gilt konservativ das kleinere S_D)
            f_tot_arr = np.ones(n_nodes, dtype=np.float64)
            for p_idx, p in enumerate(self.parts_data):
                chk_item = self.table_parts.item(p_idx, 0)
                is_active = (chk_item.checkState() == Qt.Checked) if chk_item is not None else p.get("active", True)
                p["active"] = is_active
                if not is_active:
                    continue

                n_ids = p["node_ids"]
                active_node_mask[n_ids] = True
                fp = p.get("fkm_params", {})

                if p["norm_code"] in ("FKM", "STRAIN") and fp.get("auto_n", False) and max_super_mises is not None:
                    mat_i = fp.get("mat_type", 0)
                    rz_v = fp.get("rz", 1.0)
                    a_r, rm_min = [(0.22, 400.0), (0.06, 400.0), (0.22, 133.0)][mat_i]
                    k_r = 1.0 if rz_v <= 1.0 else float(np.clip(1.0 - a_r * np.log10(rz_v) * np.log10(2.0 * max(p["rm"], rm_min) / rm_min), 0.2, 1.0))
                    base_f = (k_r * fp.get("kv", 1.0) * fp.get("ks", 1.0)) / fp.get("jd", 1.0)
                    res_n = self._compute_nodal_support_factor(mat_idx=mat_i, rm_override=p["rm"])
                    if res_n is not None:
                        n_arr, _ = res_n
                        self.base_mesh.point_data["FKM_Support_Factor_n"] = n_arr
                        f_tot_part = (base_f * n_arr[n_ids]).astype(np.float32)
                        sd_part = (p["sd_base"] * f_tot_part).astype(np.float32)
                    else:
                        f_tot_part = np.full(len(n_ids), p.get("fkm_factor", 1.0), dtype=np.float32)
                        sd_part = (p["sd_base"] * f_tot_part).astype(np.float32)
                else:
                    f_tot_part = np.full(len(n_ids), p.get("fkm_factor", 1.0), dtype=np.float32)
                    sd_part = (p["sd_base"] * f_tot_part).astype(np.float32)

                overwrite = sd_part < sd_arr[n_ids]
                upd_nodes = n_ids[overwrite]
                npl_max_arr[upd_nodes] = float(fp.get("n_pl_max", 1.5)) if p["norm_code"] == "FKM" else 1.0
                sd_arr[upd_nodes] = sd_part[overwrite]
                k1_arr[upd_nodes] = p["k1"]
                k2_arr[upd_nodes] = p["k2"]
                nd_arr[upd_nodes] = p["nd"]
                m_fkm_arr[upd_nodes] = p["m_fkm"]
                rm_arr[upd_nodes] = p["rm"]
                rp02_arr[upd_nodes] = p["rp02"]
                jp_arr[upd_nodes] = p["jp"]
                mat_type_arr[upd_nodes] = p.get("fkm_params", {}).get("mat_type", 0)
                slope_arr[upd_nodes] = p["slope_mode"]
                ms_arr[upd_nodes] = p["ms_method"]
                is_st = bool(fp.get("is_strain", False))
                is_strain_arr[upd_nodes] = is_st
                if is_st:
                    f_tot_arr[upd_nodes] = f_tot_part[overwrite]
                    e_mod_arr[upd_nodes] = float(fp.get("e_mod", 210000.0))
                    sf_p_arr[upd_nodes] = float(fp.get("sf_p", 900.0))
                    ef_p_arr[upd_nodes] = float(fp.get("ef_p", 0.59))
                    b_exp_arr[upd_nodes] = float(fp.get("b_exp", -0.087))
                    c_exp_arr[upd_nodes] = float(fp.get("c_exp", -0.58))
                    k_p_arr[upd_nodes] = float(fp.get("k_p", 990.0))
                    n_p_arr[upd_nodes] = float(fp.get("n_p", 0.15))

            if not np.any(active_node_mask):
                raise ValueError("Bitte mindestens ein Bauteil in der Tabelle aktivieren.")
            sd_arr[~active_node_mask] = self.spin_sd.value() * self.fkm_factor
            self._node_arrays = {
                "k1": k1_arr, "k2": k2_arr, "nd": nd_arr, "sd": sd_arr,
                "m_fkm": m_fkm_arr, "rm": rm_arr, "rp02": rp02_arr,
                "mat_type": mat_type_arr, "slope": slope_arr, "ms": ms_arr
            }
            strain_cfg = {
                "is_strain": is_strain_arr, "e_mod": e_mod_arr, "sf_p": sf_p_arr,
                "ef_p": ef_p_arr, "b_exp": b_exp_arr, "c_exp": c_exp_arr,
                "k_p": k_p_arr, "n_p": n_p_arr, "f_tot": f_tot_arr
            }

            self._node_arrays["strain_cfg"] = strain_cfg


            surface_mask = None
            if self.chk_surface_only.isChecked() and hasattr(self, "surface_node_ids"):
                surface_mask = np.zeros(n_nodes, dtype=bool)
                surface_mask[self.surface_node_ids] = True

            max_abs_stress = np.zeros(n_nodes, dtype=np.float32)
            max_mises_stress = np.zeros(n_nodes, dtype=np.float32)
            mean_signed_stress = np.zeros(n_nodes, dtype=np.float32)
            damage_per_node = np.zeros(n_nodes, dtype=float)
            stat_util_max_all = np.zeros(n_nodes, dtype=np.float64)
            n_pl_crit_all = np.ones(n_nodes, dtype=np.float64)
            sigma_sk_crit_all = np.minimum(rp02_arr, rm_arr).astype(np.float64)
            triax_crit_all = np.full(n_nodes, 1.0 / 3.0, dtype=np.float64)

            n_workers = max(1, (os.cpu_count() or 2) - 1)


            start_method = "fork" if sys.platform.startswith("linux") else "spawn"
            mp_ctx = multiprocessing.get_context(start_method)

            n_blocks = len(active_block_indices)   # <--- HIER ÄNDERN (statt len(self.csv_blocks))
            active_step = 0                        # <--- NEU EINFÜGEN

            # ---> SCHLEIFE ÜBER ALLE CSV-LASTBLÖCKE <---
            for b_idx, blk in enumerate(self.csv_blocks):
                if b_idx not in active_block_indices:   # <--- NEU EINFÜGEN
                    continue                           # <--- NEU EINFÜGEN
                df_b = blk["df"]

                rep_widget = self.table_csv_blocks.cellWidget(b_idx, 2)
                block_repeats = rep_widget.value() if rep_widget is not None else blk["repeats"]

                if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                    load_vectors = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                elif interp_cfg["mode"] in ("1d_linear", "1d_pchip"):
                    load_vectors = [df_b[active_mappings[0][1]].to_numpy(dtype=np.float32)]
                else:
                    load_vectors = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                    if blk.get("matrix_weights") is None:
                        load_vectors = _reduce_monotone_load_steps(load_vectors)

                n_time = len(load_vectors[0])

                # Aktiven Block für Haigh-/Schädigungs-Plots merken
                if b_idx == max(0, self.table_csv_blocks.currentRow()):

                    self.active_unit_tensors = unit_tensors
                    self.active_load_vectors = load_vectors
                    self.active_matrix_weights = blk.get("matrix_weights")

                bytes_per_node = max(n_time * 6 * 4, 1)
                chunk_nodes = int(np.clip((40 * 1024 * 1024) // bytes_per_node, 100, 1000))
                tasks = [(s, min(s + chunk_nodes, n_nodes)) for s in range(0, n_nodes, chunk_nodes)]

                blk_max_abs = np.zeros(n_nodes, dtype=np.float32)
                blk_max_mises = np.zeros(n_nodes, dtype=np.float32)
                blk_mean_sig = np.zeros(n_nodes, dtype=np.float32)
                blk_dmg = np.zeros(n_nodes, dtype=float)
                done_nodes = 0

                self.progress.setValue(10)
                self.lbl_result.setText(
                    f"Block {active_step + 1}/{n_blocks} ({blk['name']}): 0/{n_nodes} Knoten"
                )
                QApplication.processEvents()

                with ProcessPoolExecutor(
                    max_workers=n_workers,
                    mp_context=mp_ctx,
                    initializer=_init_fatigue_worker,
                    initargs=(unit_tensors, load_vectors, hyp_key, close_res,
                              ms_arr, m_fkm_arr, rm_arr, k1_arr, k2_arr, nd_arr, sd_arr, slope_arr,
                              surface_mask, _CP_STEP_DEG, interp_cfg, active_node_mask,
                              blk.get("matrix_weights"),
                              rp02_arr, mat_type_arr, self.chk_auto_neuber.isChecked(), strain_cfg)
                ) as executor:
                    futures = [executor.submit(_fatigue_slice_worker, t) for t in tasks]
                    for fut in as_completed(futures):
                        if self.cancel_requested:
                            for f in futures:
                                f.cancel()
                            raise InterruptedError()

                        start, end, m_abs, m_mis, m_sig, d_sub = fut.result()
                        blk_max_abs[start:end] = m_abs
                        blk_max_mises[start:end] = m_mis
                        blk_mean_sig[start:end] = m_sig
                        blk_dmg[start:end] = d_sub

                        done_nodes += (end - start)
                        blk_frac = (active_step + done_nodes / n_nodes) / n_blocks   # <--- HIER ÄNDERN
                        self.progress.setValue(min(98, 10 + int(88 * blk_frac)))
                        self.lbl_result.setText(
                            f"Block {active_step + 1}/{n_blocks} ({blk['name']}): {done_nodes}/{n_nodes} Knoten"   # <--- HIER ÄNDERN
                        )
                        QApplication.processEvents()

                # Teilschädigung des Blocks mit Block-Repeats multiplizieren & aufsummieren
                damage_per_node += blk_dmg * block_repeats
                # Statischen FKM-Nachweis für diesen Lastblock auswerten
                blk_stat_util, blk_n_pl, blk_sigma_sk, blk_triax = self._compute_static_fkm_utilization(
                    blk_max_mises, rp02_arr, rm_arr, jp_arr, mat_type_arr,
                    unit_tensors, load_vectors, interp_cfg, npl_max_arr
                )
                # Dort übernehmen, wo dieser Block die höchste statische Auslastung a_SK erzeugt
                more_crit = blk_stat_util > stat_util_max_all
                stat_util_max_all[more_crit] = blk_stat_util[more_crit]
                n_pl_crit_all[more_crit] = blk_n_pl[more_crit]
                sigma_sk_crit_all[more_crit] = blk_sigma_sk[more_crit]
                triax_crit_all[more_crit] = blk_triax[more_crit]

                max_abs_stress = np.maximum(max_abs_stress, blk_max_abs)
                max_mises_stress = np.maximum(max_mises_stress, blk_max_mises)
                mean_signed_stress += blk_mean_sig / n_blocks
                active_step += 1   # <--- NEU EINFÜGEN

            self.base_mesh.point_data["Max_Signed_Mises_MPa"] = max_abs_stress
            self.base_mesh.point_data["Max_Mean_Stress_MPa"] = mean_signed_stress
            self.base_mesh.point_data["Max_vonMises_Static_MPa"] = max_mises_stress



            # stat_util = (max_mises_stress / np.maximum(rp02_arr / jp_arr, 1e-6)) * 100.0
            # self.base_mesh.point_data["Static_Utilization_Percent"] = stat_util

            stat_util = stat_util_max_all
            self.base_mesh.point_data["Static_Utilization_Percent"] = stat_util
            self.base_mesh.point_data["FKM_Plastic_Support_npl"] = n_pl_crit_all
            self.base_mesh.point_data["FKM_Static_Strength_SK_MPa"] = sigma_sk_crit_all
            self.base_mesh.point_data["Triaxiality_h"] = triax_crit_all
            self.base_mesh.point_data["Damage_D"] = damage_per_node
            with np.errstate(divide="ignore"):
                repeats = np.where(damage_per_node > 0, 1.0 / damage_per_node, np.inf)
            self.base_mesh.point_data["Repeats_to_Failure"] = repeats

            k_arr = np.where(
                slope_arr == "dauerfest", k1_arr,
                np.where(damage_per_node >= 1.0, k1_arr,
                         np.where(slope_arr == "haibach", 2.0 * k1_arr - 1.0, k2_arr))
            )
            util_pct = np.where(damage_per_node > 0.0, (damage_per_node ** (1.0 / k_arr)) * 100.0, 0.0)
            self.base_mesh.point_data["Utilization_Percent"] = util_pct


            self.analysis_done = True
            self.act_export_vtu.setEnabled(True)
            self.act_export_hotspots.setEnabled(True)
            self.act_export_report.setEnabled(True)
            self.act_save_results.setEnabled(True)
            self.act_compare_results.setEnabled(True)

            self.progress.setValue(100)
            self._refresh_field_dropdown()

            max_d = float(np.max(damage_per_node))
            min_rep = float(np.min(repeats))
            h_node = int(np.argmax(damage_per_node))
            self.spin_haigh_node.setValue(h_node)
            self.update_haigh_plot()
            max_util = self._calc_utilization_percent(max_d)
            max_stat_util = float(np.max(stat_util))
            # is_real_yielding = bool(np.any(max_mises_stress > rp02_arr))  nur gegen streckgrenze
            is_real_yielding = bool(np.any(max_mises_stress > sigma_sk_crit_all)) # gegen fkm stat. grenze
            if is_real_yielding:
                stat_warn = " (FLIESSEN!)"
            elif max_stat_util > 100.0:
                stat_warn = " (STAT. GRENZE!)"
            else:
                stat_warn = ""
            stat_tag = f" | Stat. a_SK: {max_stat_util:.1f}%{stat_warn}"
            base_status = self.tr_txt("status_done").format(node=h_node, max_d=max_d, min_rep=min_rep)
            self.lbl_result.setText(f"{base_status} | Auslastung a_BK: {max_util:.1f}%{stat_tag}")


        except InterruptedError:
            self.progress.setValue(0)
            self.analysis_done = False
            self.act_export_vtu.setEnabled(False)
            self.act_export_hotspots.setEnabled(False)
            self.act_export_report.setEnabled(False)
            self.act_save_results.setEnabled(False)
            self.act_compare_results.setEnabled(False)
            self.lbl_result.setText(self.tr_txt("status_cancelled"))

        except Exception as e:
            self.progress.setValue(0)
            QMessageBox.critical(self, self.tr_txt("msg_err_calc_title"), self.tr_txt("msg_err_calc") + NL + str(e))

        finally:
            self.btn_calc.setEnabled(True)
            self.btn_cancel.setEnabled(False)

    def jump_to_hotspot_haigh(self):
        if self.analysis_done and self.base_mesh is not None:
            h_node = int(np.argmax(self.base_mesh.point_data["Damage_D"]))
            self.spin_haigh_node.setValue(h_node)

    def _get_node_fatigue_params(self, node_id):
        """Liefert die exakten Material- & Wöhlerlinien-Parameter für node_id (inkl. Bauteil-Zuordnung)."""
        na = getattr(self, "_node_arrays", None)
        if na is not None and 0 <= node_id < len(na["sd"]):
            return (
                float(na["k1"][node_id]),
                float(na["k2"][node_id]),
                float(na["nd"][node_id]),
                float(na["sd"][node_id]),
                str(na["slope"][node_id]),
                str(na["ms"][node_id]),
                float(na["m_fkm"][node_id]),
                float(na["rm"][node_id]),
            )

        # Fallback vor der ersten Berechnung: passendes Bauteil in parts_data suchen
        for p in getattr(self, "parts_data", []):
            if p.get("active", True) and p.get("node_ids") is not None:
                if np.any(p["node_ids"] == node_id):
                    return (
                        float(p["k1"]),
                        float(p["k2"]),
                        float(p["nd"]),
                        float(p["sd_base"] * p.get("fkm_factor", 1.0)),
                        str(p["slope_mode"]),
                        str(p["ms_method"]),
                        float(p["m_fkm"]),
                        float(p["rm"]),
                    )

        # Standard-Fallback auf aktuelle UI-Werte
        return (
            self.spin_k1.value(),
            self.spin_k2.value(),
            self.spin_nd.value(),
            self.spin_sd.value() * self.fkm_factor,
            self._get_slope_mode_key(),
            self._get_ms_method_key(),
            self.spin_m_fkm.value(),
            self.spin_rm.value(),
        )

    def update_haigh_plot(self):
        if not getattr(self, "active_unit_tensors", None):
            return
        node_id = self.spin_haigh_node.value()

        self.haigh_fig.clear()
        self.haigh_pinned_idx = None
        ax = self.haigh_fig.add_subplot(111)

        k1, k2, nd, sd, slope_mode, ms_method, m_fkm, rm = self._get_node_fatigue_params(node_id)
        close_res = self.chk_close_res.isChecked()

        interp_cfg = getattr(self, "active_interp_cfg", None)
        mat_w = getattr(self, "active_matrix_weights", None)

        auto_neuber = self.chk_auto_neuber.isChecked()
        na = getattr(self, "_node_arrays", None)
        rp02_node = (
            float(na["rp02"][node_id])
            if (na is not None and "rp02" in na and 0 <= node_id < len(na["rp02"]))
            else self.spin_rp02.value()
        )
        mat_type_node = (
            int(na["mat_type"][node_id])
            if (na is not None and "mat_type" in na and 0 <= node_id < len(na["mat_type"]))
            else self.fkm_params.get("mat_type", 0)
        )

        # Wiederholungsfaktor des aktuell gewählten CSV-Blocks auslesen
        cur_blk_row = self.table_csv_blocks.currentRow()
        if 0 <= cur_blk_row < self.table_csv_blocks.rowCount():
            rep_w = self.table_csv_blocks.cellWidget(cur_blk_row, 2)
            rep_factor = rep_w.value() if rep_w is not None else 1.0
        else:
            rep_factor = 1.0

        comp_label = ""
        if self.active_hyp_key == "critical_plane":
            tensor_1d = _evaluate_tensor_block(
                interp_cfg, self.active_unit_tensors, self.active_load_vectors, np.array([node_id])
            )[0]
            scfg = na.get("strain_cfg") if na is not None else None
            sp_node = (
                {k: float(scfg[k][node_id]) for k in ("e_mod", "sf_p", "ef_p", "b_exp", "c_exp", "k_p", "n_p", "f_tot")}
                if (scfg is not None and 0 <= node_id < len(scfg["is_strain"]) and scfg["is_strain"][node_id])
                else None
            )
            _, (_, _, _, plot_pack, use_tau_plot) = evaluate_critical_plane_node(
                tensor_1d, close_res, ms_method, m_fkm, rm, k1, k2, nd, sd, slope_mode,
                need_plot=True, matrix_weights=mat_w, auto_neuber=auto_neuber,
                rp02=rp02_node, mat_type=mat_type_node, strain_params=sp_node
            )
            if plot_pack is None:
                ax.set_title(self.tr_txt("haigh_no_cycles").format(node=node_id))
                self.haigh_canvas.draw()
                return
            collective, sd, m_fkm, rm = plot_pack

            if self.lang == "de":
                comp_label = " (Schub-Anteil τ)" if use_tau_plot else " (Normal-Anteil σ)"
            else:
                comp_label = " (Shear part τ)" if use_tau_plot else " (Normal part σ)"
        else:
            signed_1d, _ = compute_chunk_stress_history(
                self.active_unit_tensors,
                self.active_load_vectors,
                slice(node_id, node_id + 1),
                self.active_hyp_key,
                interp_cfg=interp_cfg
            )
            if mat_w is not None:
                s_seq = signed_1d[0]
                collective = pd.DataFrame({"from": s_seq[0::2], "to": s_seq[1::2]})
            else:
                collective = extract_closed_collective(signed_1d[0], close_residuals=close_res)
            if len(collective) == 0:
                ax.set_title(self.tr_txt("haigh_no_cycles").format(node=node_id))
                self.haigh_canvas.draw()
                return

        f_vals = collective["from"].to_numpy()
        t_vals = collective["to"].to_numpy()
        sa = 0.5 * np.abs(t_vals - f_vals)
        sm = 0.5 * (t_vals + f_vals)
        scfg = na.get("strain_cfg") if na is not None else None
        if scfg is not None and 0 <= node_id < len(scfg["is_strain"]) and scfg["is_strain"][node_id]:
            d_single = compute_swt_strain_damage(
                sa, sm, float(scfg["e_mod"][node_id]), float(scfg["sf_p"][node_id]),
                float(scfg["ef_p"][node_id]), float(scfg["b_exp"][node_id]),
                float(scfg["c_exp"][node_id]), float(scfg["k_p"][node_id]),
                float(scfg["n_p"][node_id]), nd, use_neuber=auto_neuber,
                f_tot=float(scfg["f_tot"][node_id]) if "f_tot" in scfg else 1.0
            )
            sa_eq = sa.copy()
        else:
            if auto_neuber:
                sa, sm = apply_auto_neuber_correction(sa, sm, rm, rp02_node, mat_type_node)
            sa_eq = transform_mean_stress(sa, sm, ms_method, m_fkm, rm)
            d_single = compute_cycle_damage(sa_eq, k1, k2, nd, sd, slope_mode)

        d_cycles = ((d_single * mat_w) if mat_w is not None else d_single) * rep_factor
        plot_d = float(np.sum(d_cycles))
        total_d = max(plot_d, 1e-30)

        self.haigh_data = {
            "sm": sm,
            "sa": sa,
            "sa_eq": sa_eq,
            "d_i": d_cycles,
            "weights": (mat_w * rep_factor) if mat_w is not None else np.full_like(d_cycles, rep_factor),
            "share": 100.0 * d_cycles / total_d
        }

        sm_grid = np.linspace(-rm * 0.8, rm * 0.95, 250)
        if ms_method == "none":
            sa_limit = np.full_like(sm_grid, sd)
        elif ms_method == "goodman":
            sa_limit = np.maximum(sd * (1.0 - sm_grid / rm), 0.0)
        elif ms_method == "dnvgl_0361":
            m2 = m_fkm / 3.0
            sa_limit = np.zeros_like(sm_grid)
            s_r0 = sd / (1.0 + m_fkm)
            for i, mv in enumerate(sm_grid):
                if mv <= -sd:
                    sa_limit[i] = sd
                elif mv <= s_r0:
                    sa_limit[i] = sd - m_fkm * mv
                else:
                    sa_limit[i] = max(s_r0 - m2 * (mv - s_r0), 0.0)
        else:
            m2 = m_fkm / 3.0
            sa_limit = np.zeros_like(sm_grid)
            s_r0 = sd / (1.0 + m_fkm)
            s_r05 = s_r0 * (1.0 + m2) / (1.0 + 3.0 * m2)
            sm_r05 = 3.0 * s_r05
            for i, mv in enumerate(sm_grid):
                if mv <= 0.0:
                    sa_limit[i] = sd - m_fkm * mv
                elif mv <= s_r0:
                    sa_limit[i] = sd - m_fkm * mv
                elif mv <= sm_r05:
                    sa_limit[i] = s_r0 - m2 * (mv - s_r0)
                else:
                    sa_limit[i] = s_r05

        ax.plot(sm_grid, sa_limit, "g-", lw=2, label=self.tr_txt("haigh_leg_sd").format(sd=sd))
        ax.plot((0, rm), (rm, 0), "r--", lw=1.2, label=self.tr_txt("haigh_leg_rm").format(rm=rm))
        ax.plot((0, rm * 0.6), (0, rm * 0.6), ":", color="gray", lw=1, label=self.tr_txt("haigh_leg_r0"))
        ax.axvline(0, color="gray", ls=":", lw=1, label=self.tr_txt("haigh_leg_rm1"))

        c_vals = np.maximum(d_cycles, 1e-18)
        self.haigh_scatter = ax.scatter(
            sm, sa, c=np.log10(c_vals), cmap="plasma", s=45, edgecolors="k", linewidths=0.5, zorder=5
        )
        cbar = self.haigh_fig.colorbar(self.haigh_scatter, ax=ax)
        cbar.set_label(self.tr_txt("haigh_cbar"))

        self.haigh_hover_marker, = ax.plot((), (), "o", ms=11, mfc="none", mec="cyan", mew=2, zorder=6)
        self.haigh_pin_marker, = ax.plot((), (), "X", ms=12, mfc="yellow", mec="black", mew=1.5, zorder=7)

        self.haigh_annot = ax.annotate(
            "", xy=(0, 0), xytext=(15, 15), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.4", fc="#222222", ec="yellow", lw=1.2),
            color="white", fontsize=8.5, zorder=10
        )
        self.haigh_annot.set_visible(False)

        blk_name = self.csv_blocks[cur_blk_row]["name"] if 0 <= cur_blk_row < len(self.csv_blocks) else ""
        blk_tag = f" | Block: {blk_name}" if blk_name else ""

        if self.analysis_done and self.base_mesh is not None and "Damage_D" in self.base_mesh.point_data:
            mesh_total_d = float(self.base_mesh.point_data["Damage_D"][node_id])
            title_str = self.tr_txt("haigh_title").format(node=node_id, total_d=mesh_total_d) + blk_tag
            if not np.isclose(mesh_total_d, plot_d, rtol=1e-3):
                lbl_plot = "D_Block"
                title_str += f" [{lbl_plot}{comp_label}: {plot_d:.3e}]"
        else:
            title_str = self.tr_txt("haigh_title").format(node=node_id, total_d=plot_d) + blk_tag + comp_label

        ax.set_title(title_str)
        ax.set_xlabel(self.tr_txt("haigh_xlabel"))
        ax.set_ylabel(self.tr_txt("haigh_ylabel"))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        self.haigh_canvas.draw()
        self.update_rfm_plot()
        self.update_damage_time_plot()


    def update_woehler_plot(self):
        if not hasattr(self, "woehler_fig"):
            return

        self.woehler_fig.clear()
        ax = self.woehler_fig.add_subplot(111)

        node_id = self.spin_haigh_node.value()
        cur_blk_row = self.table_csv_blocks.currentRow()
        blk_name = self.csv_blocks[cur_blk_row]["name"] if 0 <= cur_blk_row < len(self.csv_blocks) else ""
        blk_tag = f" | Block: {blk_name}" if (blk_name and self.analysis_done) else ""
        na = getattr(self, "_node_arrays", None)
        scfg = na.get("strain_cfg") if na is not None else None

        # Prüfen, ob für den gewählten Knoten (oder aktuell selektiertes Bauteil) das Dehnungskonzept aktiv ist
        is_strain_node = False
        if scfg is not None and 0 <= node_id < len(scfg["is_strain"]) and scfg["is_strain"][node_id]:
            is_strain_node = True
            e_mod = float(scfg["e_mod"][node_id])
            sf_p = float(scfg["sf_p"][node_id])
            ef_p = float(scfg["ef_p"][node_id])
            b_exp = float(scfg["b_exp"][node_id])
            c_exp = float(scfg["c_exp"][node_id])
            k_p = float(scfg["k_p"][node_id])
            n_p = float(scfg["n_p"][node_id])
            nd_cut = float(na["nd"][node_id])
        else:
            p_idx = self._get_selected_part_index()
            p_cur = self.parts_data[p_idx] if 0 <= p_idx < len(getattr(self, "parts_data", [])) else {}
            fp = p_cur.get("fkm_params", self.fkm_params)
            if fp.get("is_strain", False):
                is_strain_node = True
                e_mod = float(fp.get("e_mod", 210000.0))
                sf_p = float(fp.get("sf_p", 900.0))
                ef_p = float(fp.get("ef_p", 0.59))
                b_exp = float(fp.get("b_exp", -0.087))
                c_exp = float(fp.get("c_exp", -0.58))
                k_p = float(fp.get("k_p", 990.0))
                n_p = float(fp.get("n_p", 0.15))
                nd_cut = float(p_cur.get("nd", self.spin_nd.value()))

        if is_strain_node:
            f_tot_plot = (
                float(scfg["f_tot"][node_id])
                if (scfg is not None and "f_tot" in scfg and 0 <= node_id < len(scfg["f_tot"]))
                else float(self.fkm_factor)
            )
            n_grid = np.geomspace(1e1, 1e8, 200)
            two_n = 2.0 * n_grid
            eps_el = (sf_p / e_mod) * (two_n ** b_exp) * f_tot_plot
            eps_pl = ef_p * (two_n ** c_exp) * f_tot_plot
            eps_tot = eps_el + eps_pl

            ax.loglog(n_grid, eps_tot, "b-", lw=2.2,
                      label="Gesamtdehnung ε_a,ges (Manson-Coffin-Basquin)" if self.lang == "de" else "Total Strain ε_a,tot")
            ax.loglog(n_grid, eps_el, "g--", lw=1.4,
                      label=f"Elastisch ε_a,el (b={b_exp:.3f})" if self.lang == "de" else f"Elastic ε_a,el (b={b_exp:.3f})")
            ax.loglog(n_grid, eps_pl, "r:", lw=1.5,
                      label=f"Plastisch ε_a,pl (c={c_exp:.3f})" if self.lang == "de" else f"Plastic ε_a,pl (c={c_exp:.3f})")

            # Übergangsschwingspielzahl N_t (wo eps_el == eps_pl) markieren
            if abs(b_exp - c_exp) > 1e-6:
                n_trans = 0.5 * ((ef_p * e_mod / max(sf_p, 1.0)) ** (1.0 / (b_exp - c_exp)))
                if 1e1 <= n_trans <= 1e8:
                    eps_t = 2.0 * (sf_p / e_mod) * ((2.0 * n_trans) ** b_exp) * f_tot_plot
                    ax.loglog([n_trans], [eps_t], "ko", ms=6, label=f"Übergang N_t = {n_trans:.2e}")

            if self.analysis_done and self.haigh_data is not None:
                sa_el = self.haigh_data["sa"]
                d_i = self.haigh_data["d_i"]
                valid = sa_el > 1e-6
                if np.any(valid):
                    inv_n = 1.0 / max(n_p, 1e-4)
                    if self.chk_auto_neuber.isChecked():
                        dse = 2.0 * sa_el[valid]
                        tgt = (dse ** 2) / e_mod
                        dsig = np.minimum(dse, 2.0 * k_p * ((dse / e_mod) ** n_p))
                        for _ in range(20):
                            pl = 2.0 * (((0.5 * dsig) / k_p) ** inv_n)
                            fv = (dsig ** 2) / e_mod + dsig * pl - tgt
                            dfv = (2.0 * dsig) / e_mod + (1.0 + inv_n) * pl
                            dsig = np.maximum(dsig - fv / np.maximum(dfv, 1e-12), 1e-9)
                        sa_r = 0.5 * dsig
                    else:
                        sa_r = sa_el[valid]
                    eps_cyc = (sa_r / e_mod) + ((sa_r / k_p) ** inv_n)
                    d_v = d_i[valid]
                    n_i = np.where(d_v > 0, 1.0 / np.maximum(d_v, 1e-12), max(nd_cut, 1e8))
                    ax.scatter(n_i, eps_cyc, c="orange", edgecolors="k", s=45, zorder=7,
                               label=f"Schwingspiele Node {node_id}" if self.lang == "de" else f"Cycles Node {node_id}")

            ax.set_title(
                f"Dehnungswöhlerlinie (Node {node_id}{blk_tag}, f_tot={f_tot_plot:.2f})"
                if self.lang == "de" else
                f"Strain-Life Curve (Node {node_id}{blk_tag}, f_tot={f_tot_plot:.2f})"
            )
            ax.set_xlabel("Schwingspielzahl N [-]" if self.lang == "de" else "Cycles to Failure N [-]")
            ax.set_ylabel("Dehnungsamplitude ε_a [-]" if self.lang == "de" else "Strain Amplitude ε_a [-]")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="upper right", fontsize=8.5)
            self.woehler_canvas.draw()
            return


        # --- Standard: Spannungs-Wöhlerlinie ---
        k1, k2, nd, sd, slope_mode, _, _, _ = self._get_node_fatigue_params(node_id)

        n_left = np.geomspace(1e3, nd, 80)
        sa_left = sd * (nd / n_left) ** (1.0 / k1)

        n_right = np.geomspace(nd, 1e9, 80)
        if slope_mode == "dauerfest":
            sa_right = np.full_like(n_right, sd)
            k2_label = "∞"
        else:
            eff_k2 = (2.0 * k1 - 1.0) if slope_mode == "haibach" else k2
            sa_right = sd * (nd / n_right) ** (1.0 / eff_k2)
            k2_label = f"{eff_k2:.2f}"

        ax.loglog(
            np.concatenate([n_left, n_right]),
            np.concatenate([sa_left, sa_right]),
            "b-", lw=2.2,
            label=self.tr_txt("woehler_leg_curve").format(k1=k1, k2=k2_label)
        )
        ax.loglog(
            [nd], [sd], "ro", ms=8, zorder=6,
            label=self.tr_txt("woehler_leg_knee").format(nd=nd, sd=sd)
        )
        ax.axhline(sd, color="gray", ls="--", lw=0.9, alpha=0.6)
        ax.axvline(nd, color="gray", ls="--", lw=0.9, alpha=0.6)

        if self.analysis_done and self.haigh_data is not None:
            sa_eq = self.haigh_data["sa_eq"]
            d_i = self.haigh_data["d_i"]
            valid = sa_eq > 0
            if np.any(valid):
                sa_v = sa_eq[valid]
                d_v = d_i[valid]
                n_i = np.where(d_v > 0, 1.0 / np.maximum(d_v, 1e-12), 1e9)
                ax.scatter(
                    n_i, sa_v, c="orange", edgecolors="k", s=45, zorder=7,
                    label=self.tr_txt("woehler_leg_cycles").format(node=node_id)
                )
            ax.set_title(self.tr_txt("woehler_title").format(node=node_id) + blk_tag)
        else:
            ax.set_title(self.tr_txt("woehler_title_preview"))

        ax.set_xlabel(self.tr_txt("woehler_xlabel"))
        ax.set_ylabel(self.tr_txt("woehler_ylabel"))
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)
        self.woehler_canvas.draw()


    def update_rfm_plot(self):
        if not hasattr(self, "rfm_fig"):
            return

        self.rfm_fig.clear()
        ax = self.rfm_fig.add_subplot(111)

        if not self.analysis_done or self.haigh_data is None or len(self.haigh_data["sa"]) == 0:
            ax.set_title("Keine Schwingspieldaten vorhanden" if self.lang == "de" else "No cycle data available")
            self.rfm_canvas.draw()
            return

        node_id = self.spin_haigh_node.value()
        sm = self.haigh_data["sm"]
        sa = self.haigh_data["sa"]
        d_i = self.haigh_data["d_i"]
        n_bins = self.spin_rfm_bins.value()
        mode = self.combo_rfm_mode.currentIndex()

        # Wiederholungsfaktor des aktuell gewählten CSV-Blocks berücksichtigen
        cur_blk_row = self.table_csv_blocks.currentRow()
        if 0 <= cur_blk_row < self.table_csv_blocks.rowCount():
            rep_w = self.table_csv_blocks.cellWidget(cur_blk_row, 2)
            rep_factor = rep_w.value() if rep_w is not None else 1.0
        else:
            rep_factor = 1.0

        cyc_weights = self.haigh_data.get("weights", np.ones_like(sa))

        if mode in (0, 1):
            x_vals, y_vals = sm, sa
            x_lbl = "Mittelspannung σ_m [MPa]" if self.lang == "de" else "Mean Stress σ_m [MPa]"
            y_lbl = "Spannungsamplitude σ_a [MPa]" if self.lang == "de" else "Stress Amplitude σ_a [MPa]"
            weights = (cyc_weights * rep_factor) if mode == 0 else (d_i * rep_factor)
            c_lbl = "Schwingspiele N [-]" if (self.lang == "de" and mode == 0) else (
                "Cycle Count N [-]" if mode == 0 else ("Schädigung D [-]" if self.lang == "de" else "Damage D [-]")
            )
        else:
            x_vals = sm - sa
            y_vals = sm + sa
            x_lbl = "Unterspannung σ_min (Von) [MPa]" if self.lang == "de" else "Min Stress σ_min (From) [MPa]"
            y_lbl = "Oberspannung σ_max (Nach) [MPa]" if self.lang == "de" else "Max Stress σ_max (To) [MPa]"
            weights = cyc_weights * rep_factor
            c_lbl = "Schwingspiele N [-]" if self.lang == "de" else "Cycle Count N [-]"

        x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
        y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
        if np.isclose(x_min, x_max):
            x_min -= 1.0
            x_max += 1.0
        if np.isclose(y_min, y_max):
            y_min -= 1.0
            y_max += 1.0

        hist, xedges, yedges = np.histogram2d(
            x_vals, y_vals, bins=n_bins, range=[[x_min, x_max], [y_min, y_max]], weights=weights
        )
        masked_hist = np.ma.masked_where(hist <= 0, hist)

        from matplotlib.colors import LogNorm
        pos_vals = hist[hist > 0]
        use_log = len(pos_vals) > 0 and (np.max(pos_vals) / max(np.min(pos_vals), 1e-30) > 50.0)
        norm = LogNorm(vmin=float(np.min(pos_vals)), vmax=float(np.max(pos_vals))) if use_log else None

        mesh = ax.pcolormesh(xedges, yedges, masked_hist.T, cmap="YlOrRd", norm=norm, edgecolors="face")
        cbar = self.rfm_fig.colorbar(mesh, ax=ax)
        cbar.set_label(c_lbl)

        if mode == 2:
            lim_min, lim_max = min(x_min, y_min), max(x_max, y_max)
            ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", lw=1.0, alpha=0.5)

        blk_name = self.csv_blocks[cur_blk_row]["name"] if 0 <= cur_blk_row < len(self.csv_blocks) else ""
        blk_tag = f" | Block: {blk_name}" if blk_name else ""
        ax.set_title(
            f"Rainflow-Matrix (Node {node_id}{blk_tag})"
            if self.lang == "de" else
            f"Rainflow Matrix (Node {node_id}{blk_tag})"
        )

        ax.set_xlabel(x_lbl)
        ax.set_ylabel(y_lbl)
        ax.grid(True, alpha=0.25)
        self.rfm_canvas.draw()

    def update_damage_time_plot(self):
        if not hasattr(self, "dmg_time_fig"):
            return

        self.dmg_time_fig.clear()
        ax1 = self.dmg_time_fig.add_subplot(211)
        ax2 = self.dmg_time_fig.add_subplot(212, sharex=ax1)

        if not self.analysis_done or not getattr(self, "active_unit_tensors", None):
            ax1.set_title("Keine Berechnungsdaten vorhanden" if self.lang == "de" else "No analysis data available")
            self.dmg_time_canvas.draw()
            return

        node_id = self.spin_haigh_node.value()
        first_load = self.active_load_vectors[0]
        n_time = len(first_load)

        # Zeitachse aus CSV übernehmen (falls vorhanden)
        time_cols = [c for c in self.df_csv.columns if "time" in c.lower() or "zeit" in c.lower()] if self.df_csv is not None else []
        if time_cols and len(self.df_csv) == n_time:
            t_col_name = time_cols[0]
            t_arr = self.df_csv[t_col_name].to_numpy(dtype=float)
            t_lbl = t_col_name
        else:
            t_arr = np.arange(n_time, dtype=float)
            t_lbl = "Zeit / Schritt" if self.lang == "de" else "Time / Step"

        # Spannungsverlauf sig(t) des gewählten Knotens ermitteln
        k1, k2, nd, sd, slope_mode, ms_method, m_fkm, rm = self._get_node_fatigue_params(node_id)
        close_res = self.chk_close_res.isChecked()
        auto_neuber = self.chk_auto_neuber.isChecked()

        na = getattr(self, "_node_arrays", None)
        scfg = na.get("strain_cfg") if na is not None else None
        is_strain_node = bool(scfg is not None and 0 <= node_id < len(scfg["is_strain"]) and scfg["is_strain"][node_id])
        if is_strain_node:
            sp_node = {k: float(scfg[k][node_id]) for k in ("e_mod", "sf_p", "ef_p", "b_exp", "c_exp", "k_p", "n_p")}
            sp_node["f_tot"] = float(scfg["f_tot"][node_id]) if "f_tot" in scfg else 1.0
        else:
            sp_node = None

        rp02_node = (
            float(na["rp02"][node_id])
            if (na is not None and "rp02" in na and 0 <= node_id < len(na["rp02"]))
            else self.spin_rp02.value()
        )
        mat_type_node = (
            int(na["mat_type"][node_id])
            if (na is not None and "mat_type" in na and 0 <= node_id < len(na["mat_type"]))
            else self.fkm_params.get("mat_type", 0)
        )

        interp_cfg = getattr(self, "active_interp_cfg", None)
        if self.active_hyp_key == "critical_plane":
            tensor_1d = _evaluate_tensor_block(
                interp_cfg, self.active_unit_tensors, self.active_load_vectors, np.array([node_id])
            )[0]
            _, (_, _, eq_sig, _, _) = evaluate_critical_plane_node(
                tensor_1d, close_res, ms_method, m_fkm, rm, k1, k2, nd, sd, slope_mode,
                need_plot=False, auto_neuber=auto_neuber, rp02=rp02_node,
                mat_type=mat_type_node, return_history=True, strain_params=sp_node
            )
            sig_t = np.asarray(eq_sig, dtype=float)
            sig_lbl = "Äquiv. Schnittebenen-Spannung [MPa]" if self.lang == "de" else "Equiv. Plane Stress [MPa]"
        else:
            signed_1d, _ = compute_chunk_stress_history(
                self.active_unit_tensors, self.active_load_vectors, slice(node_id, node_id + 1),
                self.active_hyp_key, interp_cfg=interp_cfg
            )
            sig_t = np.asarray(signed_1d[0], dtype=float)
            sig_lbl = "Vergleichsspannung [MPa]" if self.lang == "de" else "Equivalent Stress [MPa]"

        # Umkehrpunkte inkl. Zeitindizes bestimmen und Rainflow mit Zeitstempel ausführen
        keep_mask = np.ones(n_time, dtype=bool)
        if n_time > 2:
            d1 = np.diff(sig_t[:-1])
            d2 = np.diff(sig_t[1:])
            keep_mask[1:-1] = (d1 * d2) < 0
        tp_idx = np.flatnonzero(keep_mask)
        tp_vals = sig_t[tp_idx]

        stack = []
        events = []
        for idx_t, val in zip(tp_idx, tp_vals):
            stack.append((int(idx_t), float(val)))
            while len(stack) >= 4:
                i4, v4 = stack[-4]
                i3, v3 = stack[-3]
                i2, v2 = stack[-2]
                i1, v1 = stack[-1]
                d0 = abs(v3 - v4)
                d1 = abs(v2 - v3)
                d2 = abs(v1 - v2)
                if d1 <= d0 and d1 <= d2:
                    events.append((int(idx_t), i3, v3, i2, v2))
                    del stack[-3:-1]
                else:
                    break

        if close_res and len(stack) >= 2:
            res_vals = np.array([v for _, v in stack], dtype=float)
            ext_pos = int(np.argmax(np.abs(res_vals)))
            reord_raw = stack[ext_pos:] + stack[:ext_pos + 1]
            reord = [reord_raw[0]]
            for k in range(1, len(reord_raw) - 1):
                if (reord_raw[k][1] - reord[-1][1]) * (reord_raw[k + 1][1] - reord_raw[k][1]) < 0.0:
                    reord.append(reord_raw[k])
            if abs(reord_raw[-1][1] - reord[-1][1]) > 1e-12:
                reord.append(reord_raw[-1])
            rem = []
            for idx_t, val in reord:
                rem.append((idx_t, val))
                while len(rem) >= 4:
                    i4, v4 = rem[-4]
                    i3, v3 = rem[-3]
                    i2, v2 = rem[-2]
                    i1, v1 = rem[-1]
                    d0 = abs(v3 - v4)
                    d1 = abs(v2 - v3)
                    d2 = abs(v1 - v2)
                    if d1 <= d0 and d1 <= d2:
                        events.append((n_time - 1, i3, v3, i2, v2))
                        del rem[-3:-1]
                    else:
                        break
            for p in range(len(rem) // 2):
                ia, va = rem[p]
                ib, vb = rem[p + 1]
                events.append((n_time - 1, ia, va, ib, vb))

        # Wiederholungsfaktor des aktuell gewählten CSV-Blocks
        cur_blk_row = self.table_csv_blocks.currentRow()
        if 0 <= cur_blk_row < self.table_csv_blocks.rowCount():
            rep_w = self.table_csv_blocks.cellWidget(cur_blk_row, 2)
            rep_factor = rep_w.value() if rep_w is not None else 1.0
        else:
            rep_factor = 1.0

        dmg_cum = np.zeros(n_time, dtype=float)
        cycle_records = []
        if events:
            f_arr = np.array([v_a for (_, _, v_a, _, _) in events], dtype=float)
            t_arr_v = np.array([v_b for (_, _, _, _, v_b) in events], dtype=float)
            sa = 0.5 * np.abs(t_arr_v - f_arr)
            sm = 0.5 * (t_arr_v + f_arr)

            if is_strain_node:
                d_single = compute_swt_strain_damage(
                    sa, sm, sp_node["e_mod"], sp_node["sf_p"], sp_node["ef_p"],
                    sp_node["b_exp"], sp_node["c_exp"], sp_node["k_p"], sp_node["n_p"],
                    nd, use_neuber=auto_neuber, f_tot=sp_node["f_tot"]
                )
            else:
                if auto_neuber:
                    sa, sm = apply_auto_neuber_correction(sa, sm, rm, rp02_node, mat_type_node)
                sa_eq = transform_mean_stress(sa, sm, ms_method, m_fkm, rm)
                d_single = compute_cycle_damage(sa_eq, k1, k2, nd, sd, slope_mode)

            d_cyc = d_single * rep_factor

            dmg_step = np.zeros(n_time, dtype=float)
            for (t_close, i_a, v_a, i_b, v_b), d_val in zip(events, d_cyc):
                dmg_step[t_close] += d_val
                cycle_records.append((float(d_val), i_a, v_a, i_b, v_b))
            dmg_cum = np.cumsum(dmg_step)

        # Oberer Plot: Spannungsverlauf & Top-3 schädigende Schwingspiele
        ax1.plot(t_arr, sig_t, color="#1f4e78", lw=1.2, label=sig_lbl)
        cycle_records.sort(key=lambda item: item[0], reverse=True)
        tot_d = max(float(dmg_cum[-1]), 1e-30)
        colors = ["#d32f2f", "#f57c00", "#fbc02d"]
        for rank, (d_val, i1, v1, i2, v2) in enumerate(cycle_records[:3]):
            if d_val <= 0:
                continue
            share = 100.0 * d_val / tot_d
            lbl_top = f"Top {rank + 1}: Δσ={abs(v2 - v1):.1f} MPa ({share:.1f}% D)"
            ax1.plot([t_arr[i1], t_arr[i2]], [v1, v2], "o-", color=colors[rank], lw=2.0, ms=6, zorder=6, label=lbl_top)

        cur_blk_row = self.table_csv_blocks.currentRow()
        blk_name = self.csv_blocks[cur_blk_row]["name"] if 0 <= cur_blk_row < len(self.csv_blocks) else ""
        blk_tag = f" | Block: {blk_name}" if blk_name else ""

        ax1.set_title(
            f"Spannungs- & Schädigungsverlauf (Node {node_id}{blk_tag}, D_Block = {dmg_cum[-1]:.3e})"
            if self.lang == "de" else
            f"Stress & Damage Time History (Node {node_id}{blk_tag}, D_Block = {dmg_cum[-1]:.3e})"
        )

        ax1.set_ylabel("Spannung [MPa]" if self.lang == "de" else "Stress [MPa]")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8)

        # Unterer Plot: Akkumulierte Schädigung D(t)
        ax2.fill_between(t_arr, 0, dmg_cum, color="#c62828", alpha=0.25)
        ax2.plot(t_arr, dmg_cum, color="#c62828", lw=1.8, label="Kumulierter Schaden D(t)" if self.lang == "de" else "Cumulative Damage D(t)")
        ax2.set_xlabel(t_lbl)
        ax2.set_ylabel("Schädigung D [-]" if self.lang == "de" else "Damage D [-]")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper left", fontsize=8)

        self.dmg_time_fig.tight_layout()
        self.dmg_time_canvas.draw()


    def update_loads_plot(self):
        if not hasattr(self, "loads_fig"):
            return

        self.loads_fig.clear()
        ax = self.loads_fig.add_subplot(111)

        if self.df_csv is None or self.df_csv.empty:
            ax.set_title("Keine CSV-Daten geladen" if self.lang == "de" else "No CSV data loaded")
            self.loads_canvas.draw()
            return

        # Prüfen, ob der aktuell gewählte Block eine importierte Matrix ist
        cur_row = self.table_csv_blocks.currentRow()
        cur_blk = self.csv_blocks[cur_row] if 0 <= cur_row < len(self.csv_blocks) else None

        if cur_blk and cur_blk.get("is_matrix"):
            meta = cur_blk.get("matrix_meta", {})
            num_cols = [c for c in self.df_csv.select_dtypes(include=[np.number]).columns if c != "Cycle_ID"]
            ch = meta.get("channel_name") or (num_cols[0] if num_cols else "")
            if ch in self.df_csv.columns:
                w = np.asarray(cur_blk.get("matrix_weights", np.ones(len(self.df_csv) // 2)), dtype=float)
                rep_w = self.table_csv_blocks.cellWidget(cur_row, 2)
                rep_mult = rep_w.value() if rep_w is not None else cur_blk.get("repeats", 1.0)
                w_tot = w * rep_mult

                seq = self.df_csv[ch].to_numpy(dtype=float)
                rng = np.abs(seq[1::2] - seq[0::2])
                order = np.argsort(rng)[::-1]
                cum_n = np.cumsum(w_tot[order])

                ax.step(cum_n, rng[order], where="post", color="#1f4e78", lw=2.0, label=f"{ch} (Kollektiv)")
                ax.set_xscale("log")
                ax.set_title(
                    f"Lastkollektiv aus Matrix: {cur_blk['name']}" if self.lang == "de"
                    else f"Load Spectrum from Matrix: {cur_blk['name']}"
                )
                ax.set_xlabel("Kumulierte Schwingspielzahl H [-]" if self.lang == "de" else "Cumulative Cycles H [-]")
                ax.set_ylabel(f"Schwingbreite Δ{ch}" if self.lang == "de" else f"Range Δ{ch}")
                ax.grid(True, which="both", alpha=0.3)
                ax.legend(loc="upper right", fontsize=8.5)
                self.loads_canvas.draw()
                return

        # Standard-Zeitreihen-Plot
        time_cols = [c for c in self.df_csv.columns if "time" in c.lower() or "zeit" in c.lower()]
        if time_cols:
            x_data = self.df_csv[time_cols[0]].to_numpy()
            x_label = time_cols[0]
        else:
            x_data = np.arange(len(self.df_csv))
            x_label = "Schritt / Index" if self.lang == "de" else "Step / Index"

        num_cols = list(self.df_csv.select_dtypes(include=[np.number]).columns)
        load_cols = [c for c in num_cols if c not in time_cols and c != "Cycle_ID"]

        lines = []
        for col in load_cols:
            line, = ax.plot(x_data, self.df_csv[col].to_numpy(), lw=1.2, label=col)
            lines.append(line)

        # Aktuellen Dateinamen ermitteln
        file_label = cur_blk["name"] if cur_blk else (os.path.basename(self.csv_path) if self.csv_path else "")
        title_prefix = "Lastzeitreihen" if self.lang == "de" else "Load Time Series"
        title_hint = "(Klick auf Legende = Ein/Aus)" if self.lang == "de" else "(Click legend = Toggle)"
        title_str = f"{title_prefix}: {file_label} {title_hint}" if file_label else f"{title_prefix} {title_hint}"

        ax.set_title(title_str)
        ax.set_xlabel(x_label)
        ax.set_ylabel("Lastfaktor / Wert" if self.lang == "de" else "Load Factor / Value")
        ax.grid(True, alpha=0.3)

        if lines:
            leg = ax.legend(loc="upper right", fontsize=8.5, fancybox=True, shadow=True)
            leg_map = {}
            for leg_line, leg_text, orig_line in zip(leg.get_lines(), leg.get_texts(), lines):
                leg_line.set_picker(5)
                leg_text.set_picker(5)
                pair = (orig_line, leg_line, leg_text)
                leg_map[leg_line] = pair
                leg_map[leg_text] = pair

            if hasattr(self, "_loads_pick_cid") and self._loads_pick_cid is not None:
                self.loads_canvas.mpl_disconnect(self._loads_pick_cid)

            def _on_legend_pick(event):
                if event.artist not in leg_map:
                    return
                orig_line, leg_line, leg_text = leg_map[event.artist]
                visible = not orig_line.get_visible()
                orig_line.set_visible(visible)
                alpha_val = 1.0 if visible else 0.25
                leg_line.set_alpha(alpha_val)
                leg_text.set_alpha(alpha_val)
                self.loads_canvas.draw_idle()

            self._loads_pick_cid = self.loads_canvas.mpl_connect("pick_event", _on_legend_pick)

        self.loads_canvas.draw()

    def _format_haigh_tooltip(self, idx):
        sm = self.haigh_data["sm"][idx]
        sa = self.haigh_data["sa"][idx]
        sa_eq = self.haigh_data["sa_eq"][idx]
        di = self.haigh_data["d_i"][idx]
        sh = self.haigh_data["share"][idx]
        s_max = sm + sa
        s_min = sm - sa
        r_val = s_min / s_max if abs(s_max) > 1e-9 else -1.0
        ni = (1.0 / di) if di > 0 else np.inf
        return (
            self.tr_txt("haigh_tip_cycle").format(idx=idx + 1) + NL
            + f"sigma_m = {sm:.2f} MPa | sigma_a = {sa:.2f} MPa" + NL
            + f"sigma_a,eq (R=-1) = {sa_eq:.2f} MPa | R = {r_val:.2f}" + NL
            + f"N_i = {ni:.3e} | d_i = {di:.3e} ({sh:.2f}%)"
        )

    def _on_haigh_hover(self, event):
        if self.haigh_scatter is None or self.haigh_data is None or self.haigh_pinned_idx is not None:
            return
        if event.inaxes is None:
            self.haigh_annot.set_visible(False)
            self.haigh_hover_marker.set_data((), ())
            self.haigh_canvas.draw_idle()
            return

        cont, ind = self.haigh_scatter.contains(event)
        if cont and len(ind["ind"]) > 0:
            zero_idx = 0
            idx = int(ind["ind"][zero_idx])
            x, y = self.haigh_data["sm"][idx], self.haigh_data["sa"][idx]
            self.haigh_hover_marker.set_data((x,), (y,))
            self.haigh_annot.xy = (x, y)
            self.haigh_annot.set_text(self._format_haigh_tooltip(idx))
            self.haigh_annot.set_visible(True)
        else:
            self.haigh_annot.set_visible(False)
            self.haigh_hover_marker.set_data((), ())
        self.haigh_canvas.draw_idle()

    def _on_haigh_click(self, event):
        if self.haigh_scatter is None or self.haigh_data is None or event.button != 1:
            return
        if event.inaxes is None:
            return
        cont, ind = self.haigh_scatter.contains(event)
        if cont and len(ind["ind"]) > 0:
            zero_idx = 0
            idx = int(ind["ind"][zero_idx])
            self.haigh_pinned_idx = idx
            x, y = self.haigh_data["sm"][idx], self.haigh_data["sa"][idx]
            self.haigh_pin_marker.set_data((x,), (y,))
            self.haigh_annot.xy = (x, y)
            self.haigh_annot.set_text(self.tr_txt("haigh_tip_pinned") + self._format_haigh_tooltip(idx))
            self.haigh_annot.set_visible(True)
        else:
            self.haigh_pinned_idx = None
            self.haigh_pin_marker.set_data((), ())
            self.haigh_annot.set_visible(False)
        self.haigh_canvas.draw_idle()

    def save_project_setup(self):
        src_path = self.frd_path or self.csv_path or ""
        base_dir = os.path.dirname(src_path)
        model_prefix = os.path.splitext(os.path.basename(src_path))[0] if src_path else ""
        default_setup_name = os.path.join(
            base_dir,
            f"{model_prefix}_projekt_setup.json" if model_prefix else "projekt_setup.json"
        )
        save_path, _ = QFileDialog.getSaveFileName(self, self.tr_txt("dlg_save_setup"), default_setup_name, "JSON (*.json)")
        if not save_path:
            return

        unused_labels = {self.translations["de"]["opt_unused"], self.translations["en"]["opt_unused"]}
        mappings = []
        for row in range(self.table_mapping.rowCount()):
            step_item = self.table_mapping.item(row, 0)
            col_txt = self.table_mapping.cellWidget(row, 1).currentText()
            rep_val = self.table_mapping.cellWidget(row, 2).value()
            if col_txt in unused_labels:
                col_txt = "__UNUSED__"
            mappings.append({
                "step": step_item.text(),
                "checked": step_item.checkState() == Qt.Checked,
                "csv_col": col_txt,
                "repeats": rep_val,
                "support_x": self.table_mapping.cellWidget(row, 3).value(),
                "support_y": self.table_mapping.cellWidget(row, 4).value(),
            })

        cur_part_idx = self._get_selected_part_index()
        parts_setup = []
        for p_idx, p in enumerate(getattr(self, "parts_data", [])):
            chk_item = self.table_parts.item(p_idx, 0)
            is_act = (chk_item.checkState() == Qt.Checked) if chk_item is not None else p.get("active", True)
            fp_save = dict(self.fkm_params) if p_idx == cur_part_idx else dict(p.get("fkm_params", {}))
            parts_setup.append({
                "name": p["name"],
                "active": is_act,
                "norm_code": p["norm_code"],
                "label": p.get("label", p["norm_code"]),
                "k1": p["k1"],
                "k2": p["k2"],
                "slope_mode": p["slope_mode"],
                "slope_idx": p["slope_idx"],
                "nd": p["nd"],
                "sd_base": p["sd_base"],
                "fkm_factor": p.get("fkm_factor", 1.0),
                "ms_method": p["ms_method"],
                "ms_idx": p["ms_idx"],
                "m_fkm": p["m_fkm"],
                "rm": p["rm"],
                "rp02": p["rp02"],
                "jp": p["jp"],
                "fkm_params": fp_save,
            })

        cfg = {
            "app_name": APP_NAME,
            "app_version": APP_VERSION,
            "language": self.lang,
            "frd_path": self.frd_path,
            "csv_path": self.csv_path,
            "csv_blocks": [
                {
                    "path": blk["path"],
                    "repeats": self.table_csv_blocks.cellWidget(i, 2).value(),
                    "import_cfg": blk.get("import_cfg"),
                }
                for i, blk in enumerate(self.csv_blocks)
            ],
            "mappings": mappings,
            "stress_hyp": self.combo_stress_hyp.currentIndex(),
            "k1": self.spin_k1.value(),
            "k2": self.spin_k2.value(),
            "slope_mode": self.combo_slope_mode.currentIndex(),
            "nd": self.spin_nd.value(),
            "sd": self.spin_sd.value(),
            "ms_method": self.combo_ms_method.currentIndex(),
            "m_fkm": self.spin_m_fkm.value(),
            "rm": self.spin_rm.value(),
            "rp02": self.spin_rp02.value(),
            "jp": self.spin_jp.value(),
            "close_res": self.chk_close_res.isChecked(),
            "bg_color": self.bg_color,
            "cmap": self.combo_cmap.currentText(),
            "active_norm": getattr(self, "_active_norm_code", "FKM"),
            "material_name": self.fkm_params.get("preset_name", "") or (
                self.parts_data[0].get("label", "") if getattr(self, "parts_data", None) else ""
            ),
            "fkm_factor": self.fkm_factor,
            "fkm_params": self.fkm_params,
            "parts_setup": parts_setup,
            "surface_only": self.chk_surface_only.isChecked(),
            "auto_neuber": self.chk_auto_neuber.isChecked(),
            "cp_step_deg": _CP_STEP_DEG,
            "interp_mode": self.combo_interp_mode.currentData(),
            "nl_ch1": self.combo_nl_ch1.currentText(),
            "nl_ch2": self.combo_nl_ch2.currentText(),
            "nl_repeats": self.spin_nl_repeats.value(),
            "info_font_size": self.info_font_size,
        }


        try:
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)
            QMessageBox.information(
                self, self.tr_txt("msg_info_setup_saved_title"),
                self.tr_txt("msg_info_setup_saved") + NL + str(save_path)
            )
        except Exception as e:
            QMessageBox.critical(self, self.tr_txt("msg_err_title"), self.tr_txt("msg_err_setup_save") + NL + str(e))

    def _refresh_profile_from_db(self, profile_dict):
        """Aktualisiert sd_base, k1, k2, nd, rm, rp02 aus der Werkstoff-DB, falls preset_name existiert."""
        fp = profile_dict.get("fkm_params", {})
        p_name = fp.get("preset_name", "")
        if not p_name or p_name.startswith("--") or fp.get("is_weld", False):
            return False

        db_map = {lbl: data for lbl, data in self._get_fkm_presets() if data is not None}
        data = db_map.get(p_name)
        if data is None:
            return False

        m_i, fw, am, bm, dn, adm, dmax, rm_d, rp_d, k1_d, e_m, sfp, efp, b_e, c_e, kp, np_v, *extra = data
        state = {"fw": fw, "am": am, "bm": bm, "deff_n": dn, "ad_m": adm, "deff_max": dmax}
        deff_v = fp.get("deff", extra[5] if len(extra) >= 6 else 7.5)
        temp_v = fp.get("temp", 20.0)
        kd = self._compute_fkm_kd(deff_v, m_i, state)
        kt_m, kt_d = self._compute_fkm_temp_factors(temp_v, m_i)

        rm_eff = rm_d * kd * kt_m
        rp_eff = rp_d * kd * kt_m
        sd_base = abs(fw) if fw < 0 else (fw * rm_d * kd * kt_d)

        profile_dict["k1"] = float(k1_d)
        profile_dict["rm"] = float(rm_eff)
        profile_dict["rp02"] = float(rp_eff)
        profile_dict["sd_base"] = float(sd_base)
        fp.update({
            "mat_type": m_i, "fw": fw, "am": am, "bm": bm,
            "deff_n": dn, "ad_m": adm, "deff_max": dmax,
            "rm_n": rm_d, "rp_n": rp_d, "kd": kd, "kt_m": kt_m, "kt_d": kt_d,
            "e_mod": e_m, "sf_p": sfp, "ef_p": efp, "b_exp": b_e, "c_exp": c_e, "k_p": kp, "n_p": np_v,
            "sd_base_saved": float(sd_base)
        })
        if len(extra) >= 11:
            nd_d, k2_d, sl_idx, ms_idx, m_d, _, _, _, _, _, jp_d = extra[:11]
            profile_dict["nd"] = float(nd_d)
            profile_dict["k2"] = float(k2_d)
            profile_dict["slope_idx"] = int(sl_idx)
            profile_dict["slope_mode"] = ("haibach", "custom", "dauerfest")[int(sl_idx)]
            profile_dict["ms_idx"] = int(ms_idx)
            profile_dict["ms_method"] = ("fkm", "goodman", "none", "dnvgl_0361")[int(ms_idx)]
            if m_d >= 0.0:
                profile_dict["m_fkm"] = float(m_d)
            profile_dict["jp"] = float(jp_d)
        return True


    def load_project_setup(self):
        load_path, _ = QFileDialog.getOpenFileName(self, self.tr_txt("dlg_load_setup"), "", "JSON (*.json)")
        if not load_path:
            return
        try:
            with open(load_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            saved_lang = cfg.get("language", "de")
            if saved_lang in self.translations:
                self.lang = saved_lang
                self.apply_language()

            if "cp_step_deg" in cfg:
                set_critical_plane_step(float(cfg["cp_step_deg"]))

            if cfg.get("frd_path"):
                self.load_frd(preset_path=cfg["frd_path"])
            self.csv_blocks.clear()
            self.table_csv_blocks.setRowCount(0)
            if cfg.get("csv_blocks"):
                for b_cfg in cfg["csv_blocks"]:
                    self.load_csv(
                        preset_path=b_cfg["path"],
                        repeat_override=b_cfg.get("repeats"),
                        import_cfg=b_cfg.get("import_cfg"),
                    )
            elif cfg.get("csv_path"):
                self.load_csv(preset_path=cfg["csv_path"])

            if cfg.get("interp_mode"):
                m_idx = self.combo_interp_mode.findData(cfg["interp_mode"])
                if m_idx >= 0:
                    self.combo_interp_mode.setCurrentIndex(m_idx)
                    self._on_interp_mode_changed()

            if cfg.get("nl_ch1") and self.combo_nl_ch1.findText(cfg["nl_ch1"]) >= 0:
                self.combo_nl_ch1.setCurrentText(cfg["nl_ch1"])
            if cfg.get("nl_ch2") and self.combo_nl_ch2.findText(cfg["nl_ch2"]) >= 0:
                self.combo_nl_ch2.setCurrentText(cfg["nl_ch2"])
            if "nl_repeats" in cfg:
                self.spin_nl_repeats.setValue(float(cfg["nl_repeats"]))

            if cfg.get("nl_ch2") and self.combo_nl_ch2.findText(cfg["nl_ch2"]) >= 0:
                self.combo_nl_ch2.setCurrentText(cfg["nl_ch2"])
            if "nl_repeats" in cfg:
                self.spin_nl_repeats.setValue(float(cfg["nl_repeats"]))


            self.combo_stress_hyp.setCurrentIndex(cfg.get("stress_hyp", 0))
            self.spin_k1.setValue(cfg.get("k1", 5.0))
            self.combo_slope_mode.setCurrentIndex(cfg.get("slope_mode", 0))
            self.spin_k2.setValue(cfg.get("k2", 9.0))
            self.spin_nd.setValue(cfg.get("nd", 1e6))
            self.spin_sd.setValue(cfg.get("sd", 150.0))
            self.combo_ms_method.setCurrentIndex(cfg.get("ms_method", 0))
            self.spin_m_fkm.setValue(cfg.get("m_fkm", 0.30))
            self.spin_rm.setValue(cfg.get("rm", 500.0))
            self.spin_rp02.setValue(cfg.get("rp02", 355.0))
            self.spin_jp.setValue(cfg.get("jp", 1.50))
            self.chk_close_res.setChecked(cfg.get("close_res", True))
            self.chk_surface_only.setChecked(cfg.get("surface_only", True))
            self.chk_auto_neuber.setChecked(cfg.get("auto_neuber", True))
            self.fkm_factor = cfg.get("fkm_factor", 1.0)
            self.fkm_params = cfg.get(
                "fkm_params",
                {"mat_type": 0, "rz": 1.0, "kv": 1.0, "ks": 1.0, "n_support": 1.0, "jd": 1.0, "auto_n": False}
            )
            self.info_font_size = int(cfg.get("info_font_size", 10))

            active_norm = cfg.get("active_norm", "FKM")
            mat_name = cfg.get("material_name") or self.fkm_params.get("preset_name", "")
            if mat_name and not self.fkm_params.get("preset_name"):
                self.fkm_params["preset_name"] = mat_name

            self._set_active_norm_button(active_norm)
            prefix_lbl = f"{active_norm}: {mat_name}" if mat_name else ""
            self._update_material_summary_line(prefix=prefix_lbl)

            if cfg.get("bg_color"):
                self.bg_color = cfg["bg_color"]
                self.plotter.set_background(self.bg_color)

            if cfg.get("cmap") and self.combo_cmap.findText(cfg["cmap"]) >= 0:
                self.combo_cmap.setCurrentText(cfg["cmap"])

            unused_labels = {
                self.translations.get("de", {}).get("opt_unused", ""),
                self.translations.get("en", {}).get("opt_unused", ""),
                "__UNUSED__"
            }
            saved_maps = cfg.get("mappings", [])

            for row in range(min(len(saved_maps), self.table_mapping.rowCount())):
                combo = self.table_mapping.cellWidget(row, 1)
                rep_spin = self.table_mapping.cellWidget(row, 2)
                target = saved_maps[row].get("csv_col", "__UNUSED__")

                if target in unused_labels:
                    combo.setCurrentIndex(0)
                elif combo.findText(target) >= 0:
                    combo.setCurrentText(target)

                if rep_spin is not None and "repeats" in saved_maps[row]:
                    rep_spin.setValue(float(saved_maps[row]["repeats"]))
                if "checked" in saved_maps[row]:
                    self.table_mapping.item(row, 0).setCheckState(
                        Qt.Checked if saved_maps[row]["checked"] else Qt.Unchecked
                    )
                if "support_x" in saved_maps[row]:
                    self.table_mapping.cellWidget(row, 3).setValue(float(saved_maps[row]["support_x"]))
                if "support_y" in saved_maps[row]:
                    self.table_mapping.cellWidget(row, 4).setValue(float(saved_maps[row]["support_y"]))

            saved_parts = cfg.get("parts_setup", [])
            if saved_parts and getattr(self, "parts_data", None):
                by_name = {sp["name"]: sp for sp in saved_parts}
                for p in self.parts_data:
                    sp = by_name.get(p["name"])
                    if sp is not None:
                        for k in ("active", "norm_code", "label", "k1", "k2", "slope_mode", "slope_idx",
                                  "nd", "sd_base", "fkm_factor", "ms_method", "ms_idx", "m_fkm", "rm", "rp02", "jp"):
                            if k in sp:
                                p[k] = sp[k]
                        if "fkm_params" in sp:
                            p["fkm_params"] = dict(sp["fkm_params"])
                        # Aktuelle Werte aus der Werkstoff-DB nachladen (überschreibt veraltete Setup-Werte)
                        self._refresh_profile_from_db(p)
                self._refresh_parts_table()
                self._on_part_selected(0, 0, -1, -1)

            QMessageBox.information(self, self.tr_txt("msg_info_setup_loaded_title"), self.tr_txt("msg_info_setup_loaded"))
        except Exception as e:
            QMessageBox.critical(self, self.tr_txt("msg_err_title"), self.tr_txt("msg_err_setup_load") + NL + str(e))


    def export_vtu(self):
        if not self.analysis_done or self.base_mesh is None:
            return
        base_name, _ = os.path.splitext(self.frd_path)
        default_name = base_name + "_fatigue.vtu"
        save_path, _ = QFileDialog.getSaveFileName(self, self.tr_txt("dlg_save_vtu"), default_name, "VTK (*.vtu)")
        if not save_path:
            return
        try:
            export_mesh = self.base_mesh.copy()
            for tmp_key in ("_plot_Damage_D", "_plot_Repeats"):
                if tmp_key in export_mesh.point_data:
                    del export_mesh.point_data[tmp_key]
            export_mesh.save(save_path)
            QMessageBox.information(
                self, self.tr_txt("msg_info_export_title"),
                self.tr_txt("msg_info_vtu_saved") + NL + str(save_path)
            )
        except Exception as e:
            QMessageBox.critical(self, self.tr_txt("msg_err_export_title"), self.tr_txt("msg_err_save") + NL + str(e))

    def export_hotspots_csv(self):
        if not self.analysis_done or self.base_mesh is None:
            return
        base_name, _ = os.path.splitext(self.frd_path)
        default_name = base_name + "_hotspots_top10.csv"
        save_path, _ = QFileDialog.getSaveFileName(self, self.tr_txt("dlg_save_hotspots"), default_name, "CSV (*.csv)")
        if not save_path:
            return
        try:
            dmg = self.base_mesh.point_data["Damage_D"]
            rep = self.base_mesh.point_data["Repeats_to_Failure"]
            util = self.base_mesh.point_data.get("Utilization_Percent", np.zeros_like(dmg))
            max_s = self.base_mesh.point_data["Max_Signed_Mises_MPa"]
            mean_s = self.base_mesh.point_data["Max_Mean_Stress_MPa"]
            pts = self.base_mesh.points
            cols = self.tr_txt("csv_cols")
            util_col = "Auslastung_aBK_Prozent" if self.lang == "de" else "Utilization_aBK_Percent"

            top_k = min(10, len(dmg))
            top_indices = np.argsort(dmg)[::-1][:top_k]

            rows = []
            for rank, idx in enumerate(top_indices, start=1):
                rows.append({
                    cols["rank"]: rank,
                    cols["node"]: int(idx),
                    cols["x"]: float(pts[idx, 0]),
                    cols["y"]: float(pts[idx, 1]),
                    cols["z"]: float(pts[idx, 2]),
                    cols["max_mises"]: float(max_s[idx]),
                    cols["max_mean"]: float(mean_s[idx]),
                    cols["damage"]: float(dmg[idx]),
                    util_col: float(util[idx]),
                    cols["repeats"]: float(rep[idx])
                })

            pd.DataFrame(rows).to_csv(save_path, index=False)
            QMessageBox.information(
                self, self.tr_txt("msg_info_export_title"),
                self.tr_txt("msg_info_csv_saved") + NL + str(save_path)
            )
        except Exception as e:
            QMessageBox.critical(self, self.tr_txt("msg_err_export_title"), self.tr_txt("msg_err_save") + NL + str(e))

    def open_export_matrix_dialog(self):
        if not self.csv_blocks:
            QMessageBox.warning(
                self,
                "Hinweis" if self.lang == "de" else "Notice",
                "Bitte zuerst eine Zeitreihe laden." if self.lang == "de" else "Please load a time series first."
            )
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(
            "Rainflow- / Markov-Matrix aus Zeitreihe erzeugen" if self.lang == "de"
            else "Generate Rainflow / Markov Matrix from Time Series"
        )
        dlg.setMinimumWidth(480)
        form = QFormLayout(dlg)

        combo_blk = QComboBox()
        for i, blk in enumerate(self.csv_blocks):
            combo_blk.addItem(f"{i + 1}: {blk['name']}", i)
        cur_r = self.table_csv_blocks.currentRow()
        if 0 <= cur_r < len(self.csv_blocks):
            combo_blk.setCurrentIndex(cur_r)

        combo_ch = QComboBox()

        def _update_channels():
            b_idx = combo_blk.currentData()
            combo_ch.clear()
            if b_idx is None or not (0 <= b_idx < len(self.csv_blocks)):
                return
            df_sel = self.csv_blocks[b_idx]["df"]
            num_cols = list(df_sel.select_dtypes(include=[np.number]).columns)
            load_cols = [
                c for c in num_cols
                if "time" not in c.lower() and "zeit" not in c.lower() and c != "Cycle_ID"
            ]
            combo_ch.addItems(load_cols)

        combo_blk.currentIndexChanged.connect(_update_channels)
        _update_channels()

        combo_mat_type = QComboBox()
        combo_mat_type.addItem(
            "Markov-Matrix (Schwingbreite Range × Mittelwert Mean)" if self.lang == "de"
            else "Markov Matrix (Range × Mean)",
            ("markov", True)
        )
        combo_mat_type.addItem(
            "Markov-Matrix (Amplitude × Mittelwert Mean)" if self.lang == "de"
            else "Markov Matrix (Amplitude × Mean)",
            ("markov", False)
        )
        combo_mat_type.addItem(
            "Rainflow-Matrix (Von / From × Nach / To)" if self.lang == "de"
            else "Rainflow Matrix (From × To)",
            ("rainflow", False)
        )

        spin_bins = QSpinBox()
        spin_bins.setRange(4, 256)
        spin_bins.setValue(32)

        chk_incl_repeats = QCheckBox(
            "Block-Repeats aus Tabelle einrechnen" if self.lang == "de"
            else "Multiply by block repeats from table"
        )
        chk_incl_repeats.setChecked(True)

        chk_close = QCheckBox(
            "Residuum schließen (Clormann-Seeger)" if self.lang == "de"
            else "Close residuals (Clormann-Seeger)"
        )
        chk_close.setChecked(self.chk_close_res.isChecked())

        form.addRow("Lastblock:" if self.lang == "de" else "Load Block:", combo_blk)
        form.addRow("Lastkanal:" if self.lang == "de" else "Load Channel:", combo_ch)
        form.addRow("Matrix-Format:" if self.lang == "de" else "Matrix Format:", combo_mat_type)
        form.addRow("Klassenanzahl (Bins):" if self.lang == "de" else "Number of Bins:", spin_bins)
        form.addRow("", chk_incl_repeats)
        form.addRow("", chk_close)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        if dlg.exec() != QDialog.Accepted:
            return

        b_idx = combo_blk.currentData()
        ch_name = combo_ch.currentText()
        if b_idx is None or not ch_name:
            return

        blk = self.csv_blocks[b_idx]
        df_b = blk["df"]
        sig = df_b[ch_name].to_numpy(dtype=float)

        rep_factor = 1.0
        if chk_incl_repeats.isChecked():
            rep_w = self.table_csv_blocks.cellWidget(b_idx, 2)
            rep_factor = rep_w.value() if rep_w is not None else blk.get("repeats", 1.0)

        # Zyklen extrahieren (falls Block bereits eine Matrix ist, Paare direkt übernehmen)
        if blk.get("is_matrix"):
            f_vals = sig[0::2]
            t_vals = sig[1::2]
            base_w = np.asarray(blk.get("matrix_weights", np.ones(len(f_vals))), dtype=float)
        else:
            col = extract_closed_collective(sig, close_residuals=chk_close.isChecked())
            if len(col) == 0:
                QMessageBox.warning(
                    self,
                    "Keine Zyklen" if self.lang == "de" else "No Cycles",
                    "In der gewählten Zeitreihe wurden keine Schwingspiele gefunden." if self.lang == "de"
                    else "No cycles found in the selected time series."
                )
                return
            f_vals = col["from"].to_numpy(dtype=float)
            t_vals = col["to"].to_numpy(dtype=float)
            base_w = np.ones(len(f_vals), dtype=float)

        weights = base_w * rep_factor
        mat_type, is_range = combo_mat_type.currentData()
        n_bins = spin_bins.value()

        if mat_type == "markov":
            # Zeilen = Range (oder Amplitude), Spalten = Mittelwert Mean
            row_vals = np.abs(t_vals - f_vals) if is_range else 0.5 * np.abs(t_vals - f_vals)
            col_vals = 0.5 * (t_vals + f_vals)
            corner_lbl = "Range\\Mean" if is_range else "Amp\\Mean"
        else:
            # Rainflow-Matrix: Zeilen = From (Von), Spalten = To (Nach)
            row_vals = f_vals
            col_vals = t_vals
            corner_lbl = "From\\To"

        r_min, r_max = float(np.min(row_vals)), float(np.max(row_vals))
        c_min, c_max = float(np.min(col_vals)), float(np.max(col_vals))
        if np.isclose(r_min, r_max):
            r_min = max(0.0, r_min - 0.5) if mat_type == "markov" else (r_min - 0.5)
            r_max += 0.5
        if np.isclose(c_min, c_max):
            c_min -= 0.5
            c_max += 0.5

        hist, r_edges, c_edges = np.histogram2d(
            row_vals, col_vals, bins=n_bins, range=[[r_min, r_max], [c_min, c_max]], weights=weights
        )
        r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
        c_centers = 0.5 * (c_edges[:-1] + c_edges[1:])

        df_mat = pd.DataFrame(
            hist,
            index=np.round(r_centers, 6),
            columns=np.round(c_centers, 6)
        )
        df_mat.index.name = corner_lbl

        tag = "markov_range" if (mat_type == "markov" and is_range) else (
            "markov_amp" if mat_type == "markov" else "rainflow"
        )
        src_path = self.frd_path or blk.get("path") or ""
        base_dir = os.path.dirname(src_path)
        model_prefix = os.path.splitext(os.path.basename(self.frd_path))[0] if self.frd_path else ""
        file_stem = f"{model_prefix}_{ch_name}_{tag}_{n_bins}bins" if model_prefix else f"{ch_name}_{tag}_{n_bins}bins"
        default_name = os.path.join(base_dir, f"{file_stem}.csv")

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Matrix speichern" if self.lang == "de" else "Save Matrix",
            default_name,
            "CSV (*.csv);;Excel (*.xlsx)"
        )
        if not save_path:
            return

        try:
            if save_path.lower().endswith(".xlsx"):
                df_mat.to_excel(save_path, index=True)
            else:
                df_mat.to_csv(save_path, index=True)

            tot_cyc = float(np.sum(hist))
            QMessageBox.information(
                self,
                "Matrix gespeichert" if self.lang == "de" else "Matrix Saved",
                (f"Matrix erfolgreich gespeichert:\n{save_path}\n\n"
                 f"Gesamtschwingspiele ΣN = {tot_cyc:.4e}"
                 if self.lang == "de" else
                 f"Matrix saved successfully:\n{save_path}\n\n"
                 f"Total cycles ΣN = {tot_cyc:.4e}")
            )
        except Exception as e:
            QMessageBox.critical(self, self.tr_txt("msg_err_export_title"), str(e))

    def save_fatigue_results(self):
        if not self.analysis_done or self.base_mesh is None:
            return

        base_name, _ = os.path.splitext(self.frd_path or "ergebnisse")
        default_name = base_name + "_results.npz"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Schädigungsergebnisse speichern" if self.lang == "de" else "Save Fatigue Results",
            default_name,
            "NumPy Result Archive (*.npz)"
        )
        if not save_path:
            return

        try:
            result_keys = (
                "Damage_D",
                "Utilization_Percent",
                "Repeats_to_Failure",
                "Static_Utilization_Percent",
                "Max_vonMises_Static_MPa",
                "FKM_Support_Factor_n",
                "Max_Signed_Mises_MPa",
                "Max_Mean_Stress_MPa"
            )
            arrays_to_save = {}
            for key in result_keys:
                if key in self.base_mesh.point_data:
                    arrays_to_save[key] = np.asarray(self.base_mesh.point_data[key])

            meta = {
                "app_name": APP_NAME,
                "app_version": APP_VERSION,
                "saved_at": datetime.now().isoformat(),
                "n_points": int(self.base_mesh.n_points),
                "frd_file": os.path.basename(self.frd_path) if self.frd_path else "",
                "csv_file": os.path.basename(self.csv_path) if self.csv_path else "",
                "hyp_key": getattr(self, "active_hyp_key", ""),
                "fkm_factor": float(self.fkm_factor),
            }
            arrays_to_save["_meta_json"] = np.array(json.dumps(meta))

            np.savez_compressed(save_path, **arrays_to_save)
            QMessageBox.information(
                self,
                "Ergebnisse gespeichert" if self.lang == "de" else "Results Saved",
                (f"Ergebnisse erfolgreich gespeichert:\n{save_path}" if self.lang == "de"
                 else f"Results saved successfully:\n{save_path}")
            )
        except Exception as e:
            QMessageBox.critical(self, self.tr_txt("msg_err_export_title"), str(e))

    def load_fatigue_results(self):
        if self.base_mesh is None:
            QMessageBox.warning(
                self,
                "Kein Netz geladen" if self.lang == "de" else "No Mesh Loaded",
                "Bitte zuerst die zugehörige .frd-Datei laden." if self.lang == "de"
                else "Please load the corresponding .frd file first."
            )
            return

        load_path, _ = QFileDialog.getOpenFileName(
            self,
            "Schädigungsergebnisse laden" if self.lang == "de" else "Load Fatigue Results",
            "",
            "NumPy Result Archive (*.npz)"
        )
        if not load_path:
            return

        try:
            with np.load(load_path, allow_pickle=False) as npz:
                if "_meta_json" in npz:
                    meta = json.loads(str(npz["_meta_json"]))
                    if meta.get("n_points", self.base_mesh.n_points) != self.base_mesh.n_points:
                        raise ValueError(
                            f"Knotenanzahl stimmt nicht überein (Netz: {self.base_mesh.n_points}, Datei: {meta.get('n_points')})."
                            if self.lang == "de" else
                            f"Node count mismatch (Mesh: {self.base_mesh.n_points}, File: {meta.get('n_points')})."
                        )

                loaded_any = False
                for key in npz.files:
                    if key == "_meta_json":
                        continue
                    arr = npz[key]
                    if len(arr) == self.base_mesh.n_points:
                        self.base_mesh.point_data[key] = arr
                        loaded_any = True

            if not loaded_any or "Damage_D" not in self.base_mesh.point_data:
                raise ValueError("Keine gültigen Ergebnisdaten in der Datei gefunden.")

            self.analysis_done = True
            self.act_export_vtu.setEnabled(True)
            self.act_export_hotspots.setEnabled(True)
            self.act_export_report.setEnabled(True)
            self.act_save_results.setEnabled(True)
            self.act_compare_results.setEnabled(True)

            self._refresh_field_dropdown()
            dmg = self.base_mesh.point_data["Damage_D"]
            rep = self.base_mesh.point_data.get("Repeats_to_Failure", np.full_like(dmg, np.inf))
            h_node = int(np.argmax(dmg))
            max_d = float(dmg[h_node])
            min_rep = float(rep[h_node])

            # Falls .frd + CSV-Lasten geladen sind: Tensoren & Lastvektoren für Diagramme wiederherstellen
            if self.step_meshes and self.csv_blocks:
                try:
                    active_mappings, interp_cfg = self._collect_mapping_and_interp_cfg()
                    self.active_interp_cfg = interp_cfg
                    hyp_keys = ("signed_mises_trace", "signed_mises_principal", "max_principal", "critical_plane")
                    self.active_hyp_key = hyp_keys[self.combo_stress_hyp.currentIndex()]

                    if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                        self.active_unit_tensors = interp_cfg["all_step_tensors"]
                    else:
                        self.active_unit_tensors = [
                            self._extract_stress_tensor(self.step_meshes[s]).astype(np.float32)
                            for s, _, _ in active_mappings
                        ]

                    cur_row = max(0, self.table_csv_blocks.currentRow())
                    blk = self.csv_blocks[cur_row]
                    df_b = blk["df"]
                    if interp_cfg["mode"] in ("2d_bilinear", "2d_scattered"):
                        load_vectors = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                    elif interp_cfg["mode"] in ("1d_linear", "1d_pchip"):
                        load_vectors = [df_b[active_mappings].to_numpy(dtype=np.float32)]
                    else:
                        load_vectors = [df_b[c].to_numpy(dtype=np.float32) for _, c, _ in active_mappings]
                        if blk.get("matrix_weights") is None:
                            load_vectors = _reduce_monotone_load_steps(load_vectors)

                    self.active_load_vectors = load_vectors
                    self.active_matrix_weights = blk.get("matrix_weights")
                except Exception:
                    pass

            self.spin_haigh_node.setValue(h_node)
            self.update_haigh_plot()
            self.update_woehler_plot()


            self.spin_haigh_node.setValue(h_node)

            max_util = float(np.max(self.base_mesh.point_data.get("Utilization_Percent", [0.0])))
            base_status = self.tr_txt("status_done").format(node=h_node, max_d=max_d, min_rep=min_rep)
            self.lbl_result.setText(f"{base_status} | Auslastung a_BK: {max_util:.1f}% [Geladen]")
        except Exception as e:
            QMessageBox.critical(self, "Fehler / Error", str(e))

    def compare_fatigue_results(self):
        if not self.analysis_done or self.base_mesh is None or "Utilization_Percent" not in self.base_mesh.point_data:
            return

        ref_path, _ = QFileDialog.getOpenFileName(
            self,
            "Referenz-Ergebnisse (.npz) für Vergleich wählen" if self.lang == "de" else "Select Reference Results (.npz)",
            "",
            "NumPy Result Archive (*.npz)"
        )
        if not ref_path:
            return

        try:
            with np.load(ref_path, allow_pickle=False) as npz:
                if "Utilization_Percent" not in npz:
                    raise ValueError("Referenzdatei enthält kein Feld 'Utilization_Percent'.")
                ref_util = npz["Utilization_Percent"]
                if len(ref_util) != self.base_mesh.n_points:
                    raise ValueError(
                        f"Knotenanzahl stimmt nicht überein (Aktuell: {self.base_mesh.n_points}, Referenz: {len(ref_util)})."
                    )

            cur_util = self.base_mesh.point_data["Utilization_Percent"]
            diff_util = cur_util - ref_util
            self.base_mesh.point_data["Delta_Utilization_Percent"] = diff_util

            self._refresh_field_dropdown()
            self.combo_field.setCurrentText("Delta_Utilization_Percent")
            self.combo_cmap.setCurrentText("coolwarm")

            max_inc = float(np.max(diff_util))
            max_dec = float(np.min(diff_util))
            QMessageBox.information(
                self,
                "Variantenvergleich" if self.lang == "de" else "Variant Comparison",
                (f"Differenz (Aktuell minus Referenz) berechnet:\n"
                 f"• Größter Anstieg: {max_inc:+.2f} Prozentpunkte\n"
                 f"• Größte Reduktion: {max_dec:+.2f} Prozentpunkte"
                 if self.lang == "de" else
                 f"Difference (Current minus Reference) computed:\n"
                 f"• Max increase: {max_inc:+.2f} percentage points\n"
                 f"• Max reduction: {max_dec:+.2f} percentage points")
            )
        except Exception as e:
            QMessageBox.critical(self, "Fehler / Error", str(e))


    def _fig_to_base64(self, fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")

    def _plotter_to_base64(self):
        img_array = self.plotter.screenshot(return_img=True)
        from PIL import Image
        buf = BytesIO()
        Image.fromarray(img_array).save(buf, format="PNG")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")

    def _build_report_tables(self):
        # 1. Alle Lastblöcke (Zeitreihen, Excel & Matrizen) auflisten
        block_rows = ""
        for b_idx, blk in enumerate(self.csv_blocks):
            rep_w = self.table_csv_blocks.cellWidget(b_idx, 2)
            rep_val = rep_w.value() if rep_w is not None else blk["repeats"]

            if blk.get("is_matrix"):
                meta = blk.get("matrix_meta", {})
                if meta.get("mat_type") == "markov":
                    ax_lbl = "Range×Mean" if meta.get("is_range", True) else "Amp×Mean"
                    typ_str = f"Markov-Matrix ({ax_lbl})"
                else:
                    typ_str = "Rainflow-Matrix (From×To)"
                n_bins = meta.get("active_bins", len(blk["df"]) // 2)
                tot_cyc = meta.get("total_cycles", 0.0)
                detail_str = f"{typ_str} &bull; {n_bins} Bins &bull; &Sigma;N = {tot_cyc:.3e}"
            else:
                n_rows_blk = len(blk["df"])
                detail_str = f"Zeitreihe / Time Series ({n_rows_blk} Schritte / Steps)"

            block_rows += (
                f"<tr><td>{b_idx + 1}</td><td>{blk['name']}</td>"
                f"<td>{detail_str}</td><td><b>{rep_val:g}</b></td></tr>\n"
            )


        # 2. Step-Zuordnung je nach Interpolationsmodus aufbauen
        mode = self.combo_interp_mode.currentData()
        map_rows = ""
        if mode == "linear_superpos":
            unused = {self.translations["de"]["opt_unused"], self.translations["en"]["opt_unused"]}
            for row in range(self.table_mapping.rowCount()):
                step_txt = self.table_mapping.item(row, 0).text()
                col_txt = self.table_mapping.cellWidget(row, 1).currentText()
                if col_txt not in unused:
                    map_rows += f"<tr><td>{step_txt}</td><td>Linear</td><td>{col_txt}</td></tr>\n"
        else:
            ch_x = self.combo_nl_ch1.currentText()
            ch_y = self.combo_nl_ch2.currentText()
            for row in range(self.table_mapping.rowCount()):
                item = self.table_mapping.item(row, 0)
                if item.checkState() == Qt.Checked:
                    w_x = self.table_mapping.cellWidget(row, 3)
                    w_y = self.table_mapping.cellWidget(row, 4)
                    sx = w_x.value() if w_x is not None else 0.0
                    sy = w_y.value() if w_y is not None else 0.0
                    val_str = f"{ch_x} = {sx:g}" if mode.startswith("1d") else f"{ch_x} = {sx:g}, {ch_y} = {sy:g}"
                    map_rows += f"<tr><td>{item.text()}</td><td>{mode}</td><td>{val_str}</td></tr>\n"

        # 3. Top-10 Hotspots
        dmg = self.base_mesh.point_data["Damage_D"]
        rep = self.base_mesh.point_data["Repeats_to_Failure"]
        util = self.base_mesh.point_data.get("Utilization_Percent", np.zeros_like(dmg))
        max_s = self.base_mesh.point_data["Max_Signed_Mises_MPa"]
        mean_s = self.base_mesh.point_data["Max_Mean_Stress_MPa"]
        pts = self.base_mesh.points

        top_indices = np.argsort(dmg)[::-1][:min(10, len(dmg))]
        hs_rows = ""
        for rank, idx in enumerate(top_indices, start=1):
            rep_str = f"{rep[idx]:.3e}" if np.isfinite(rep[idx]) else "&infin;"
            hs_rows += (
                f"<tr><td>{rank}</td><td>{int(idx)}</td>"
                f"<td>{pts[idx, 0]:.2f}</td><td>{pts[idx, 1]:.2f}</td><td>{pts[idx, 2]:.2f}</td>"
                f"<td>{max_s[idx]:.2f}</td><td>{mean_s[idx]:.2f}</td>"
                f"<td><b>{dmg[idx]:.4e}</b></td><td><b>{util[idx]:.1f}%</b></td><td>{rep_str}</td></tr>\n"
            )
        return block_rows, map_rows, hs_rows

    def _build_report_html(self, block_rows, map_rows, hs_rows, img_3d, img_haigh, img_woehler, img_loads, img_rfm="", img_dmg_time=""):
        dmg = self.base_mesh.point_data["Damage_D"]
        rep = self.base_mesh.point_data["Repeats_to_Failure"]
        h_node = int(np.argmax(dmg))
        max_d, min_rep = float(dmg[h_node]), float(rep[h_node])
        max_util = self._calc_utilization_percent(max_d)
        min_rep_str = f"{min_rep:.3e}" if np.isfinite(min_rep) else "&infin;"

        h_idx = self.combo_stress_hyp.currentIndex()
        s_idx = self.combo_slope_mode.currentIndex()
        m_idx = self.combo_ms_method.currentIndex()
        sd_eff = self.spin_sd.value() * self.fkm_factor
        norm_txt = self.lbl_norm_info.text() or "Standard (ohne Abminderung / no reduction)"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        active_node = self.spin_haigh_node.value()

        vm_arr = np.asarray(self.base_mesh.point_data.get("Max_vonMises_Static_MPa", [0.0]), dtype=float)
        rp02_v = self.spin_rp02.value()
        jp_v = self.spin_jp.value()
        na = getattr(self, "_node_arrays", None)
        if "Static_Utilization_Percent" in self.base_mesh.point_data and "FKM_Static_Strength_SK_MPa" in self.base_mesh.point_data:
            stat_util_arr = np.asarray(self.base_mesh.point_data["Static_Utilization_Percent"], dtype=float)
            sk_arr = np.asarray(self.base_mesh.point_data["FKM_Static_Strength_SK_MPa"], dtype=float)
            npl_arr = np.asarray(self.base_mesh.point_data.get("FKM_Plastic_Support_npl", np.ones_like(vm_arr)), dtype=float)
            stat_node = int(np.argmax(stat_util_arr))
            stat_util_max = float(stat_util_arr[stat_node])
            max_vm = float(vm_arr[stat_node])
            sk_crit = float(sk_arr[stat_node])
            npl_crit = float(npl_arr[stat_node])
            is_yielding = bool(np.any(vm_arr > sk_arr))
        else:
            stat_node = int(np.argmax(vm_arr))
            max_vm = float(vm_arr[stat_node])
            sk_crit = rp02_v
            npl_crit = 1.0
            stat_util_max = (max_vm / max(rp02_v / jp_v, 1e-6)) * 100.0
            is_yielding = max_vm > rp02_v

        if is_yielding:
            stat_state = "FLIESSEN / YIELDING"
        elif stat_util_max > 100.0:
            stat_state = "STAT. GRENZE / STAT. LIMIT"
        else:
            stat_state = "OK"

        ms_de = (self.translations["de"]["ms_methods"] + ["DNVGL-ST-0361"])[m_idx]
        ms_en = (self.translations["en"]["ms_methods"] + ["DNVGL-ST-0361"])[m_idx]

        parts_rows_html = ""
        for p_idx, p in enumerate(getattr(self, "parts_data", [])):
            chk_item = self.table_parts.item(p_idx, 0)
            is_act = (chk_item.checkState() == Qt.Checked) if chk_item is not None else p.get("active", True)
            st_lbl = "Aktiv / Active" if is_act else "Inaktiv / Inactive"
            sd_p = p["sd_base"] * p.get("fkm_factor", 1.0)
            parts_rows_html += (
                f"<tr><td><b>{p['name']}</b></td><td>{st_lbl}</td>"
                f"<td>{p.get('label', p['norm_code'])}</td>"
                f"<td>k1={p['k1']:.2f}, k2={p['k2']:.2f}, N_D={p['nd']:.2e}, S_D,zul=<b>{sd_p:.1f} MPa</b></td>"
                f"<td>Rm={p['rm']:.0f} MPa, R<sub>p0,2</sub>={p['rp02']:.0f} MPa</td></tr>\n"
            )

        return f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<title>Fatigue Report - {os.path.basename(self.frd_path)}</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #222; margin: 16px; line-height: 1.35; }}
  h1, h2 {{ color: #1f4e78; border-bottom: 2px solid #1f4e78; padding-bottom: 4px; }}
  .en {{ color: #4a607a; font-style: italic; }}
  .kpi-box {{ margin: 12px 0; }}
  .kpi {{ display: inline-block; background: #f4f7fa; border-left: 4px solid #1f4e78; padding: 6px 12px; margin-right: 10px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 0.88em; }}
  th, td {{ border: 1px solid #ccc; padding: 5px 7px; text-align: left; }}
  th {{ background: #1f4e78; color: #fff; }}
  .plot-page {{ page-break-before: always; text-align: center; padding-top: 6px; }}
  .plot-page img {{ max-width: 95%; max-height: 450px; width: auto; height: auto; border: 1px solid #ddd; }}
  .plot-caption {{ font-weight: bold; margin-top: 6px; color: #1f4e78; }}
</style></head><body>
<h1>Betriebsfestigkeits-Nachweis / <span class="en">Fatigue Analysis Report</span></h1>
<p>{APP_NAME} v{APP_VERSION} &bull; {now_str}</p>
<div class="kpi-box">
  <div class="kpi">Kritischer Knoten / <span class="en">Critical Node</span>: <b>{h_node}</b></div>
  <div class="kpi">Max. Schaden / <span class="en">Max. Damage D</span>: <b>{max_d:.4e}</b></div>
  <div class="kpi">Auslastung / <span class="en">Utilization a_BK</span>: <b>{max_util:.1f}%</b></div>
  <div class="kpi">Durchläufe / <span class="en">Repeats</span>: <b>{min_rep_str}</b></div>
  <div class="kpi">Stat. Auslastung / <span class="en">Static Util. a_SK</span>: <b>{stat_util_max:.1f}% ({stat_state})</b></div>
</div>
<h2>1. Eingangsdaten / <span class="en">Input Data</span></h2>
<table>
  <tr><td>FE-Datei / <span class="en">FE File</span></td><td>{os.path.basename(self.frd_path)} ({self.base_mesh.n_points} Knoten)</td></tr>
  <tr><td>Interpolationsmodus / <span class="en">Interpolation Mode</span></td><td><b>{self.combo_interp_mode.currentText()}</b></td></tr>
</table>
<table>
  <tr><th>Block</th><th>Lastdatei / <span class="en">Load File</span></th><th>Typ &amp; Umfang / <span class="en">Type &amp; Scope</span></th><th>Repeats</th></tr>
  {block_rows}
</table>
<table>
  <tr><th>FE-Lastfall / <span class="en">Load Step</span></th><th>Modus / <span class="en">Mode</span></th><th>Zuordnung / Stützstelle / <span class="en">Mapping / Support</span></th></tr>
  {map_rows}
</table>
<h2>2. Parameter / <span class="en">Parameters</span></h2>
<table>
  <tr><th>Bauteil / <span class="en">Part</span></th><th>Status</th><th>Norm / Werkstoff</th><th>Wöhlerlinie / <span class="en">S-N Curve</span></th><th>Statik / <span class="en">Static</span></th></tr>
  {parts_rows_html}
</table>
<table>
  <tr><td>Spannungshypothese / <span class="en">Hypothesis</span></td><td>{self.translations["de"]["stress_hyps"][h_idx]} / <span class="en">{self.translations["en"]["stress_hyps"][h_idx]}</span></td></tr>
  <tr><td>Mittelspannung / <span class="en">Mean Stress</span></td><td>{ms_de} / <span class="en">{ms_en}</span> (M={self.spin_m_fkm.value():.2f}, Rm={self.spin_rm.value():.0f} MPa)</td></tr>

  <tr><td>Statischer Nachweis (FKM) / <span class="en">Static Proof</span></td><td>R<sub>p0,2</sub>={rp02_v:.0f} MPa, n<sub>pl</sub>=<b>{npl_crit:.2f}</b> &rarr; &sigma;<sub>SK</sub>=<b>{sk_crit:.1f} MPa</b>, j<sub>p</sub>={jp_v:.2f} &rarr; &sigma;<sub>zul,stat</sub>=<b>{sk_crit/jp_v:.1f} MPa</b> (&sigma;<sub>vM</sub>={max_vm:.1f} MPa an Node {stat_node})</td></tr>

  <tr><td>Kerbdehnung / <span class="en">Notch Strain</span></td><td>{"Auto-Neuber aktiv / active (&sigma; &gt; R<sub>p0,2</sub>)" if self.chk_auto_neuber.isChecked() else "Linear-elastisch / Linear-elastic"}</td></tr>
</table>
<h2 style="page-break-before: always;">3. Top-10 Hotspots / <span class="en">Top-10 Critical Nodes</span></h2>
<table>
  <tr><th>Rang</th><th>Node</th><th>X</th><th>Y</th><th>Z</th><th>Max &sigma;</th><th>Mean &sigma;</th><th>Damage D</th><th>a<sub>BK</sub> (%)</th><th>Repeats</th></tr>
  {hs_rows}
</table>
<div class="plot-page">
  <h2>4.1 3D-Ansicht / <span class="en">3D View ({self.combo_field.currentText()})</span></h2>
  <img src="data:image/png;base64,{img_3d}" height="410">
</div>
<div class="plot-page">
  <h2>4.2 Haigh-Diagramm / <span class="en">Haigh Diagram (Node {active_node})</span></h2>
  <img src="data:image/png;base64,{img_haigh}" height="410">
</div>
<div class="plot-page">
  <h2>4.3 Rainflow-Matrix / <span class="en">Rainflow Matrix (Node {active_node})</span></h2>
  <img src="data:image/png;base64,{img_rfm}" height="410">
</div>
<div class="plot-page">
  <h2>4.4 Wöhlerlinie / <span class="en">S-N Curve (Node {active_node})</span></h2>
  <img src="data:image/png;base64,{img_woehler}" height="410">
</div>
<div class="plot-page">
  <h2>4.5 Schädigungs-Zeitverlauf / <span class="en">Damage Time History (Node {active_node})</span></h2>
  <img src="data:image/png;base64,{img_dmg_time}" height="410">
</div>
<div class="plot-page">
  <h2>4.6 Last-Zeitreihen / <span class="en">Load Time Series</span></h2>
  <img src="data:image/png;base64,{img_loads}" height="410">
</div>
</body></html>"""

    def export_bilingual_report(self):
        if not self.analysis_done or self.base_mesh is None:
            return
        base_name, _ = os.path.splitext(self.frd_path)
        save_path, selected_filter = QFileDialog.getSaveFileName(
            self, "Report speichern / Save Report",
            base_name + "_report_DE_EN.pdf",
            "PDF Report (*.pdf);;HTML Report (*.html)"
        )
        if not save_path:
            return
        try:
            img_3d = self._plotter_to_base64()
            img_haigh = self._fig_to_base64(self.haigh_fig)
            img_rfm = self._fig_to_base64(self.rfm_fig)
            img_woehler = self._fig_to_base64(self.woehler_fig)
            img_dmg_time = self._fig_to_base64(self.dmg_time_fig)
            img_loads = self._fig_to_base64(self.loads_fig)
            block_rows, map_rows, hs_rows = self._build_report_tables()
            html_out = self._build_report_html(
                block_rows, map_rows, hs_rows, img_3d, img_haigh, img_woehler, img_loads, img_rfm, img_dmg_time
            )

            if save_path.lower().endswith(".pdf"):
                printer = QPrinter(QPrinter.HighResolution)
                printer.setOutputFormat(QPrinter.PdfFormat)
                printer.setOutputFileName(save_path)
                printer.setPageSize(QPageSize(QPageSize.A4))
                printer.setPageOrientation(QPageLayout.Landscape)

                doc = QTextDocument()
                doc.setPageSize(printer.pageRect(QPrinter.Point).size())
                doc.setHtml(html_out)
                doc.print_(printer)
            else:
                with open(save_path, "w", encoding="utf-8") as f:
                    f.write(html_out)

            QMessageBox.information(self, "Report", f"Gespeichert / Saved:\n{save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Fehler / Error", str(e))

    def show_about_dialog(self):
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Über {APP_NAME}" if self.lang == "de" else f"About {APP_NAME}")
        dlg.resize(660, 580)

        layout = QVBoxLayout(dlg)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)

        if self.lang == "de":
            html_text = f"""
            <h2>{APP_NAME}</h2>
            <p><b>Version:</b> {APP_VERSION}<br>
            <b>Lizenz dieser Anwendung:</b> GNU General Public License v3.0 (GPL-3.0)</p>
            <p>Dieses Programm ist freie Software. Sie können es unter den Bedingungen der
            <b>GNU General Public License v3.0</b> weitergeben und/oder modifizieren.</p>
            <p style="background-color: #f4f4f4; padding: 8px; border-left: 3px solid #1f4e78;">
            <b>Hinweis zur Unabhängigkeit:</b> {APP_NAME} ist ein unabhängiges
            Open-Source-Projekt und steht in keiner offiziellen Verbindung zur Robert Bosch GmbH,
            Bosch Research oder ANSYS, Inc. Es nutzt frei verfügbare Open-Source-Bibliotheken
            wie <i>pyLife</i> und <i>ansys-mapdl-reader</i>.
            </p>
            <hr>
            <h3>Verwendete Open-Source-Bibliotheken &amp; Rechtliche Hinweise</h3>
            <p><b>1. pyLife (Bosch Research)</b><br>
            Algorithmen für Rainflow-Zählung, Kollektivbildung und Werkstoffmechanik.<br>
            &bull; Projektseite: <a href="https://github.com">https://github.com</a><br>
            &bull; Dokumentation: <a href="https://readthedocs.io">https://readthedocs.io</a><br>
            &bull; Lizenz: <b>Apache License, Version 2.0</b><br>
            &bull; Copyright &copy; Robert Bosch GmbH und pyLife-Mitwirkende.</p>

            <p><b>2. ansys-mapdl-reader (PyAnsys)</b><br>
            Einlesen binärer Ansys-Ergebnisdateien (.rst) ohne laufende Ansys-Instanz.<br>
            &bull; Projektseite: <a href="https://github.com">https://github.com</a><br>
            &bull; Lizenz: <b>MIT License</b><br>
            &bull; Copyright &copy; ANSYS, Inc. und/oder deren Tochtergesellschaften.
            <i>Ansys</i> und <i>MAPDL</i> sind eingetragene Marken von ANSYS, Inc.</p>

            <p><b>3. Weitere Drittanbieter-Komponenten</b><br>
            &bull; <b>PySide6 (Qt for Python):</b> LGPL v3 / GPL v3<br>
            &bull; <b>PyVista &amp; VTK:</b> MIT / BSD-3-Clause License<br>
            &bull; <b>NumPy, SciPy, Pandas:</b> BSD-3-Clause License<br>
            &bull; <b>Numba:</b> BSD-2-Clause License (Copyright &copy; Anaconda, Inc. and contributors)<br>
            &bull; <b>Matplotlib:</b> PSF / BSD-kompatible Lizenz</p>
            <hr>
            <h3>Haftungsausschluss (Disclaimer)</h3>
            <p style="font-size: 9pt; color: #555555;">
            Die Bereitstellung dieses Programms erfolgt <b>ohne jegliche ausdrückliche oder
            stillschweigende Gewährleistung</b>. Alle Berechnungsergebnisse sind durch qualifizierte
            Berechnungsingenieure eigenverantwortlich zu prüfen.
            </p>
            """
        else:
            html_text = f"""
            <h2>{APP_NAME}</h2>
            <p><b>Version:</b> {APP_VERSION}<br>
            <b>Application License:</b> GNU General Public License v3.0 (GPL-3.0)</p>
            <p>This program is free software: you can redistribute it and/or modify it under
            the terms of the <b>GNU General Public License v3.0</b>.</p>
            <p style="background-color: #f4f4f4; padding: 8px; border-left: 3px solid #1f4e78;">
            <b>Independence Notice:</b> {APP_NAME} is an independent open-source project
            and is not affiliated with, endorsed by, or sponsored by Robert Bosch GmbH,
            Bosch Research, or ANSYS, Inc. It uses open-source libraries such as <i>pyLife</i>
            and <i>ansys-mapdl-reader</i>.
            </p>
            <hr>
            <h3>Third-Party Open-Source Libraries &amp; Legal Notices</h3>
            <p><b>1. pyLife (Bosch Research)</b><br>
            Algorithms for rainflow counting, load collectives, and fatigue strength.<br>
            &bull; Repository: <a href="https://github.com">https://github.com</a><br>
            &bull; Documentation: <a href="https://readthedocs.io">https://readthedocs.io</a><br>
            &bull; License: <b>Apache License, Version 2.0</b><br>
            &bull; Copyright &copy; Robert Bosch GmbH and pyLife contributors.</p>

            <p><b>2. ansys-mapdl-reader (PyAnsys)</b><br>
            Reading binary Ansys result files (.rst) without a running Ansys instance.<br>
            &bull; Repository: <a href="https://github.com">https://github.com</a><br>
            &bull; License: <b>MIT License</b><br>
            &bull; Copyright &copy; ANSYS, Inc. and/or its affiliates.
            <i>Ansys</i> and <i>MAPDL</i> are registered trademarks of ANSYS, Inc.</p>

            <p><b>3. Additional Open-Source Components</b><br>
            &bull; <b>PySide6 (Qt for Python):</b> LGPL v3 / GPL v3<br>
            &bull; <b>PyVista &amp; VTK:</b> MIT / BSD-3-Clause License<br>
            &bull; <b>NumPy, SciPy, Pandas:</b> BSD-3-Clause License<br>
            &bull; <b>Numba:</b> BSD-2-Clause License (Copyright &copy; Anaconda, Inc. and contributors)<br>
            &bull; <b>Matplotlib:</b> PSF / BSD-compatible License</p>
            <hr>
            <h3>Disclaimer of Warranty</h3>
            <p style="font-size: 9pt; color: #555555;">
            This program is distributed in the hope that it will be useful, but <b>WITHOUT ANY
            WARRANTY</b>. All fatigue life and damage results must be independently verified by
            a qualified engineer.
            </p>
            """

        browser.setHtml(html_text)
        layout.addWidget(browser)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons)

        dlg.exec()


    def closeEvent(self, event):
        try:
            if hasattr(self, "plotter") and self.plotter is not None:
                if hasattr(self.plotter, "iren") and self.plotter.iren is not None:
                    self.plotter.iren.remove_all_observers()
                    self.plotter.iren.TerminateApp()
                if hasattr(self.plotter, "render_window") and self.plotter.render_window is not None:
                    self.plotter.render_window.Finalize()
                self.plotter.clear()
                self.plotter.close()
                self.plotter = None
        except Exception:
            pass
        super().closeEvent(event)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setDesktopFileName(APP_NAME)
    window = PyLifeFatigueGUI()
    window.show()
    ret = app.exec()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(ret)


