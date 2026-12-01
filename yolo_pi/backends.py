"""Moteurs d'inférence. Même interface : infer(blob) -> sortie (1, 4 + nb_classes, N).

Chaque backend expose aussi ce qu'il lit dans les métadonnées écrites par Ultralytics
à l'export : `names` (noms des classes : COCO ou ton dataset fine-tuné), `family`
(ex. "yolo26n") et `input_size`.

`input_uint8` : False -> blob (1, 3, S, S) float32 [0, 1] (ONNX, NCNN) ;
                True  -> (1, S, S, 3) uint8 RGB (Hailo, la normalisation est dans le HEF).
"""

import ast
import contextlib
import json
import os
import re
from pathlib import Path

import numpy as np

from .coco import COCO_CLASSES


def _family(description: str) -> str:
    """'Ultralytics YOLO26n model trained on ...' -> 'yolo26n'."""
    m = re.search(r"YOLO(v?\d+)([nsmlx])", description or "")
    return f"yolo{m.group(1)}{m.group(2)}".lower() if m else "unknown"


def _names_from_dict(d) -> list[str]:
    return [d[i] for i in sorted(d)] if d else list(COCO_CLASSES)


class OnnxBackend:
    """ONNX Runtime CPU. Moteur par défaut : simple à installer, bien optimisé ARM."""

    name = "onnx"
    input_uint8 = False

    def __init__(self, model_path: str, threads: int):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads  # 4 = un thread par cœur du Pi 5
        opts.inter_op_num_threads = 1        # graphe séquentiel : rien à paralléliser ici
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # Taille d'entrée figée dans le modèle exporté (640 ou 320)
        self.input_size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else None

        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = _names_from_dict(ast.literal_eval(meta["names"]) if "names" in meta else None)
        self.family = _family(meta.get("description", ""))

    def infer(self, blob: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: blob})[0]

    def close(self) -> None:
        pass


class NcnnBackend:
    """NCNN (Tencent). Souvent plus rapide qu'ONNX Runtime sur CPU ARM.

    Attend le dossier produit par `yolo export model=yolo26n.pt format=ncnn`
    (contient model.ncnn.param, model.ncnn.bin et metadata.yaml).
    """

    name = "ncnn"
    input_uint8 = False

    def __init__(self, model_dir: str, threads: int):
        import ncnn

        d = Path(model_dir)
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads
        self.net.opt.use_vulkan_compute = False  # pas de GPU Vulkan utile sur le Pi
        self.net.load_param(str(d / "model.ncnn.param"))
        self.net.load_model(str(d / "model.ncnn.bin"))
        self._ncnn = ncnn

        meta = self._read_metadata(d / "metadata.yaml")
        self.names = _names_from_dict(meta["names"])
        self.family = _family(meta["description"])
        self.input_size = meta["imgsz"]

    @staticmethod
    def _read_metadata(path: Path) -> dict:
        """Lecture minimale de metadata.yaml (évite d'ajouter PyYAML sur le Pi)."""
        meta = {"names": {}, "description": "", "imgsz": None}
        if not path.exists():
            return meta
        section = None
        for line in path.read_text().splitlines():
            if not line.startswith(" ") and ":" in line:
                key, val = line.split(":", 1)
                section, val = key.strip(), val.strip()
                if section == "description":
                    meta["description"] = val.strip("'\"")
            elif section == "names" and ":" in line:
                k, v = line.split(":", 1)
                meta["names"][int(k)] = v.strip().strip("'\"")
            elif section == "imgsz" and line.strip().startswith("-") and meta["imgsz"] is None:
                meta["imgsz"] = int(line.strip()[1:])
        return meta

    def infer(self, blob: np.ndarray) -> np.ndarray:
        ex = self.net.create_extractor()
        ex.input("in0", self._ncnn.Mat(np.ascontiguousarray(blob[0])))
        _, out = ex.extract("out0")
        return np.asarray(out)[None]  # (84, N) -> (1, 84, N)

    def close(self) -> None:
        pass


class HailoBackend:
    """Accélérateur Hailo-8 (AI HAT+ du Raspberry Pi 5) via HailoRT (`sudo apt install hailo-all`).

    Attend le .hef produit par hailo_tools/compile_hef.py : le réseau est coupé avant le décodage
    (6 sorties brutes), décodé ensuite sur le CPU par yolo_head.py. Les noms de classes et
    la taille d'entrée sont lus dans <modèle>.meta.json (écrit à la compilation), car un
    HEF ne contient pas les métadonnées d'Ultralytics.

    L'appareil est ouvert une fois pour toutes (contexte gardé ouvert) : chaque image ne
    coûte qu'un transfert PCIe + l'inférence. close() libère l'appareil (indispensable
    avant de le rouvrir après une erreur).
    """

    name = "hailo"
    input_uint8 = True

    def __init__(self, hef_path: str, timeout_ms: int = 2000):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoSchedulingAlgorithm,
                                    HailoStreamInterface, InferVStreams, InputVStreamParams,
                                    OutputVStreamParams, VDevice)
        from .yolo_head import split_head_outputs

        meta_path = Path(hef_path).with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self._stack = contextlib.ExitStack()
        try:
            self.hef = HEF(hef_path)
            params = VDevice.create_params()
            # Pas d'ordonnanceur multi-réseaux : un seul réseau, activé à la main (plus simple,
            # et une erreur claire si un autre programme tient déjà l'accélérateur).
            params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
            device = self._stack.enter_context(VDevice(params=params))
            cfg = ConfigureParams.create_from_hef(hef=self.hef, interface=HailoStreamInterface.PCIe)
            group = device.configure(self.hef, cfg)[0]
            try:   # timeout : une inférence bloquée lève une exception au lieu de figer le programme
                in_p = InputVStreamParams.make(group, format_type=FormatType.UINT8,
                                               timeout_ms=timeout_ms)
                out_p = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32,
                                                 timeout_ms=timeout_ms)
            except TypeError:   # ancienne version de HailoRT sans timeout_ms
                in_p = InputVStreamParams.make(group, format_type=FormatType.UINT8)
                out_p = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
            self._pipe = self._stack.enter_context(InferVStreams(group, in_p, out_p))
            self._stack.enter_context(group.activate(group.create_params()))
        except BaseException:
            self._stack.close()
            raise

        inp = self.hef.get_input_vstream_infos()[0]
        self.input_name = inp.name
        h, w, c = (int(x) for x in inp.shape)
        if h != w or c != 3:
            self.close()
            raise ValueError(f"Entrée du HEF inattendue : {inp.shape} (attendu S x S x 3)")
        self.input_size = h
        outs = self.hef.get_output_vstream_infos()
        self.output_names = [o.name for o in outs]
        names = meta.get("names")
        try:
            self._pairs, nc = split_head_outputs([tuple(int(x) for x in o.shape) for o in outs],
                                                 len(names) if names else None)
        except ValueError:
            self.close()
            raise
        self.names = list(names) if names else [f"classe{i}" for i in range(nc)]
        self.family = meta.get("family", "unknown")
        self.device_info = f"{len(outs)} sorties {[tuple(o.shape) for o in outs]}"

    def infer(self, batch: np.ndarray) -> np.ndarray:
        from .yolo_head import decode_head

        res = self._pipe.infer({self.input_name: batch})
        return decode_head([res[n] for n in self.output_names], self.input_size, self._pairs)

    def close(self) -> None:
        stack, self._stack = getattr(self, "_stack", None), None
        if stack is not None:
            stack.close()


def load_backend(model: str, threads: int | None = None):
    threads = threads or min(4, os.cpu_count() or 4)
    if Path(model).is_dir():
        return NcnnBackend(model, threads)
    if model.endswith(".onnx"):
        return OnnxBackend(model, threads)
    if model.endswith(".hef"):
        return HailoBackend(model)
    raise ValueError(f"Modèle non reconnu : {model} (attendu : .onnx, .hef ou dossier *_ncnn_model)")
