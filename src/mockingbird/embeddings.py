"""Optional local BirdNET 2.4 features for human imitations and bird recordings."""
from importlib.metadata import distribution
from threading import Lock

import numpy as np

from .retrieval import RATE, resample, unit


class BirdEncoder:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter, OpResolverType
        root = distribution("birdnetlib").locate_file("birdnetlib/models/analyzer")
        model = root/"BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"
        self.labels = (root/"BirdNET_GLOBAL_6K_V2.4_Labels.txt").read_text().splitlines()
        self.interpreter = Interpreter(
            model_path=str(model), num_threads=2,
            experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]["index"]
        self.output = self.interpreter.get_output_details()[0]["index"]
        self.lock = Lock()

    def encode(self, active):
        y = resample(active, RATE, 48000)
        y /= max(np.max(np.abs(y)), 1e-8)
        window = 144000
        if len(y) < window:
            pad = window-len(y)
            y = np.pad(y, (pad//2, pad-pad//2))
        starts = np.linspace(0, len(y)-window, int(np.ceil(len(y)/window)), dtype=int)
        vectors, logits = [], []
        with self.lock:
            for start in starts:
                self.interpreter.set_tensor(self.input, y[None, start:start+window])
                self.interpreter.invoke()
                vectors.append(self.interpreter.get_tensor(self.output-1)[0])
                logits.append(self.interpreter.get_tensor(self.output)[0])
        embedding = unit(np.mean(vectors, axis=0))
        if embedding.shape != (1024,):
            raise ValueError("Expected BirdNET 2.4 embeddings.")
        return embedding, np.max(logits, axis=0)
