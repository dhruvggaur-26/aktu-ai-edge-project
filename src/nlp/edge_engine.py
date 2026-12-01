"""Edge AI Optimization & ONNX Runtime Inference Module for SentiEdge AI."""

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


class EdgeInferenceEngine:
    """
    Edge-optimized inference engine utilizing ONNX Runtime for low-latency,
    resource-efficient edge deployments of SentiEdge AI NLP models.
    """

    def __init__(self, model_name: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment", onnx_dir: Optional[Path] = None):
        self.model_name = model_name
        self.onnx_dir = Path(onnx_dir or "models/onnx")
        self.onnx_dir.mkdir(parents=True, exist_ok=True)
        self.onnx_path = self.onnx_dir / "sentiment_edge.onnx"
        self.tokenizer = None
        self.session = None

    def export_onnx(self, max_length: int = 128) -> Path:
        """Export PyTorch transformer model to ONNX format for Edge AI runtime."""
        from transformers import AutoModelForSequenceClassification

        print(f"[EdgeEngine] Exporting {self.model_name} to ONNX format...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        model.eval()

        dummy_text = "Government launched a new support scheme."
        dummy_inputs = tokenizer(
            dummy_text,
            return_tensors="pt",
            max_length=max_length,
            padding="max_length",
            truncation=True,
        )

        input_names = ["input_ids", "attention_mask"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        }

        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
                str(self.onnx_path),
                input_names=input_names,
                output_names=["logits"],
                dynamic_axes=dynamic_axes,
                opset_version=14,
                do_constant_folding=True,
            )

        print(f"[EdgeEngine] Successfully exported model to: {self.onnx_path}")
        return self.onnx_path

    def load_session(self):
        """Load ONNX runtime inference session with optimized CPU execution provider."""
        if not ONNX_AVAILABLE:
            raise RuntimeError("onnxruntime is not installed.")

        if not self.onnx_path.exists():
            self.export_onnx()

        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return self.session

    def predict_edge(self, text: str, max_length: int = 128) -> Dict[str, Any]:
        """Run fast Edge inference using ONNX Runtime."""
        if self.session is None:
            self.load_session()

        start = time.perf_counter()
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            max_length=max_length,
            padding="max_length",
            truncation=True,
        )

        ort_inputs = {
            "input_ids": inputs["input_ids"].astype(np.int64),
            "attention_mask": inputs["attention_mask"].astype(np.int64),
        }

        ort_outs = self.session.run(None, ort_inputs)
        logits = ort_outs[0][0]

        # Softmax
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        pred_idx = int(np.argmax(probs))

        labels = ["negative", "neutral", "positive"]
        label = labels[pred_idx] if pred_idx < len(labels) else "neutral"
        latency_ms = (time.perf_counter() - start) * 1000

        return {
            "sentiment": label,
            "confidence": round(float(probs[pred_idx]), 4),
            "edge_latency_ms": round(latency_ms, 2),
            "engine": "ONNX Runtime (Edge CPU)",
        }
