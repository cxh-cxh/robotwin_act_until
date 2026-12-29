"""Loopback GroundingDINO RGB grounding. Run outside the RoboTwin conda environment."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import logging

from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

MODEL_ID = "IDEA-Research/grounding-dino-base"


def load_detector(device):
    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def detect(image, query):
        text = query.lower().strip().rstrip(".") + "."
        inputs = processor(images=image, text=text, return_tensors="pt").to(device)
        result, = processor.post_process_grounded_object_detection(
            model(**inputs), inputs.input_ids, threshold=0.10, text_threshold=0.25,
            target_sizes=[(image.height, image.width)],
        )
        return [
            {"bbox_xyxy": box, "score": score, "label": label}
            for box, score, label in zip(result["boxes"].tolist(), result["scores"].tolist(), result["text_labels"])
        ]

    return detect


def handler_for(detect):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status, value):
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/detect":
                self._reply(404, {"error": "use POST /detect"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 10 * 1024 * 1024:
                    raise ValueError("invalid request length")
                payload = json.loads(self.rfile.read(size))
                query = payload["query"]
                if not isinstance(query, str) or not query.strip().strip(".").strip():
                    raise ValueError("query must be non-empty text")
                pixels = base64.b64decode(payload["rgb_png_base64"], validate=True)
                with Image.open(BytesIO(pixels)) as source:
                    image = source.convert("RGB")
            except (KeyError, OSError, TypeError, ValueError) as exc:
                self._reply(400, {"error": str(exc)})
                return
            try:
                detections = detect(image, query)
            except Exception:
                logging.exception("GroundingDINO inference failed")
                self._reply(500, {"error": "detector inference failed"})
                return
            self._reply(200, detections)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), handler_for(load_detector(args.device))) as server:
        print(f"GroundingDINO ready on http://127.0.0.1:{args.port}/detect ({args.device})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
