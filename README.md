# Real-Time Vision Inference & TensorRT Optimization Pipeline

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv8n-EE4C2C?logo=pytorch&logoColor=white)
![TensorRT 11.5](https://img.shields.io/badge/TensorRT-11.5-76B900?logo=nvidia&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU_%26_CUDA-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving_API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

A production-grade, dual-backend **YOLOv8n** object detection inference and optimization pipeline combining **NVIDIA Tesla T4 TensorRT** GPU benchmarking with zero-GPU **ONNX Runtime** CPU serving via **FastAPI**, **Streamlit**, and **Docker Compose**.

---

## Executive Summary

- **Peak GPU Throughput (Tesla T4):** **TensorRT FP16** achieves **`3.88 ms` mean latency / `257.63 FPS`** (**`2.12x`** speedup over PyTorch GPU) with full accuracy retention (`0.6094` mAP@0.5, `0.4548` mAP@0.5:0.95).
- **Real-Time CPU Serving:** **ONNX Runtime FP32 (CPU)** runs at **`29.88 ms` / `33.47 FPS`** (**`1.99x`** speedup over PyTorch CPU), exceeding 30 FPS with zero GPU dependency at runtime.
- **Model Compression:** Dynamic **ONNX Runtime INT8** quantization reduces serialized weight size by **`72.85%`** (`12.26 MB` -> `3.33 MB`, **`3.68x`** compression) while preserving detection consistency across box-decoding heads by excluding the DFL projection node.
- **Production Engineering:** Typed Pydantic v2 config & API schemas, rotating Windows/Linux-safe logging, self-bootstrapping model export/quantization, headless Matplotlib 300-DPI chart exports, interactive Plotly visual analytics, 21 automated `pytest` tests, GitHub Actions CI, and Docker Compose orchestration.

---

## System Architecture

```mermaid
flowchart LR
    PT["YOLOv8n PyTorch (.pt)"] --> ONNX["ONNX Exporter (opset 17, FP32)"]

    subgraph GPU["GPU Optimization Track (Google Colab Tesla T4)"]
        ONNX --> TRT["TensorRT Builder (FP32 / FP16 / INT8)"]
        COCO["coco128 Calibration & Validation"] --> TRT
        TRT --> T4JSON["tensorrt_t4_benchmark.json"]
    end

    subgraph CPU["CPU Serving Track (Local / Docker)"]
        ONNX --> QUANT["Dynamic INT8 Quantizer (QUInt8)"]
        ONNX --> DET["VisionDetector (ORT CPUExecutionProvider)"]
        QUANT --> DET
        DET --> API["FastAPI Service (:8000)"]
        DET --> UI["Streamlit Dashboard (:8501)"]
        API -- "VISION_API_URL" --> UI
    end

    T4JSON --> PROF["Unified Profiler & Visualizer"]
    DET --> PROF
    PROF --> REPORT["benchmark_results.json + PNG Charts"]
    REPORT --> UI
```

---

## Verified Benchmark Results

All measurements were recorded on static input shape `(1, 3, 640, 640)`:
- **CPU:** Local Intel x86-64 (20 logical cores), Windows 11, ONNX Runtime `1.32.0`, PyTorch `2.16.0+cpu` (`10` warmup / `100` timed iterations).
- **GPU:** Google Colab **NVIDIA Tesla T4** (14.56 GB VRAM), CUDA `13.0`, **TensorRT `11.5.0.63`**, PyTorch `2.14.1+cu130` (`50` warmup / `300` timed iterations, accuracy evaluated on `coco128.yaml`).

![Inference Latency & Throughput Comparison](artifacts/benchmarks/latency_throughput_comparison.png)

![GPU Speed vs. Accuracy Pareto Trade-Off](artifacts/benchmarks/gpu_speed_accuracy_tradeoff.png)

| Backend | Device | Size (MB) | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | FPS | Speedup | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch (FP32 - CPU) | CPU | 6.25 | 59.349 | 57.665 | 71.960 | 79.761 | 16.85 | 1.00x | N/A | N/A |
| **ONNX Runtime (FP32 - CPU)** | **CPU** | **12.26** | **29.882** | **29.497** | **33.048** | **33.901** | **33.47** | **1.99x** | N/A | N/A |
| **ONNX Runtime (INT8 - CPU)** | **CPU** | **3.33** | 67.989 | 64.945 | 93.066 | 94.086 | 14.71 | 0.87x | N/A | N/A |
| PyTorch (FP32 - T4 GPU) | Tesla T4 | 6.25 | 8.225 | 8.006 | 9.558 | 12.914 | 121.58 | 1.00x | 0.6055 | 0.4500 |
| ONNX Runtime (FP32 - T4 GPU) | Tesla T4 | 12.26 | 5.832 | 5.816 | 6.043 | 6.149 | 171.48 | 1.41x | 0.6094 | 0.4548 |
| TensorRT (FP32) | Tesla T4 | 163.83 | 3.910 | 3.880 | 4.286 | 4.345 | 255.73 | 2.10x | 0.6094 | 0.4548 |
| **TensorRT (FP16)** | **Tesla T4** | **163.86** | **3.882** | **3.887** | **3.969** | **3.979** | **257.63** | **2.12x** | **0.6094** | **0.4548** |
| TensorRT (INT8) | Tesla T4 | 163.88 | 3.923 | 3.911 | 3.999 | 4.024 | 254.91 | 2.10x | 0.6094 | 0.4548 |

### Key Engineering Takeaways

1. **TensorRT FP16 delivers peak T4 performance** (`3.88 ms` / `257.63 FPS`, `2.12x` speedup vs. PyTorch GPU) with tight tail latency (`p99 = 3.98 ms` vs. `12.91 ms` in PyTorch) and zero mAP degradation.
2. **TensorRT 11.5 compatibility note:** TensorRT 11+ removed the legacy `IInt8EntropyCalibrator2` API for unquantized FP32 ONNX graphs in favor of explicit Q/DQ quantization. `src/export/trt_builder.py` detects this automatically and falls back cleanly to `BuilderFlag.FP16`, explaining why TensorRT FP16 and INT8 match in latency and mAP on TRT `11.5.0.63`.
3. **ONNX Runtime FP32 is the optimal CPU serving default:** At `29.88 ms` / `33.47 FPS` (`1.99x` faster than PyTorch CPU), it clears the 30 FPS real-time threshold with predictable `p99 = 33.90 ms` tail latency.
4. **Dynamic INT8 trades CPU compute for storage:** `yolov8n_int8.onnx` shrinks the artifact by **`72.85%`** (`12.26 MB` -> `3.33 MB`), ideal for bandwidth-constrained edge distribution, while dynamic per-batch activation quantization adds runtime overhead on non-VNNI x86 CPU workloads (`67.99 ms`).

---

## Quickstart — Local Virtual Environment

### 1. Create `.venv` & Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Export, Quantize, Profile & Generate Charts

```bash
# Export YOLOv8n PyTorch -> static FP32 ONNX (with parity verification)
python -m src.export.onnx_exporter

# Quantize FP32 ONNX -> dynamic INT8 ONNX (excluding DFL head for stability)
python -m src.export.quantizer

# Benchmark local CPU backends and merge verified Tesla T4 GPU results
python -m src.benchmark.profiler

# Regenerate 300-DPI PNG charts from benchmark_results.json
python -m src.benchmark.visualizer
```

### 3. Launch FastAPI & Streamlit

```bash
# Terminal 1: FastAPI Inference Service (Swagger UI at http://localhost:8000/docs)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Interactive Streamlit Dashboard (http://localhost:8501)
streamlit run app/dashboard.py
```

### 4. Run Automated Tests

```bash
pytest -v
```

---

## Quickstart — Docker Compose

Build and start both the FastAPI inference API and the Streamlit dashboard with shared persistent model caching:

```bash
docker compose up --build
```

- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **FastAPI Health Check:** `http://localhost:8000/health`
- **Streamlit Dashboard:** `http://localhost:8501`

To stop and remove containers:

```bash
docker compose down
```

---

## FastAPI `curl` Examples

### Health Check

```bash
curl -s http://localhost:8000/health | python -m json.tool
```

### Unified CPU & Tesla T4 Benchmark Report

```bash
curl -s http://localhost:8000/benchmarks | python -m json.tool
```

### Object Detection (JSON Predictions)

```bash
curl -X POST "http://localhost:8000/predict?backend=onnx_fp32&conf_threshold=0.25&iou_threshold=0.45" \
  -F "file=@sample.jpg" | python -m json.tool
```

### Object Detection (Annotated JPEG + Telemetry Headers)

```bash
curl -D - -X POST "http://localhost:8000/predict/image?backend=onnx_int8&conf_threshold=0.25&iou_threshold=0.45" \
  -F "file=@sample.jpg" \
  --output annotated_result.jpg
```

Response includes custom headers: `X-Backend`, `X-Num-Detections`, `X-Total-Latency-Ms`, and `X-Estimated-FPS`.

---

## Repository Structure

```text
tensorrt-vision-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI (Python 3.11 + pytest)
├── app/
│   ├── __init__.py
│   ├── dashboard.py                     # Interactive Streamlit executive dashboard
│   ├── demo_helpers.py                  # Sample scenes, API fallback & FP32/INT8 comparator
│   ├── main.py                          # FastAPI serving app (/health, /benchmarks, /predict*)
│   └── schemas.py                       # Pydantic v2 request/response schemas
├── artifacts/
│   ├── benchmarks/
│   │   ├── benchmark_results.json       # Unified CPU + Tesla T4 benchmark report
│   │   ├── tensorrt_t4_benchmark.json   # Verified Colab Tesla T4 GPU benchmark data
│   │   ├── latency_throughput_comparison.png
│   │   └── gpu_speed_accuracy_tradeoff.png
│   └── models/                          # Gitignored runtime weights (.pt, .onnx, .engine)
├── colab/
│   └── tensorrt_t4_benchmark.ipynb      # End-to-end Google Colab Tesla T4 benchmark notebook
├── configs/
│   └── config.yaml                      # Central typed configuration
├── src/
│   ├── benchmark/
│   │   ├── profiler.py                  # CPU profiler & unified JSON report merger
│   │   └── visualizer.py                # Interactive Plotly & 300-DPI Matplotlib exporters
│   ├── export/
│   │   ├── onnx_exporter.py             # PyTorch -> ONNX FP32 export & parity check
│   │   ├── quantizer.py                 # ONNX dynamic INT8 quantization & verification
│   │   └── trt_builder.py               # TensorRT 8/10/11+ builder & INT8 entropy calibrator
│   ├── inference/
│   │   ├── postprocessor.py             # Letterbox pre-processing, COCO labels & class-aware NMS
│   │   └── vision_detector.py           # ONNX Runtime CPU engine & styled box renderer
│   └── utils/
│       ├── config_loader.py             # Frozen Pydantic v2 YAML loader
│       └── logger.py                    # Thread-safe rotating console + file logger
├── tests/
│   ├── test_api.py                      # FastAPI integration tests (TestClient + lifespan)
│   └── test_inference.py                # Pre/post-processing, detector & rendering tests
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── README.md
└── requirements.txt
```

---

## GPU Reproducibility (Google Colab Tesla T4)

Open [colab/tensorrt_t4_benchmark.ipynb](colab/tensorrt_t4_benchmark.ipynb) in Google Colab with a **T4 GPU** runtime (`Runtime -> Change runtime type -> T4 GPU`) and run all cells to rebuild TensorRT engines, re-run the `300`-iteration synchronized CUDA benchmark and `coco128.yaml` mAP validation, and download a fresh `tensorrt_t4_benchmark.json`.
