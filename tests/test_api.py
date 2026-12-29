"""Automated integration tests for the FastAPI inference and benchmark service."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import BenchmarkReportResponse, HealthResponse, PredictionResponse


@pytest.fixture(scope="module")
def api_client() -> Iterator[TestClient]:
    """Yield a TestClient with FastAPI lifespan startup/shutdown enabled."""
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def sample_jpeg_bytes() -> bytes:
    """Encode a valid synthetic 640x480 BGR image as JPEG bytes."""
    image = np.full((480, 640, 3), fill_value=120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok, "Failed to encode synthetic JPEG image for API tests."
    return encoded.tobytes()


def test_health_endpoint_returns_healthy(api_client: TestClient) -> None:
    """Verify GET /health returns 200 healthy with both ONNX models ready."""
    response = api_client.get("/health")
    assert response.status_code == 200

    parsed = HealthResponse.model_validate(response.json())
    assert parsed.status == "healthy"
    assert parsed.available_backends == ["onnx_fp32", "onnx_int8"]
    assert parsed.models_ready == {"onnx_fp32": True, "onnx_int8": True}


def test_benchmarks_endpoint_returns_cpu_and_t4_records(
    api_client: TestClient,
) -> None:
    """Verify GET /benchmarks returns valid CPU and Tesla T4 GPU benchmark records."""
    response = api_client.get("/benchmarks")
    assert response.status_code == 200

    parsed = BenchmarkReportResponse.model_validate(response.json())
    assert len(parsed.cpu_info) > 0
    assert parsed.gpu_info is not None
    assert parsed.gpu_info.get("gpu_name") == "Tesla T4"

    devices = {record.device for record in parsed.records}
    assert "CPU" in devices
    assert "Tesla T4" in devices
    assert all(
        record.mean_latency_ms > 0.0 and record.throughput_fps > 0.0
        for record in parsed.records
    )


@pytest.mark.parametrize("backend", ["onnx_fp32", "onnx_int8"])
def test_predict_endpoint_valid_jpeg(
    api_client: TestClient,
    sample_jpeg_bytes: bytes,
    backend: str,
) -> None:
    """Verify POST /predict returns schema-valid predictions for both backends."""
    response = api_client.post(
        "/predict",
        params={"backend": backend, "conf_threshold": 0.25, "iou_threshold": 0.45},
        files={"file": ("sample.jpg", sample_jpeg_bytes, "image/jpeg")},
    )
    assert response.status_code == 200

    parsed = PredictionResponse.model_validate(response.json())
    assert parsed.filename == "sample.jpg"
    assert parsed.backend == backend
    assert parsed.image_width == 640
    assert parsed.image_height == 480
    assert parsed.num_detections == len(parsed.detections)
    assert parsed.latency.preprocess_ms >= 0.0
    assert parsed.latency.inference_ms >= 0.0
    assert parsed.latency.postprocess_ms >= 0.0
    assert parsed.latency.total_ms > 0.0
    assert parsed.estimated_fps > 0.0


@pytest.mark.parametrize("bad_payload", [b"not-a-valid-image", b""])
def test_predict_endpoint_rejects_invalid_bytes(
    api_client: TestClient,
    bad_payload: bytes,
) -> None:
    """Verify POST /predict returns HTTP 400 for empty or corrupt image uploads."""
    response = api_client.post(
        "/predict",
        files={"file": ("corrupt.jpg", bad_payload, "image/jpeg")},
    )
    assert response.status_code == 400


def test_predict_image_endpoint_returns_jpeg_and_headers(
    api_client: TestClient,
    sample_jpeg_bytes: bytes,
) -> None:
    """Verify POST /predict/image returns annotated JPEG bytes and telemetry headers."""
    response = api_client.post(
        "/predict/image",
        params={"backend": "onnx_fp32", "conf_threshold": 0.25, "iou_threshold": 0.45},
        files={"file": ("sample.jpg", sample_jpeg_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["x-backend"] == "onnx_fp32"
    assert int(response.headers["x-num-detections"]) >= 0
    assert float(response.headers["x-total-latency-ms"]) > 0.0
    assert float(response.headers["x-estimated-fps"]) > 0.0

    decoded = cv2.imdecode(
        np.frombuffer(response.content, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert decoded is not None
    assert decoded.shape == (480, 640, 3)


def test_degraded_mode_health_and_predict_503(
    api_client: TestClient,
    sample_jpeg_bytes: bytes,
) -> None:
    """Verify missing detector reports degraded health and returns HTTP 503."""
    original_detector = app.state.detector
    app.state.detector = None
    try:
        health_resp = api_client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "degraded"

        pred_resp = api_client.post(
            "/predict",
            files={"file": ("sample.jpg", sample_jpeg_bytes, "image/jpeg")},
        )
        assert pred_resp.status_code == 503

        img_resp = api_client.post(
            "/predict/image",
            files={"file": ("sample.jpg", sample_jpeg_bytes, "image/jpeg")},
        )
        assert img_resp.status_code == 503
    finally:
        app.state.detector = original_detector

    recovered = api_client.get("/health")
    assert recovered.status_code == 200
    assert recovered.json()["status"] == "healthy"
