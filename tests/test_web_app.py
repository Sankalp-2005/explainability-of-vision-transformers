"""Fast API checks for the local product interface.

The tests use a small synthetic walkthrough result, so they never load a ViT
checkpoint or run an explainer.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
from base64 import b64encode
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import web_app
from xai_vit.explainers.registry import EXPLAINERS
from xai_vit.walkthrough import Prediction, WalkthroughResult


def _walkthrough(methods: tuple[str, ...]) -> WalkthroughResult:
    raw = np.linspace(0.0, 1.0, 224 * 224 * 3, dtype=np.float32).reshape(224, 224, 3)
    attribution = np.linspace(-1.0, 1.0, 224 * 224, dtype=np.float32).reshape(224, 224)
    deletion = {method: np.linspace(0.9, 0.1, 6, dtype=np.float32) for method in methods}
    return WalkthroughResult(
        source_id="test-product-result",
        input_rgb=np.full((32, 40, 3), 130, dtype=np.uint8),
        x_raw=raw,
        normalized_input=np.zeros((1, 3, 224, 224), dtype=np.float32),
        target_idx=3,
        target_probability=0.9,
        top5=(Prediction(index=3, probability=0.9), Prediction(index=1, probability=0.08)),
        maps={method: attribution + index * 0.01 for index, method in enumerate(methods)},
        stages={method: {} for method in methods},
        deletion=deletion,
        insertion={method: values[::-1].copy() for method, values in deletion.items()},
        deletion_auc={method: 0.4 + index * 0.01 for index, method in enumerate(methods)},
        insertion_auc={method: 0.6 + index * 0.01 for index, method in enumerate(methods)},
        runtime_s={method: 0.1 + index * 0.01 for index, method in enumerate(methods)},
        families={method: EXPLAINERS[method].family for method in methods},
        data_cfg={"mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
        device="cpu",
    )


@pytest.fixture
def product_root(tmp_path: Path) -> Path:
    image_path = tmp_path / "samples" / "cat.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (40, 32), "slateblue").save(image_path)
    manifest = tmp_path / "demo_cache" / "manifest.v1.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "gallery_id": "cat-on-sofa",
                        "created_at_utc": "2026-11-11T10:00:00+00:00",
                        "display_name": "Cat on sofa",
                        "description": "Explore one explained Vision Transformer prediction.",
                        "source": {"relative_path": "samples/cat.png"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def _client(product_root: Path) -> tuple[TestClient, web_app.ProductState]:
    state = web_app.ProductState(product_root)
    return TestClient(web_app.create_app(product_root, state)), state


class _RecordingExecutor:
    """Keep API queue tests isolated from the real model worker."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def submit(self, *args: object) -> object:
        self.calls.append(args)
        return object()

    def shutdown(self, **_: object) -> None:
        return None


def _png_upload() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (12, 10), "slateblue").save(buffer, format="PNG")
    return buffer.getvalue()


def _prepared_png() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "goldenrod").save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def _trace_payload() -> dict[str, object]:
    return {
        "token_grid": {"rows": 2, "columns": 2, "patch_size": 16, "patch_count": 4},
        "challenge": {
            "baseline_rgb": [127, 127, 127],
            "milestones": [
                {"fraction": 0.0, "patch_count": 0},
                {"fraction": 0.5, "patch_count": 2},
                {"fraction": 1.0, "patch_count": 4},
            ],
            "methods": {
                "rollout": {
                    "patch_order": [0, 1, 2, 3],
                    "deletion_probabilities": [0.9, 0.4, 0.1],
                    "insertion_probabilities": [0.1, 0.6, 0.9],
                },
                "ig": {
                    "patch_order": [0, 2, 1, 3],
                    "deletion_probabilities": [0.9, 0.2, 0.1],
                    "insertion_probabilities": [0.1, 0.8, 0.9],
                },
            },
        },
        "consensus": {
            "top_fraction": 0.5,
            "top_patch_count": 2,
            "eligible_methods": ["rollout", "ig"],
            "agreement_counts": [2, 1, 1, 0],
            "max_agreement": 2,
        },
        "verdict": {
            "available_method_count": 2,
            "class_specific_method_count": 1,
            "best_deletion_method": "rollout",
            "best_insertion_method": "rollout",
            "shared_top_patch_count": 1,
        },
    }


def _add_prepared_payload(product_root: Path, *, trace: dict[str, object] | None = None) -> None:
    image = _prepared_png()
    payload = {
        "schema_version": web_app.WEB_PAYLOAD_SCHEMA_VERSION,
        "samples": 200,
        "normalized_preview": image,
        "prediction": {
            "label": "3: test class",
            "probability": 0.9,
            "top5": [{"label": "3: test class", "probability": 0.9}],
        },
        "methods": [
            {
                "name": "rollout",
                "label": "Attention Rollout",
                "family": "Attention",
                "description": "Attention flow.",
                "signed": False,
                "overlay": image,
                "deletion_auc": 0.3,
                "insertion_auc": 0.7,
                "runtime_s": 0.1,
            },
            {
                "name": "ig",
                "label": "Integrated Gradients",
                "family": "Gradient & relevance",
                "description": "Integrated attribution.",
                "signed": True,
                "overlay": image,
                "deletion_auc": 0.4,
                "insertion_auc": 0.6,
                "runtime_s": 0.2,
            },
        ],
        "curves": {
            "x": [0.0, 1.0],
            "deletion": {"rollout": [0.9, 0.1], "ig": [0.9, 0.2]},
            "insertion": {"rollout": [0.1, 0.9], "ig": [0.1, 0.8]},
        },
    }
    if trace is not None:
        payload["trace"] = trace
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    path = product_root / "demo_cache" / "web" / "cat-on-sofa" / "prepared.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(encoded)
    manifest_path = product_root / "demo_cache" / "manifest.v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["entries"][0]["source"]["file_sha256"] = hashlib.sha256(
        (product_root / "samples" / "cat.png").read_bytes()
    ).hexdigest()
    manifest["entries"][0]["web_payload"] = {
        "schema_version": web_app.WEB_PAYLOAD_SCHEMA_VERSION,
        "relative_path": "web/cat-on-sofa/prepared.json",
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "samples": 200,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_landing_and_assets_present_a_clean_product_experience(product_root: Path) -> None:
    client, _ = _client(product_root)

    landing = client.get("/")
    stylesheet = client.get("/assets/styles.css")

    assert landing.status_code == 200
    assert "Explainability of Vision Transformers" in landing.text
    assert stylesheet.status_code == 200
    assert ".progress-overlay[hidden]" in stylesheet.text
    for path in ("app/web/index.html", "app/web/assets/app.js", "app/web/assets/styles.css"):
        text = Path(path).read_text(encoding="utf-8").lower()
        assert "cache" not in text
        assert "gallery" not in text
        assert "precompute" not in text


def test_recent_listing_and_media_only_expose_safe_sample_paths(product_root: Path) -> None:
    client, _ = _client(product_root)

    listing = client.get("/api/recent")
    assert listing.status_code == 200
    assert listing.json()["items"] == [
        {
            "id": "cat-on-sofa",
            "title": "Cat on sofa",
            "subtitle": "Explore one explained Vision Transformer prediction.",
            "thumbnail_url": "/media/samples/cat.png",
            "created_at": "2026-11-11T10:00:00+00:00",
            "can_delete": True,
        }
    ]
    assert client.get("/media/samples/cat.png").status_code == 200
    assert client.get("/media/%2E%2E/demo_cache/manifest.v1.json").status_code == 404
    assert client.get("/media/data/anything.jpg").status_code == 404


def test_recent_listing_only_advertises_unique_prepared_public_methods(product_root: Path) -> None:
    manifest_path = product_root / "demo_cache" / "manifest.v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["entries"][0]["methods"] = ["rollout", "not-a-method", "rollout", "random", "ig", 3]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    before_payload, _ = _client(product_root)
    assert "available_methods" not in before_payload.get("/api/recent").json()["items"][0]

    _add_prepared_payload(product_root)
    client, _ = _client(product_root)
    item = client.get("/api/recent").json()["items"][0]

    assert item["available_methods"] == ["rollout", "ig"]
    assert item["recommended_samples"] == 200


def test_recent_analysis_validates_methods_before_live_work(
    product_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = _client(product_root)

    def should_not_prepare(*_: object) -> WalkthroughResult:
        raise AssertionError("Invalid method requests must not prepare an analysis")

    monkeypatch.setattr(web_app, "_prepared_result", should_not_prepare)
    response = client.get("/api/recent/cat-on-sofa/analysis", params={"methods": "not-a-method"})

    assert response.status_code == 422
    assert "invalid" in response.json()["detail"].lower()


def test_prepared_recent_analysis_serialises_without_a_live_model(
    product_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = _client(product_root)
    calls: list[tuple[str, ...]] = []

    def prepared(
        _: web_app.ProductState,
        __: web_app.RecentImage,
        methods: tuple[str, ...],
        ___: int,
    ) -> WalkthroughResult:
        calls.append(methods)
        return _walkthrough(methods)

    monkeypatch.setattr(web_app, "_prepared_result", prepared)
    response = client.get(
        "/api/recent/cat-on-sofa/analysis",
        params={"methods": "rollout,gradcam", "samples": 200},
    )

    assert response.status_code == 200
    payload = response.json()
    assert calls == [("rollout", "gradcam")]
    assert payload["title"] == "Cat on sofa"
    assert payload["prediction"]["probability"] == 0.9
    assert [method["name"] for method in payload["methods"]] == ["rollout", "gradcam"]
    assert payload["curves"]["deletion"].keys() == {"rollout", "gradcam"}
    assert payload["original_url"].startswith("data:image/png;base64,")


def test_prepared_recent_payload_avoids_the_live_xai_path(
    product_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _add_prepared_payload(product_root)
    client, _ = _client(product_root)

    def should_not_load_core(*_: object) -> object:
        raise AssertionError("A prepared Recent image must not load the XAI runtime")

    monkeypatch.setattr(web_app, "_core_config", should_not_load_core)
    response = client.get(
        "/api/recent/cat-on-sofa/analysis",
        params={"methods": "rollout,ig", "samples": 200},
    )

    assert response.status_code == 200
    payload = response.json()
    assert [method["name"] for method in payload["methods"]] == ["rollout", "ig"]
    assert payload["methods"][1]["signed"] is True
    assert payload["original_url"] == "/media/samples/cat.png"
    download = client.get(payload["download_url"])
    assert download.status_code == 200
    assert download.content.startswith(b"PK")
    report = client.get(payload["report_url"])
    assert report.status_code == 200
    assert report.headers["content-type"] == "application/pdf"
    assert report.headers["content-disposition"] == (
        'attachment; filename="cat-on-sofa-evidence-report.pdf"'
    )
    assert report.content.startswith(b"%PDF-")


def test_delete_sample_removes_predictions_but_keeps_the_project_image(product_root: Path) -> None:
    _add_prepared_payload(product_root)
    digest = "a" * 64
    manifest_path = product_root / "demo_cache" / "manifest.v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["entries"][0]["source"]["decoded_rgb_sha256"] = digest
    manifest["entries"].append({
        "gallery_id": "pineapple-kitchen-table",
        "display_name": "Pineapple on a kitchen table",
        "source": {"relative_path": "samples/cat.png"},
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for folder in ("gallery/cat-on-sofa", "recent-samples/cat-on-sofa", f"uploads/{digest}"):
        path = product_root / "demo_cache" / folder
        path.mkdir(parents=True)
        (path / "saved.npz").write_bytes(b"example prediction archive")

    client, _ = _client(product_root)
    analysis = client.get("/api/recent/cat-on-sofa/analysis?methods=rollout")
    assert analysis.status_code == 200
    download = analysis.json()["download_url"]
    assert client.get(download).status_code == 200
    assert client.delete("/api/recent/cat-on-sofa").status_code == 204
    assert client.get(download).status_code == 404
    assert client.get("/api/recent/cat-on-sofa/analysis?methods=rollout").status_code == 404
    assert client.get("/media/samples/cat.png").status_code == 200
    for folder in ("gallery", "web", "recent-samples"):
        assert not (product_root / "demo_cache" / folder / "cat-on-sofa").exists()
    assert not (product_root / "demo_cache" / "uploads" / digest).exists()

    with TestClient(web_app.create_app(product_root)) as restarted:
        items = restarted.get("/api/recent").json()["items"]
        assert [item["title"] for item in items] == ["Pineapple"]


def test_prepared_recent_trace_is_filtered_to_selected_methods(product_root: Path) -> None:
    _add_prepared_payload(product_root, trace=_trace_payload())
    client, _ = _client(product_root)

    response = client.get(
        "/api/recent/cat-on-sofa/analysis",
        params={"methods": "rollout", "samples": 200},
    )

    assert response.status_code == 200
    trace = response.json()["trace"]
    assert trace["token_grid"] == {"rows": 2, "columns": 2, "patch_size": 16, "patch_count": 4}
    assert trace["challenge"]["methods"].keys() == {"rollout"}
    assert trace["consensus"] == {
        "top_fraction": 0.5,
        "top_patch_count": 2,
        "eligible_methods": ["rollout"],
        "agreement_counts": [1, 1, 0, 0],
        "max_agreement": 1,
    }
    assert trace["verdict"] == {
        "available_method_count": 1,
        "class_specific_method_count": 0,
        "best_deletion_method": "rollout",
        "best_insertion_method": "rollout",
        "shared_top_patch_count": 0,
    }


def test_malformed_optional_trace_invalidates_a_prepared_payload(product_root: Path) -> None:
    trace = _trace_payload()
    trace["challenge"] = {"baseline_rgb": [127, 127, 127], "milestones": [], "methods": {}}
    _add_prepared_payload(product_root, trace=trace)
    client, _ = _client(product_root)

    response = client.get(
        "/api/recent/cat-on-sofa/analysis",
        params={"methods": "rollout", "samples": 200},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Analysis requires live processing"


def test_prepared_payload_rejects_a_changed_recent_source(product_root: Path) -> None:
    _add_prepared_payload(product_root)
    Image.new("RGB", (40, 32), "tomato").save(product_root / "samples" / "cat.png")
    client, _ = _client(product_root)

    response = client.get(
        "/api/recent/cat-on-sofa/analysis",
        params={"methods": "rollout", "samples": 200},
    )

    assert response.status_code == 409
    assert response.json()["detail"] == "Analysis requires live processing"


def test_upload_validation_rejects_invalid_files_before_queueing(product_root: Path) -> None:
    client, state = _client(product_root)
    executor = _RecordingExecutor()
    state.executor = executor  # type: ignore[assignment]

    wrong_extension = client.post(
        "/api/analyze",
        data={"methods": '["rollout"]', "samples": "200"},
        files={"image": ("not-an-image.txt", b"not a picture", "text/plain")},
    )
    invalid_image = client.post(
        "/api/analyze",
        data={"methods": '["rollout"]', "samples": "200"},
        files={"image": ("not-an-image.png", b"not a picture", "image/png")},
    )

    assert wrong_extension.status_code == 422
    assert invalid_image.status_code == 422
    assert executor.calls == []
    assert state.jobs == {}


def test_upload_and_recent_live_requests_queue_without_running_a_model(product_root: Path) -> None:
    client, state = _client(product_root)
    executor = _RecordingExecutor()
    state.executor = executor  # type: ignore[assignment]

    upload = client.post(
        "/api/analyze",
        data={"methods": '["rollout","ig"]', "samples": "200"},
        files={"image": ("tabby-cat.png", _png_upload(), "image/png")},
    )
    recent = client.post(
        "/api/recent/cat-on-sofa/analyze",
        data={"methods": '["gradcam"]', "samples": "200"},
    )

    assert upload.status_code == 200
    assert recent.status_code == 200
    upload_job = state.jobs[upload.json()["job_id"]]
    recent_job = state.jobs[recent.json()["job_id"]]
    assert upload_job.title == "Tabby Cat"
    assert upload_job.methods == ("rollout", "ig")
    assert recent_job.title == "Cat on sofa"
    assert recent_job.methods == ("gradcam",)
    assert all(job.status == "queued" for job in (upload_job, recent_job))
    assert len(executor.calls) == 2
    assert all(call[0] is web_app._run_live_job for call in executor.calls)


def test_missing_prepared_result_returns_live_fallback_and_job_errors_are_explained(
    product_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, state = _client(product_root)
    monkeypatch.setattr(web_app, "_prepared_result", lambda *_: None)

    fallback = client.get(
        "/api/recent/cat-on-sofa/analysis",
        params={"methods": "rollout", "samples": 200},
    )
    with state.lock:
        state.jobs["failed"] = web_app.AnalysisJob(
            identifier="failed",
            title="Upload",
            methods=("rollout",),
            samples=200,
            status="error",
            error="The analysis could not complete.",
        )

    status = client.get("/api/jobs/failed")
    result = client.get("/api/jobs/failed/result")

    assert fallback.status_code == 409
    assert fallback.json()["detail"] == "Analysis requires live processing"
    assert status.status_code == 200
    assert status.json()["status"] == "error"
    assert result.status_code == 422
    assert result.json()["detail"] == "The analysis could not complete."


def test_completed_job_exposes_its_result(product_root: Path) -> None:
    client, state = _client(product_root)
    result_id = web_app._store_result(state, _walkthrough(("rollout",)), "Upload", ("rollout",))
    with state.lock:
        state.jobs["finished"] = web_app.AnalysisJob(
            identifier="finished",
            title="Upload",
            methods=("rollout",),
            samples=200,
            status="complete",
            completed=1,
            total=1,
            result_id=result_id,
        )

    job = client.get("/api/jobs/finished")
    result = client.get("/api/jobs/finished/result")

    assert job.status_code == 200
    assert job.json()["status"] == "complete"
    assert job.json()["result_url"] == "/api/jobs/finished/result"
    assert result.status_code == 200
    assert result.json()["methods"][0]["name"] == "rollout"
    report_url = result.json()["report_url"]
    report = client.get(report_url)
    assert report.status_code == 200
    assert report.content.startswith(b"%PDF-")
    assert client.get("/api/results/unknown/report").status_code == 404


def _sampled_upload(image: Image.Image, methods: tuple[str, ...]) -> WalkthroughResult:
    from xai_vit.walkthrough import sampled_patch_counts

    result = _walkthrough(methods)
    result.source_id = "walkthrough_upload_test"
    result.input_rgb = np.asarray(image)
    result.curve_patch_counts = sampled_patch_counts(16, web_app.LIVE_CURVE_INTERVALS)
    for method in methods:
        result.deletion[method] = np.linspace(0.9, 0.1, 9, dtype=np.float32)
        result.insertion[method] = result.deletion[method][::-1].copy()
    return result


def test_upload_history_reopens_after_restart_and_delete_removes_data(
    product_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from xai_vit import walkthrough

    config = web_app._core_config(web_app._project_root(), 200)
    monkeypatch.setattr(web_app, "_core_config", lambda *_: config)
    monkeypatch.setattr(web_app, "_engine_for", lambda *_: object())
    monkeypatch.setattr(
        walkthrough, "run_walkthrough",
        lambda _, image, *, methods, **kw: _sampled_upload(image, methods),
    )

    client, state = _client(product_root)
    executor = _RecordingExecutor()
    state.executor = executor  # type: ignore[assignment]
    for existing_count, methods in enumerate(("rollout", "rollout,ig")):
        response = client.post(
            "/api/analyze",
            data={"methods": methods, "samples": "200"},
            files={"image": ("my-upload.png", _png_upload(), "image/png")},
        )
        assert response.status_code == 200
        _, active_state, job, image_factory = executor.calls[-1]
        web_app._run_live_job(active_state, job, image_factory)
        job_url = f"/api/jobs/{response.json()['job_id']}"
        assert client.get(job_url).json()["status"] == "complete"
        directory = web_app._upload_directory(product_root, job.recent_id)
        assert directory is not None and len(list(directory.glob("*.npz"))) == existing_count
        assert client.get(f"{job_url}/result").status_code == 200
        assert job.history_future is None
        saved = client.post(f"{job_url}/presented")
        assert saved.status_code == 200 and saved.json()["history_warning"] is None
    state.history_executor.shutdown(wait=True)

    with TestClient(web_app.create_app(product_root)) as restarted:
        items = restarted.get("/api/recent").json()["items"]
        saved, = [item for item in items if item["id"].startswith("upload-")]
        assert saved["can_delete"] is True
        assert saved["title"] == "My Upload"
        assert saved["available_methods"] == ["rollout", "ig"]
        assert saved["recommended_samples"] == 200
        identifier = saved["id"]
        directory = web_app._upload_directory(product_root, identifier)
        assert directory is not None and len(list(directory.glob("*.npz"))) == 2
        assert restarted.get(saved["thumbnail_url"]).headers["content-type"] == "image/jpeg"
        analysis = restarted.get(f"/api/recent/{identifier}/analysis?methods=ig")
        assert analysis.status_code == 200
        assert analysis.json()["curves"]["sampled"] is True
        assert analysis.json()["methods"][0]["name"] == "ig"
        download = analysis.json()["download_url"]
        assert restarted.get(download).status_code == 200
        report_url = analysis.json()["report_url"]
        assert restarted.get(report_url).content.startswith(b"%PDF-")

        assert restarted.delete(f"/api/recent/{identifier}").status_code == 204
        assert not directory.exists()
        assert restarted.get(saved["thumbnail_url"]).status_code == 404
        assert restarted.get(f"/api/recent/{identifier}/analysis?methods=ig").status_code == 404
        assert restarted.get(download).status_code == 404
        assert restarted.get(report_url).status_code == 404
        assert restarted.get("/media/samples/cat.png").status_code == 200

    with TestClient(web_app.create_app(product_root)) as restarted:
        items = restarted.get("/api/recent").json()["items"]
        assert [item["id"] for item in items] == ["cat-on-sofa"]


def test_legacy_upload_archive_is_recovered_without_inference(product_root: Path) -> None:
    from xai_vit.demo_cache import save_upload_cache

    image = Image.new("RGB", (12, 10), "slateblue")
    config = web_app._core_config(web_app._project_root(), 200)
    archive = save_upload_cache(
        config, image, _sampled_upload(image, ("rollout",)), ("rollout",),
        root=product_root / "demo_cache", curve_intervals=web_app.LIVE_CURVE_INTERVALS,
    )
    with TestClient(web_app.create_app(product_root)) as client:
        items = client.get("/api/recent").json()["items"]
        saved, = [item for item in items if item["id"].startswith("upload-")]
        assert saved["id"] == f"upload-{archive.parent.name}"
        assert saved["title"].startswith("Recovered upload")
        assert saved["available_methods"] == ["rollout"]
        assert client.get(saved["thumbnail_url"]).status_code == 200
        response = client.get(f"/api/recent/{saved['id']}/analysis?methods=rollout")
        assert response.status_code == 200
        assert response.json()["curves"]["sampled"] is True


def test_startup_warms_the_model_without_blocking_the_homepage(
    product_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = product_root / "configs" / "demo.yaml"
    config.parent.mkdir()
    config.touch()
    started = threading.Event()
    finish = threading.Event()

    def warm(_: web_app.ProductState) -> None:
        started.set()
        finish.wait(timeout=5)

    monkeypatch.setattr(web_app, "_warm_engine", warm)
    with TestClient(web_app.create_app(product_root)) as client:
        try:
            assert started.wait(timeout=2)
            assert client.get("/").status_code == 200
        finally:
            finish.set()
