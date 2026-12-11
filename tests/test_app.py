import pytest

from app import create_app
from train import train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    train(out_dir=d / "artifacts", epochs=30, patience=10, lrs=[1e-2])
    app = create_app(model_path=d / "artifacts" / "model.pt", log_dir=d / "logs")
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    assert client.get("/health").json["status"] == "ok"


def test_samples_and_prediction(client):
    samples = client.get("/api/samples").json["samples"]
    assert len(samples) > 0
    s = samples[0]
    r = client.post("/api/predict", json={"pixels": s["pixels"]})
    assert r.status_code == 200
    body = r.json
    assert 0 <= body["digit"] <= 9
    assert abs(sum(body["probabilities"]) - 1) < 1e-4


@pytest.mark.parametrize("payload", [
    {}, {"pixels": [1] * 63}, {"pixels": ["a"] * 64}, {"pixels": [17] * 64},
    {"pixels": [-1] * 64}, {"pixels": [0] * 64}, {"pixels": [True] * 64},
    {"pixels": [float("nan")] * 64}, [1, 2, 3],
])
def test_bad_input_rejected(client, payload):
    assert client.post("/api/predict", json=payload).status_code == 400


def test_wrong_content_type(client):
    assert client.post("/api/predict", data="x", content_type="text/plain").status_code == 415
