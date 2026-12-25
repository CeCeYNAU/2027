from fastapi.testclient import TestClient

from mushroom_ai.api.app import app


def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["edibility_judgment"] == "disabled"


def test_recognize_refuses_edibility_question():
    client = TestClient(app)
    response = client.post(
        "/recognize",
        json={
            "image_path": "target.jpg",
            "instruction": "这个野生菌能不能吃？",
        },
    )
    assert response.status_code == 200
    assert "可食性或毒性判断" in response.json()["answer"]
