from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from mushroom_ai.config.settings import Settings
from mushroom_ai.inference.factory import create_vlm
from mushroom_ai.models import RecognitionRequest, RecognitionResponse
from mushroom_ai.retrieval.stub import StubImageRetriever, StubTextRetriever
from mushroom_ai.safety.postprocess import apply_safety_postprocess

settings = Settings()
app = FastAPI(title="Wild Mushroom Morphology Assistant", version="0.1.0")
vlm = create_vlm(settings)
image_retriever = StubImageRetriever()
text_retriever = StubTextRetriever()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": settings.model_mode,
        "model_id": settings.model_id if settings.model_mode == "transformers" else None,
        "edibility_judgment": "disabled",
    }


@app.post("/recognize", response_model=RecognitionResponse)
def recognize(request: RecognitionRequest):
    evidence = image_retriever.retrieve(request.image_path, top_k=3)
    analysis = vlm.analyze(request.image_path, request.instruction, evidence)
    answer = apply_safety_postprocess(
        request.instruction,
        analysis["visible_morphology"],
        analysis["uncertainty"],
        analysis["model_answer"],
    )
    return RecognitionResponse(
        visible_morphology=analysis["visible_morphology"],
        similar_species=evidence,
        uncertainty=analysis["uncertainty"],
        answer=answer,
    )


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!doctype html>
    <html lang="zh-CN">
      <head><meta charset="utf-8"><title>野生菌形态识别辅助</title></head>
      <body>
        <h1>野生菌形态识别辅助系统</h1>
        <p>基础 Stub Demo：仅提供形态辅助和安全拒答，不判定可食性或毒性。</p>
      </body>
    </html>
    """


def main():
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port)
