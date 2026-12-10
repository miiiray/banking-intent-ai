import json
from contextlib import asynccontextmanager
from pathlib import Path

import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fastapi.responses import FileResponse


# main.py, app klasöründe; models ise bir üst klasörde.
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Eğitimde kullanılan ön işleme bilgilerini oku.
    with open(
        MODEL_DIR / "preprocessing.json",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=config["max_tokens"],
        standardize=config["standardize"],
        split=config["split"],
        output_mode="int",
        output_sequence_length=config["max_len"],
        vocabulary=config["vocabulary"],
    )

    model = tf.keras.models.load_model(
        MODEL_DIR / "cnn_best.keras",
        compile=False,
    )

    categories = config["categories"]

    if model.output_shape[-1] != len(categories):
        raise ValueError("The number of model outputs does not match the number of categories.")

    if model.input_shape[-1] != config["max_len"]:
        raise ValueError("The model input length does not match max_len.")

    app.state.model = model
    app.state.vectorizer = vectorizer
    app.state.categories = categories

    yield


app = FastAPI(
    title="Banking Intent API",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=5000,
        description="A banking message in English",
    )


class PredictResponse(BaseModel):
    category: str
    confidence: float = Field(ge=0, le=1)


@app.post("/predict", response_model=PredictResponse)
def predict(data: PredictRequest):
    # Mesajı eğitimdeki yöntemle sayılara dönüştür.
    tokens = app.state.vectorizer(
        tf.constant([data.text])
    )

    # Boşluk veya yalnızca noktalama içeren mesajları reddet.
    if not bool(tf.reduce_any(tokens != 0).numpy()):
        raise HTTPException(
            status_code=422,
            detail="The message must contain at least one word.",
        )

    # Dropout kapalı şekilde tahmin üret.
    probabilities = app.state.model(
        tokens,
        training=False,
    ).numpy()[0]

    predicted_index = int(probabilities.argmax())

    return PredictResponse(
        category=app.state.categories[predicted_index],
        confidence=float(probabilities[predicted_index]),
    )


@app.get("/", response_class=FileResponse)
def home():
    html_path = Path(__file__).resolve().parent / "index.html"
    return FileResponse(html_path)