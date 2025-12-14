from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from transformers import VitsModel, AutoTokenizer
import hashlib
import os
import soundfile as sf
import torch

model = VitsModel.from_pretrained("facebook/mms-tts-ayr")
tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-ayr")


app = FastAPI()

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def hashfilename(text):
    hash_object = hashlib.md5(text.encode())
    return hash_object.hexdigest() + ".wav"


@app.post("/tts/ayr")
async def tts_ayr(request: Request):
    data = await request.json()
    text = data.get("text", "")
    filename = hashfilename(text)

    if os.path.exists(filename):
        with open(filename, "rb") as f:
            wav_data = f.read()
            return Response(content=wav_data, media_type="audio/wav")

    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        output = model(**inputs).waveform

    out = output.squeeze().cpu().numpy()
    sf.write(filename, out, samplerate=model.config.sampling_rate)

    with open(filename, "rb") as f:
        wav_data = f.read()
        return Response(content=wav_data, media_type="audio/wav")
