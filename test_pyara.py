from pyara.model import model_eval
from pyara.audio_prepare import prepare_signal, prediction

files = [
    "alg_1_0.wav",
    "alg_10_1.wav",
    "alg_10_1000.wav",
    "alg_10_10002.wav",
    "alg_10_10005.wav",
    "alg_10_10008.wav",
    "alg_10_10010.wav"
]

model = model_eval()

for path in files:
    signal = prepare_signal(path)
    result = prediction(model, signal)
    print(path, "->", result)


#from pyara.audio_prepare import prepare_signal

signal = prepare_signal("alg_1_0.wav")
print(signal.shape)
print(signal.device)
