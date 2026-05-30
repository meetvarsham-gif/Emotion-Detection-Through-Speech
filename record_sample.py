import sounddevice as sd
import soundfile as sf

emotion = input("Enter emotion name (happy/sad/angry/neutral): ")
filename = input("Enter file name (example: sample1): ")

DURATION = 3
SAMPLE_RATE = 22050

print("Speak now...")
audio = sd.rec(int(DURATION * SAMPLE_RATE),
               samplerate=SAMPLE_RATE,
               channels=1)
sd.wait()

path = f"dataset/{emotion}/{filename}.wav"
sf.write(path, audio, SAMPLE_RATE)

print(f"Saved to {path}")
