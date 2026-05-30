import sounddevice as sd
import soundfile as sf

duration = 4
sample_rate = 22050

print("Speak now...")
audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
sd.wait()

sf.write("test.wav", audio, sample_rate)
print("Recording saved as test.wav")
