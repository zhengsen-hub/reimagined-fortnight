import torch
import sounddevice as sd 
from transformers import pipeline

# --- Configuration ---
model_id = "kotoba-tech/kotoba-whisper-v2.2"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
device = "cuda:0" if torch.cuda.is_available() else "cpu"
model_kwargs = {"attn_implementation": "sdpa"} if torch.cuda.is_available() else {}

# --- Audio Recording Constants ---
# FIX 2: Defined the missing constants
SAMPLE_RATE = 16000  # Whisper models require 16kHz audio
CHUNK_DURATION = 5   # Record in 5-second chunks
CHUNK_SAMPLES = int(CHUNK_DURATION * SAMPLE_RATE)

# Record Audio
def record_audio_chunk():
    """Records a fixed-duration audio chunk from the microphone."""
    print("\nListening...")
    # sd.rec() records in the background. It returns a NumPy array.
    audio_chunk = sd.rec(samplerate=SAMPLE_RATE, channels=1, frames=CHUNK_SAMPLES, dtype='float32')
    sd.wait()  # Wait until the recording is finished
    print("Recording finished.")
    return audio_chunk.flatten() 

# --- Load Model ---
print("Loading model...")
pipe = pipeline(
    "automatic-speech-recognition",  # <-- FIX 3: Explicitly define the task
    model=model_id,
    torch_dtype=torch_dtype,
    device=device,
    model_kwargs=model_kwargs,
    trust_remote_code=True, # This is correct for custom models
)
print(f"Model loaded successfully on {device}.")


# --- Main Transcription Loop ---
def main():
    """Main loop for live transcription."""
    print("Starting live transcription. Press Ctrl+C to stop.")
    try:
        while True:
            # 1. Record a chunk of audio
            audio_data = record_audio_chunk()

            # 2. Transcribe the audio chunk
            print("Transcribing...")
            # Pass the audio data as a NumPy array.
            # You can also pass the sample rate explicitly if needed.
            result = pipe(
                audio_data,
                # Forcing language and task is a robust way to ensure good results
                generate_kwargs={"language": "japanese", "task": "transcribe"}
            )
            transcription = result["text"]

            # 3. Print the result
            if transcription:
                print(f">> {transcription}")
            else:
                print(">> (No speech detected or silent)")

    except KeyboardInterrupt:
        print("\nStopping transcription.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    main()