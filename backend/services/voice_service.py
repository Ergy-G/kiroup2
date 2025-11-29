from gtts import gTTS
import os
import speech_recognition as sr
import io
import uuid

def generate_tts_audio(text: str, lang: str = 'ar') -> str | None:
    """
    Generates TTS audio using gTTS and saves it to a file.
    Returns the file path.
    """
    try:
        tts = gTTS(text=text, lang=lang)
        # Use a unique filename to avoid caching issues or conflicts
        filename = f"output_{uuid.uuid4().hex[:8]}.mp3"
        output_path = os.path.join(os.getcwd(), filename)
        tts.save(output_path)
        return output_path
    except Exception as e:
        print(f"[ERROR] TTS Error: {e}")
        return None

def speech_to_text(audio_file_path: str, lang: str = 'ar-EG') -> str:
    """
    Converts audio file to text using SpeechRecognition.
    Supports 'google' (online) or 'vosk' (offline if configured).
    For now, defaulting to Google for simplicity unless Vosk is requested.
    """
    r = sr.Recognizer()
    try:
        with sr.AudioFile(audio_file_path) as source:
            audio_data = r.record(source)
            # Recognize speech using Google Web Speech API
            text = r.recognize_google(audio_data, language=lang)
            return text
    except sr.UnknownValueError:
        return "" # Could not understand audio
    except sr.RequestError as e:
        print(f"[ERROR] STT Request Error: {e}")
        return ""
    except Exception as e:
        print(f"[ERROR] STT Error: {e}")
        return ""
