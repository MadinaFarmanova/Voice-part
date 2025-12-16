import requests
import pyttsx3

# Rasa REST endpoint (Rasa server must be running with: rasa run --enable-api)
RASA_URL = "http://localhost:5005/webhooks/rest/webhook"

# Initialize TTS engine
engine = pyttsx3.init()

def speak(text: str):
    print("Bot:", text)
    engine.say(text)
    engine.runAndWait()

def send_to_rasa(message: str) -> str:
    payload = {"sender": "user", "message": message}
    response = requests.post(RASA_URL, json=payload)
    try:
        data = response.json()
    except Exception:
        return "Sorry, I had trouble talking to the brain (Rasa)."

    if not data:
        return "I didn't get any response from Rasa."

    # Rasa REST returns a list of messages; we take the first 'text'
    return data[0].get("text", "")

print("Type a message to talk to your Rasa assistant. Type 'quit' to exit.\n")

while True:
    user_msg = input("You: ")
    if user_msg.lower().strip() in ["quit", "exit", "q"]:
        break

    reply = send_to_rasa(user_msg)
    if reply:
        speak(reply)
    else:
        speak("I don't know what to say.")

