import requests

def call_ivis_gpt(prompt):
    url = "https://chat.ivislabs.in/api"
    payload = {
        "model": "gpt-4",
        "prompt": prompt,
        "temperature": 0.7
    }
    try:
        response = requests.post(url, json=payload)
        return response.json().get("text", "Sorry, I couldn't get a response.")
    except Exception as e:
        return f"API Error: {e}"
