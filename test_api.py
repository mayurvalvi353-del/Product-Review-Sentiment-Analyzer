
import requests

API_URL = "http://127.0.0.1:5000"

reviews = [
    "The camera is excellent, but the battery drains quickly.",
    "The display is bright and beautiful.",
    "The phone is slow and disappointing.",
    "The product is average for its price."
]

response = requests.post(
    "http://127.0.0.1:5000/predict_batch",
    json={"reviews": reviews},
    timeout=180
)

print("HTTP Status:", response.status_code)
print(response.json())