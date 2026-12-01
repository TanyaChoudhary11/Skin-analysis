import requests

# Replace 'value1', 'value2', ..., 'value18' with actual numbers
data = {
    "features": [0.5, 1.2, 0.8, 0.9, 1.5, 2.1, 0.3, 1.4, 0.7, 1.0, 
                 2.3, 1.1, 0.6, 1.7, 0.4, 0.9, 1.2, 0.8]
}

response = requests.post("http://127.0.0.1:5000/predict", json=data)
print(response.json())
print("HII")
