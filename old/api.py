import requests

url = "https://www.texmesonet.org/api/Stations"
response = requests.get(url)
stations = response.json()

print(stations)
