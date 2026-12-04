from src.predict import predict

result = predict("i wil hit ali ")

print("Predicted emotion:", result["emotion"])
print("Probabilities:", result["probabilities"])

