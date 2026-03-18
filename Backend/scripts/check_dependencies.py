
import sys
print(f"Python executable: {sys.executable}")
print("Importing numpy...")
import numpy
print("Numpy imported.")
print("Importing parselmouth...")
import parselmouth
print("Parselmouth imported.")
print("Importing spacy...")
import spacy
print("Spacy imported.")
try:
    nlp = spacy.load("en_core_web_sm")
    print("Spacy model loaded.")
except Exception as e:
    print(f"Spacy model load failed: {e}")
print("All good.")
