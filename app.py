from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import streamlit as st
import tempfile
from gtts import gTTS
from deep_translator import GoogleTranslator
import requests, json

@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model
        
uploaded_files = st.file_uploader("Upload an image", type = ["jpg","jpeg","png","webp"], accept_multiple_files = True)


processor, model = load_model()


def generate_alt_text(processor, model,file):
    image = Image.open(file).convert("RGB")
    st.image(image, caption=f"Uploaded Image: {file.name}", use_container_width=True)

    inputs = processor(images=image, return_tensors = "pt")
    out = model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)

    st.write(caption)
    return caption

def translator(text, dest_language):
    translated_text = GoogleTranslator(source='auto', target=dest_language).translate(text)
    st.success(translated_text)
    return translated_text


def speak_alt_text_st(text, lang="en"):
    tts = gTTS(text=text, lang=lang, slow=False)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        tts.save(f.name)
        return f.name
    
if uploaded_files:
    for file in uploaded_files:
        caption=generate_alt_text(processor,model,file)
        dest_language = st.selectbox("Choose language", ["en", "fr", "es", "de"])
        translation = translator(caption, dest_language)
        audio = speak_alt_text_st(translation,dest_language)
        if audio:
            st.audio(audio, format="audio/mp3")












