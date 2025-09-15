from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import streamlit as st
import tempfile
from gtts import gTTS
from deep_translator import GoogleTranslator
import requests, json


st.set_page_config(
    page_title="AI Accessibility Enhancer",
    page_icon="💙",
    layout="wide"  
)

st.markdown("""
        <style>
            .title{
            font-size: 60px;
            font-weight: 700;
            text-align: center;
            color: #4A90E2;
            }

            .sub-title{
            font-size: 20px;
            text-align: center;
            color: #C9CDCF;
            }

            .body-text {
            font-size: 20px;       
            color: #eaeaea;        
            text-align: center;    
            margin-top: 15px;
            margin-bottom: 15px;
            }

            .result-text {
            font-size: 22px;
            font-weight: 500;
            line-height: 1.6;
            color: #ffffff;        
            background-color: #59AC7735;  
            padding: 15px;
            border-radius: 12px;
            margin-top: 20px;
            }

            .result-label {
            font-weight: 700;
            color: #4A90E2;        
            }

            div[data-baseweb="select"] {
            width: 680px !important;
            min-height: 60px !important;    /* adjust width */
            font-size: 36px !important;   /* larger text inside */
            }

            div[data-baseweb="select"] > div {
            min-height: 65px !important;
            }

            div[data-baseweb="popover"] li {
            font-size: 30px !important;      /* Bigger text */
            padding: 15px 20px !important;   /* More padding for height */
            min-height: 40px !important;     /* Minimum height for options */
            line-height: 3.0 !important;     /* Better line spacing */
            }

            .stAudio{
            width: 680px !important;   /* make player wider */
            height: 50px !important;
            margin-top: 0px;
            margin-bottom: 0px;   /* make player taller */
            }

          
        </style>
            
            """, unsafe_allow_html=True)

st.markdown('<div class = "title">AI Accessibility Enhancer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload an image → Generate Caption → Translate → Listen</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

processor, model = load_model()


languages = {
    "English": "en",
    "Yoruba": "yo",
    "Hausa": "ha",
    "Igbo": "ig",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Hindi": "hi",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese": "zh",
    "Russian": "ru",
    "Arabic": "ar"
}

with col1:      
    st.markdown("<br>", unsafe_allow_html=True)
    uploaded_files = st.file_uploader("Upload an image", type = ["jpg","jpeg","png","webp"], accept_multiple_files = True)
    def generate_alt_text(processor, model,file):
        image = Image.open(file).convert("RGB")
        st.image(image, caption=f"Uploaded Image: {file.name}", width=670)

        inputs = processor(images=image, return_tensors = "pt")
        out = model.generate(**inputs)
        caption = processor.decode(out[0], skip_special_tokens=True)

        #st.write(caption)
        return caption
    
def translator(text, dest_language):
    translated_text = GoogleTranslator(source='auto', target=dest_language).translate(text)
    #st.success(translated_text)
    return translated_text


def speak_alt_text_st(text, lang="en"):
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
            tts.save(f.name)
            return f.name
    except ValueError:
        st.error(f"Audio not available for '{lang}'.")
        
    
if uploaded_files:
    for file in uploaded_files:
        caption=generate_alt_text(processor,model,file)
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            selected_lang_name = st.selectbox("Choose language", list(languages.keys()))
            dest_language = languages[selected_lang_name]
            translation = translator(caption, dest_language)

            st.markdown(f'<div class="result-text">{translation}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

            audio = speak_alt_text_st(translation,dest_language)
            if audio:
                st.audio(audio, format="audio/mp3")












