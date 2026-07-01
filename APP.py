import streamlit as st
from transformers import ViltProcessor, ViltForQuestionAnswering
from PIL import Image
import torch

st.set_page_config(
    page_title="Visual Question Answering",
    page_icon="🖼️"
)

st.title("🖼️ Visual Question Answering")

@st.cache_resource
def load_model():
    processor = ViltProcessor.from_pretrained("trained_vilt")
    model = ViltForQuestionAnswering.from_pretrained("trained_vilt")

    model.eval()

    return processor, model

processor, model = load_model()

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    question = st.text_input(
        "Ask a Question",
        placeholder="What is in the image?"
    )

    if st.button("Get Answer"):

        if not question.strip():
            st.warning("Please enter a question.")

        else:

            with torch.no_grad():

                encoding = processor(
                    image,
                    question,
                    return_tensors="pt"
                )

                outputs = model(**encoding)

                predicted_idx = outputs.logits.argmax(-1).item()

                answer = model.config.id2label[predicted_idx]

            st.success(f"Answer: {answer}")
