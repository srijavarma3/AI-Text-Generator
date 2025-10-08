import streamlit as st
from transformers import pipeline, GPT2LMHeadModel, GPT2Tokenizer
import torch

# Set page config
st.set_page_config(
    page_title="AI Sentiment Text Generator",
    page_icon="✍️",
    layout="wide"
)

# Initialize models (cached for performance)
@st.cache_resource
def load_models():
    """Load sentiment analysis and text generation models"""
    # Sentiment Analysis Model
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    
    # Text Generation Model
    model_name = "gpt2-medium"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    
    return sentiment_analyzer, tokenizer, model

# Sentiment-based prompt engineering
def create_sentiment_prompt(user_prompt, sentiment):
    """Create a sentiment-aligned prompt for text generation"""
    sentiment_prefixes = {
        "POSITIVE": "In an optimistic and cheerful tone, ",
        "NEGATIVE": "In a somber and concerning tone, ",
        "NEUTRAL": "In a balanced and objective tone, "
    }
    
    prefix = sentiment_prefixes.get(sentiment, "")
    return f"{prefix}{user_prompt}"

def generate_text(prompt, tokenizer, model, max_length=200, temperature=0.8):
    """Generate text using GPT-2 model"""
    inputs = tokenizer.encode(prompt, return_tensors="pt")
    
    # Set attention mask
    attention_mask = torch.ones(inputs.shape, dtype=torch.long)
    
    # Generate text
    outputs = model.generate(
        inputs,
        attention_mask=attention_mask,
        max_length=max_length,
        temperature=temperature,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        no_repeat_ngram_size=2,
        pad_token_id=tokenizer.eos_token_id
    )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

# Main App
def main():
    # Header
    st.title("✍️ AI Sentiment-Based Text Generator")
    st.markdown("""
    This application generates text based on the sentiment of your input prompt.
    The AI analyzes your prompt's sentiment and creates content that matches that emotional tone.
    """)
    
    # Load models
    with st.spinner("Loading AI models... (this may take a moment)"):
        sentiment_analyzer, tokenizer, model = load_models()
    
    # Sidebar for settings
    st.sidebar.header("⚙️ Settings")
    
    manual_sentiment = st.sidebar.checkbox("Manual Sentiment Selection")
    
    if manual_sentiment:
        selected_sentiment = st.sidebar.selectbox(
            "Choose Sentiment",
            ["POSITIVE", "NEGATIVE", "NEUTRAL"]
        )
    
    max_length = st.sidebar.slider(
        "Text Length (words approximately)",
        min_value=50,
        max_value=500,
        value=200,
        step=50
    )
    
    temperature = st.sidebar.slider(
        "Creativity Level",
        min_value=0.5,
        max_value=1.5,
        value=0.8,
        step=0.1,
        help="Higher values make output more creative but less focused"
    )
    
    # Main input area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Enter Your Prompt")
        user_prompt = st.text_area(
            "What would you like the AI to write about?",
            height=150,
            placeholder="E.g., Write about the future of technology..."
        )
    
    with col2:
        st.subheader("ℹ️ About")
        st.info("""
        **How it works:**
        1. Enter your writing prompt
        2. AI detects the sentiment
        3. Generates text matching that sentiment
        
        **Tips:**
        - Be specific in your prompts
        - Try different creativity levels
        - Experiment with manual sentiment selection
        """)
    
    # Generate button
    if st.button("🚀 Generate Text", type="primary", use_container_width=True):
        if not user_prompt.strip():
            st.error("⚠️ Please enter a prompt first!")
            return
        
        with st.spinner("🔍 Analyzing sentiment..."):
            # Detect sentiment
            if not manual_sentiment:
                sentiment_result = sentiment_analyzer(user_prompt)[0]
                detected_sentiment = sentiment_result['label']
                confidence = sentiment_result['score']
            else:
                detected_sentiment = selected_sentiment
                confidence = 1.0
            
            # Display sentiment
            st.success(f"**Detected Sentiment:** {detected_sentiment} (Confidence: {confidence:.2%})")
        
        with st.spinner("✨ Generating text..."):
            # Create sentiment-aware prompt
            enhanced_prompt = create_sentiment_prompt(user_prompt, detected_sentiment)
            
            # Generate text
            generated_text = generate_text(
                enhanced_prompt,
                tokenizer,
                model,
                max_length=max_length,
                temperature=temperature
            )
        
        # Display results
        st.subheader("📄 Generated Text")
        st.markdown("---")
        st.write(generated_text)
        st.markdown("---")
        
        # Download option
        st.download_button(
            label="📥 Download Generated Text",
            data=generated_text,
            file_name="generated_text.txt",
            mime="text/plain"
        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>Built with Streamlit & Hugging Face Transformers | 
        Sentiment Analysis: DistilBERT | Text Generation: GPT-2</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()