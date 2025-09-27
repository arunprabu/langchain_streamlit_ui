import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv

load_dotenv()

# Pydantic model for structured output
class ContentAnalysis(BaseModel):
    summary: str = Field(description="Brief summary of the content")
    sentiment: str = Field(description="Sentiment: positive, negative, or neutral")
    keywords: list = Field(description="List of main keywords")
    category: str = Field(description="Content category (tech, business, health, etc.)")

def initialize_llm():
    """Initialize the LLM"""
    return ChatOpenAI(model="gpt-4o", temperature=0.3)

def analyze_content(text, llm):
    """Analyze content using LangChain"""
    parser = JsonOutputParser(pydantic_object=ContentAnalysis)
    
    prompt = PromptTemplate.from_template(
        "Analyze the following text and provide structured output:\n{text}\n{format_instructions}"
    ).partial(format_instructions=parser.get_format_instructions())
    
    chain = prompt | llm | parser
    
    try:
        result = chain.invoke({"text": text})
        return result
    except Exception as e:
        st.error(f"Error analyzing content: {str(e)}")
        return None

def generate_content(topic, content_type, style, llm):
    """Generate content using LangChain"""
    prompt = PromptTemplate.from_template(
        "Write a {content_type} about {topic} in {style} style. Make it engaging and informative."
    )
    
    chain = prompt | llm
    
    try:
        response = chain.invoke({
            "topic": topic,
            "content_type": content_type,
            "style": style
        })
        return response.content
    except Exception as e:
        st.error(f"Error generating content: {str(e)}")
        return None

def main():
    st.set_page_config(
        page_title="LangChain Gen AI App",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 LangChain Gen AI Application")
    st.markdown("*Powered by LangChain and OpenAI*")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Check if API key is set
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Please set your OPENAI_API_KEY in .env file")
            st.stop()
        else:
            st.success("✅ OpenAI API Key configured")
        
        # Model selection
        st.subheader("Model Settings")
        model_temp = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    
    # Initialize LLM
    llm = ChatOpenAI(model="gpt-4o", temperature=model_temp)
    
    # Main app tabs
    tab1, tab2 = st.tabs(["📝 Content Generator", "🔍 Content Analyzer"])
    
    # Content Generator Tab
    with tab1:
        st.header("📝 Content Generator")
        
        col1, col2 = st.columns(2)
        
        with col1:
            topic = st.text_input("Enter Topic:", placeholder="e.g., Artificial Intelligence")
            content_type = st.selectbox(
                "Content Type:",
                ["blog post", "social media post", "email", "summary", "article"]
            )
            style = st.selectbox(
                "Writing Style:",
                ["professional", "casual", "technical", "creative", "persuasive"]
            )
        
        with col2:
            if st.button("🚀 Generate Content", type="primary"):
                if topic:
                    with st.spinner("Generating content..."):
                        content = generate_content(topic, content_type, style, llm)
                        if content:
                            st.success("Content generated successfully!")
                            st.text_area("Generated Content:", content, height=300)
                            
                            # Download button
                            st.download_button(
                                label="📥 Download Content",
                                data=content,
                                file_name=f"{topic.replace(' ', '_')}_{content_type}.txt",
                                mime="text/plain"
                            )
                else:
                    st.warning("Please enter a topic")
    
    # Content Analyzer Tab
    with tab2:
        st.header("🔍 Content Analyzer")
        
        text_input = st.text_area(
            "Enter text to analyze:",
            placeholder="Paste your content here...",
            height=200
        )
        
        if st.button("🔍 Analyze Content", type="primary"):
            if text_input:
                with st.spinner("Analyzing content..."):
                    analysis = analyze_content(text_input, llm)
                    
                    if analysis:
                        st.success("Analysis complete!")
                        
                        # Display results in columns
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("📊 Analysis Results")
                            st.write(f"**Summary:** {analysis['summary']}")
                            st.write(f"**Sentiment:** {analysis['sentiment']}")
                            st.write(f"**Category:** {analysis['category']}")
                        
                        with col2:
                            st.subheader("🏷️ Keywords")
                            for keyword in analysis['keywords']:
                                st.badge(keyword)
                        
                        # Display raw JSON
                        with st.expander("View Raw Analysis Data"):
                            st.json(analysis)
            else:
                st.warning("Please enter some text to analyze")
    
    # Footer
    st.markdown("---")
    st.markdown("Built with 🦜 LangChain and Streamlit")

if __name__ == "__main__":
    main()
