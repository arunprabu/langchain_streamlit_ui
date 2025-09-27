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

def content_analyzer_agent():
    st.set_page_config(
        page_title="LangChain Gen AI App",
        layout="wide"
    )
    
    st.title("LangChain Gen AI Application")
    st.markdown("*Powered by LangChain and OpenAI*")
    
    # Initialize LLM
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
 
    st.header("🔍 Content Analyzer")
    
    text_input = st.text_area(
        "Enter text to analyze:",
        placeholder="Paste your content here...",
        height=200
    )
    
    if st.button("Analyze Content", type="primary"):
        if text_input:
            with st.spinner("Analyzing content..."):
                analysis = analyze_content(text_input, llm)
                
                if analysis:
                    st.success("Analysis complete!")
                    
                    # Display results in columns
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Analysis Results")
                        st.write(f"**Summary:** {analysis['summary']}")
                        st.write(f"**Sentiment:** {analysis['sentiment']}")
                        st.write(f"**Category:** {analysis['category']}")
                    
                    with col2:
                        st.subheader("Keywords")
                        for keyword in analysis['keywords']:
                            st.badge(keyword)
                    
                    # Display raw JSON
                    with st.expander("View Raw Analysis Data"):
                        st.json(analysis)
        else:
            st.warning("Please enter some text to analyze")
    
    # Footer
    st.markdown("---")
    st.markdown("Built with LangChain and Streamlit")

if __name__ == "__main__":
  content_analyzer_agent()
