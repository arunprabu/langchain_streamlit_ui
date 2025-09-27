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



st.title("Welcome to Content Generator AI Agent!")
st.write("Generate your content here.")
st.button("Click me!")

tab1, tab2 = st.tabs(["Content Generator Agent", "Content Analyzer Agent"])

with tab1:
    st.header("Content Generator")
    
with tab2:
    st.header("Content Analyzer")
    
