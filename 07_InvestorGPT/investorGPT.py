import os
import time
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from langchain.messages import HumanMessage, SystemMessage
from langchain_openai.chat_models.base import ChatOpenAI

llm = ChatOpenAI(
    temperature=0.1,
    model='gpt-4o'
) 

# Tools and Agent
from Tools import agent

# file load & cache

# Streamlit
st.set_page_config(
    page_title="InvestorGPT"
)

st.markdown(
    """
    # InvestorGPT

    Welcome to InvestorGPT.

    Write down the name of a company and our Agent will do the research for you.
    """
)

company = st.text_input("Write the name of the company you are interested on.")

if company:
    result = agent.invoke({
        "messages": [
            SystemMessage(content="""
                You are a hedge fund manager.          
                You evaluate a company and provide your opinion and reasons why the stock is a buy or not.    
                Consider the performance of a stock, the company overview and the company income statement.          
                Be assertive in your judgement and recommend the stock or advise the user against it.
            """),
            HumanMessage(content=company)
        ]
    })

    st.write(result['messages'][-1].content.replace('$',r"\$"))