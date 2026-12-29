import os
from dotenv import load_dotenv

load_dotenv()

from langchain_anthropic import ChatAnthropic

client = ChatAnthropic(model='claude-sonnet-5-5', max_tokens=4096)

response = client.invoke("Claude를 한 문장으로 설명해줘.")

print('answer: ', response.content)