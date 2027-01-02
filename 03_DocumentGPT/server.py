import os
import time
import hashlib
import json
from pathlib import Path
from dotenv import load_dotenv

import streamlit as st
from langchain_core.prompts.chat import ChatPromptTemplate
from langchain_openai.chat_models.base import ChatOpenAI
from langchain_core.runnables.base import RunnableLambda
from langchain_core.runnables.passthrough import RunnablePassthrough
from langchain_core.documents import Document
from langchain_unstructured import UnstructuredLoader
from langchain_core.embeddings import Embeddings
from langchain_openai.embeddings.base import OpenAIEmbeddings
from langchain_text_splitters.character import CharacterTextSplitter
from langchain_community.vectorstores import FAISS

# LangChain의 컨텍스트 안에 있는 Callback Handlers
# 기본적으로 LLM의 이벤트를 listen하는 클래스
from langchain_core.callbacks.base import BaseCallbackHandler

load_dotenv()

# LLM 로직을 구성합니다.
class ChatCallbackHandler(BaseCallbackHandler):

  # LLM 작업 시작 시 호출
  def on_llm_start(self, *args, **kwargs):
    self.message = ""
    self.message_box = st.empty()

  # LLM 작업 종료 시 호출
  def on_llm_end(self, *args, **kwargs):
    save_message(self.message, "ai")

  # LLM이 생성하는 새로운 토큰마다 호출
  def on_llm_new_token(self, token, *args, **kwargs):
    self.message += token
    self.message_box.markdown(self.message)


llm = ChatOpenAI(model="gpt-4o", temperature=0.1, streaming=True, callbacks=[ChatCallbackHandler()])

prompt = ChatPromptTemplate.from_messages([
  ("system", "Answer the question using ONLY the following context. Context: {context}"),
  ("user", "{question}")
])



def format_docs(docs):
  """Retrieve된 docs들을 하나의 문자열로 만듭니다"""
  return "\n\n".join(doc.page_content for doc in docs)

def call_chain(retriever, message):
  chain = (
    {
      "context": retriever | RunnableLambda(format_docs),
      "question": RunnablePassthrough()
    }
    | prompt
    | llm
  )

  response = chain.invoke(message)
  return response

# ----- File Load & Cache -----

upload_dir = r'./.cache/files'
embedding_dir = r'./.cache/embeddings'

if not os.path.exists(upload_dir):
  os.makedirs(upload_dir)

if not os.path.exists(embedding_dir):
  os.makedirs(embedding_dir)

class FileCacheEmbeddings(Embeddings):
  """
    임베딩 결과를 파일로 캐싱하는 래퍼입니다.
    처음 보는 문장만 실제 모델에 보내고, 계산한 벡터는 캐싱해두었다가 다음에는 파일에서 꺼내씁니다.
  """

  def __init__(self, underlying: Embeddings, cache_dir: str, namespace: str = ""):
    self.underlying = underlying
    self.cache_dir = Path(cache_dir)
    self.cache_dir.mkdir(parents=True, exist_ok=True)
    self.namespace = namespace

  def _path(self, text: str) -> Path:
    raw = (self.namespace + text).encode("utf-8")
    key = hashlib.sha256(raw).hexdigest()
    return self.cache_dir / f"{key}.json"

  def embed_documents(self, texts: list[str]) -> list[list[float]]:
    results: list = [None] * len(texts)
    missing = []

    for i, text in enumerate(texts):  # results → texts, 시작 번호 1 제거
      p = self._path(text)
      if p.exists():
        results[i] = json.loads(p.read_text())
      else:
        missing.append(i)

    if missing:
      new_vectors = self.underlying.embed_documents([texts[i] for i in missing])
      for i, vec in zip(missing, new_vectors):
        results[i] = vec  # 추가
        self._path(texts[i]).write_text(json.dumps(vec))

    return results
  
  def embed_query(self, text: str):
    return self.underlying.embed_query(text)

  # 최초 호출 시에는 실행되나 리턴값을 cache 해두고, 호출을 재실행하지 않는다.
@st.cache_resource(show_spinner="Embedding file...")
def embed_file(file):
  file_content = file.read()
  file_path = os.path.join(upload_dir, file.name)

  with open(file_path, 'wb') as f:
    f.write(file_content)

  splitter = CharacterTextSplitter.from_tiktoken_encoder(
    separator="\n",
    chunk_size=600,
    chunk_overlap=60
  )

  loader = UnstructuredLoader(file_path)

  docs = loader.load()

  merged = Document(page_content="\n\n".join(doc.page_content for doc in docs),metadata={"source": file_path})
  docs = splitter.split_documents([merged])

  embeddings = OpenAIEmbeddings()
  cached_embeddings = FileCacheEmbeddings(
    embeddings,
    os.path.join(embedding_dir, file.name),
    namespace=embeddings.model
  )

  vectorstore = FAISS.from_documents(docs, cached_embeddings)

  retriever = vectorstore.as_retriever()

  return retriever


# 챗봇 메시지 로직
def save_message(message, role):
  st.session_state['messages'].append({"message": message, "role": role})

def send_message(message, role, save=True):
  with st.chat_message(role):
    st.markdown(message)
  if save:
    save_message(message, role)

def paint_history():
  for message in st.session_state['messages']:
    send_message(message['message'], message['role'], save=False)

st.set_page_config(
  page_title="DocumentGPT"
)

st.title("DocumentGPT")

with st.sidebar:
  file = st.file_uploader(
    label="Upload a .txt .pdf or .docs file",
    type=["pdf", "txt", "docx"]
  )

if file:
  retriever = embed_file(file)

  send_message("준비되었습니다. 질문해보세요!", "ai", save=False)

  paint_history()

  message = st.chat_input("업로드한 file에 대해 질문해보세요.")

  if message:
    send_message(message, "human")
    with st.chat_message("ai"):
      response = call_chain(retriever, message)

else:
  st.markdown("""
    안녕하세요!
    이 챗봇을 사용해서 파일들에 대해 AI에게 질문해보세요.
    sidebar에 업로드해주세요.
  """)

  st.session_state['messages'] = []