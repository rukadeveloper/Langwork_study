import streamlit as st
import numpy as np
import pandas as pd

import os
import time

from dotenv import load_dotenv

load_dotenv()

print(f'{os.path.basename(__file__)} 실행됨 {time.strftime("%Y-%m-%d %H:%M:%S")}')
print(f'\tANTHROPIC_API_KEY: {os.getenv("ANTHROPIC_API_KEY")[:20]}')

st.title('기본출력')


