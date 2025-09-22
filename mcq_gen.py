from IPython.core.debugger import prompt
from langchain.chains import LLMChain
from langchain.chains.qa_with_sources.stuff_prompt import template
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chat_models import ChatOpenAI
from sympy.physics.units import temperature
from langchain.document_loaders import PyPDFLoader

# api key= place your key here
client=ChatOpenAI(openai_api_key=OPENAI_API_KEY, model_name="gpt-3.5-turbo",temperature=0.3)
TEMPLATE="""
text:{text}
you are an expert MCQ maker. Given the text above, generate {number} MCQ in regards to the text and make sure no question repeats and shuffle the alternative of the questions such that the 
answers is not going to be on the same alt throughout the whole questions. The questions should be {tone}
"""
question_template=PromptTemplate(
    input_variables=['text','number','tone'],
    template=TEMPLATE
)
chain=LLMChain(llm=client,prompt=question_template)
text="science is the method of acquiring knowledge through observation and experimentation. there are 6 fields in the study of science. chemistry,biology,physics,physiology,anatomy and many more. Among the branches the most difficult is physics"
chain.run({"text":text,"number":4})

loader=PyPDFLoader("C:/Users/USER/Desktop/updated_resume.pdf")
pages=loader.load_and_split()
prompt=pages[0].page_content
print(chain.run({'text':prompt,'number':10,'tone':'moderate'}))
