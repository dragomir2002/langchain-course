import os

from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch

from langsmith import Client
from langchain_core.prompts import PromptTemplate

from dotenv import load_dotenv

load_dotenv()

tools = [TavilySearch()]
llm = ChatOllama(model="llama3.2:latest", temperature=0)

client = Client(api_key=os.getenv("LANGSMITH_API_KEY"))
prompt = """
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}
"""

react_prompt = PromptTemplate(
    template=prompt,
    input_variables=["input", "tools", "tool_names", "agent_scratchpad"],
)


agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
chain = agent_executor

def main():
    result = chain.invoke(
        input={
            "input": "search for 3 jobs job listings for an software engineer in Lisbon on Linkedin, and list their details as well as the link to the job posting.",
        }
    )
    print(result)


if __name__ == "__main__":
    main()
