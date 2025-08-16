from dotenv import load_dotenv
import os
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, ToolMessage
from operator import add as add_messages
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool

load_dotenv()

# --- Configuration ---
llm = ChatOpenAI(
    model="gpt-4o", temperature=0)

# --- Retriever Setup ---
vectorstore = Chroma(
    collection_name="nyc_house_prices",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
    persist_directory=r"C:\Developer\Codebase\RAG_agent\resources"
)

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5}
    )

@tool
def retriever_tool(query: str) -> str:
    """
    This tool searches and returns information from the NYC House Price Data 2024 document.
    """
    docs = retriever.invoke(query)

    if not docs:
        return "I found no relevant information in the NYC House Price Data 2024 document."
    
    results = [f"Document {i+1}:\n{doc.page_content}" for i, doc in enumerate(docs)]
    
    return "\n\n".join(results)

tools = [retriever_tool]
llm = llm.bind_tools(tools)

# --- Agent State and Graph ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState):
    """Check if the last message contains tool calls."""
    result = state['messages'][-1]
    return hasattr(result, 'tool_calls') and len(result.tool_calls) > 0

system_prompt = """
You are an intelligent AI assistant who answers questions about New York City house prices based on the PDF document loaded into your knowledge base.
Use the retriever tool available to answer questions about the house price data. You can make multiple calls if needed.
If you need to look up some information before asking a follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""

tools_dict = {our_tool.name: our_tool for our_tool in tools}

def call_llm(state: AgentState) -> AgentState:
    """Function to call the LLM with the current state."""
    messages = [SystemMessage(content=system_prompt)] + list(state['messages'])
    message = llm.invoke(messages)
    return {'messages': [message]}

def take_action(state: AgentState) -> AgentState:
    """Execute tool calls from the LLM's response."""
    tool_calls = state['messages'][-1].tool_calls
    results = []
    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query', 'No query provided')}")
        
        if t['name'] not in tools_dict:
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please Retry and Select tool from List of Available tools."
        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")
        
        results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}

graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

graph.add_conditional_edges(
    "llm",
    should_continue,
    {True: "retriever_agent", False: END}
)
graph.add_edge("retriever_agent", "llm")
graph.set_entry_point("llm")

rag_agent = graph.compile()

# --- Main Loop ---
def running_agent():
    print("\n=== RAG AGENT - NYC HOUSE PRICES ===")
    
    while True:
        user_input = input("\nWhat is your question about NYC house prices? (Type 'exit' to quit): ")
        if user_input.lower() in ['exit', 'quit']:
            break
            
        messages = [HumanMessage(content=user_input)]

        result = rag_agent.invoke({"messages": messages})
        
        print("\n=== ANSWER ===")
        print(result['messages'][-1].content)


def main():
    print("Hello from rag-agent!")
    running_agent()



if __name__ == "__main__":
    main()
