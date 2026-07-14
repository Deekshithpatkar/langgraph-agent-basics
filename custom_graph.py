import os
import urllib.request
import urllib.parse
import json
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

# Load configuration from .env
load_dotenv()

# --- 1. Tools Definition ---

def check_weather(location: str) -> str:
    '''Return the weather forecast and temperature for the specified location.'''
    print(f"\n[Tool Execution] Running check_weather for: {location}")
    try:
        encoded_location = urllib.parse.quote(location)
        url = f"https://wttr.in/{encoded_location}?format=3"
        req = urllib.request.Request(url, headers={'User-Agent': 'curl'})
        with urllib.request.urlopen(req) as response:
            return response.read().decode('utf-8').strip()
    except Exception as e:
        return f"Could not fetch weather due to: {str(e)}"

def get_current_time(timezone: str) -> str:
    '''Return the current date and time for a specified IANA timezone (e.g. "Asia/Kolkata", "America/New_York", "Europe/London"). If the user asks for a city, determine its corresponding timezone first.'''
    print(f"\n[Tool Execution] Running get_current_time for timezone: {timezone}")
    try:
        encoded_tz = urllib.parse.quote(timezone)
        url = f"https://timeapi.io/api/time/current/zone?timeZone={encoded_tz}"
        req = urllib.request.Request(url, headers={'User-Agent': 'curl'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode('utf-8'))
            return f"The current time in {timezone} is {data.get('time')} on {data.get('date')}"
    except Exception as e:
        return f"Could not fetch time due to: {str(e)}"

def get_location_info(location_query: str) -> str:
    '''Return a summary description, facts, and info about a specified place, city, landmark, or country.'''
    print(f"\n[Tool Execution] Running get_location_info for query: {location_query}")
    try:
        encoded_query = urllib.parse.quote(location_query)
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_query}"
        req = urllib.request.Request(url, headers={'User-Agent': 'curl'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode('utf-8'))
            return data.get("extract", f"No detailed summary found for {location_query}.")
    except Exception as e:
        return f"Could not fetch info due to: {str(e)}"

tools = [check_weather, get_current_time, get_location_info]

# --- 2. State Definition ---

class AgentState(TypedDict):
    # messages is a list of BaseMessages. add_messages tells LangGraph to append messages to history
    messages: Annotated[list[BaseMessage], add_messages]

# --- 3. Node Definitions ---

# Node A: Call the model
def call_model(state: AgentState):
    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    model = ChatGoogleGenerativeAI(model=model_name)
    
    # System Instructions
    system_prompt = (
        "You are a helpful assistant with access to weather, time, and location info tools. "
        "If the user asks for the weather, time, or information about a place but does not specify "
        "which city, country, or timezone they are referring to, do NOT assume a default location. "
        "Instead, ask the user to clarify which location they are referring to."
    )
    
    # Prepend the system prompt to the messages list
    messages = [{"role": "system", "content": system_prompt}] + state["messages"]
    
    # Bind the tools so the LLM can make tool calls
    model_with_tools = model.bind_tools(tools)
    response = model_with_tools.invoke(messages)
    
    # Return the updated messages (LangGraph will append this response to state['messages'])
    return {"messages": [response]}

# Node B: Tool Executor Node
tool_node = ToolNode(tools)

# --- 4. Conditional Edge Definition ---

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    # If the last message from the agent contains tool calls, go to "tools"
    if last_message.tool_calls:
        return "tools"
    # Otherwise, stop and return the final answer to the user
    return END

# --- 5. Graph Construction ---

workflow = StateGraph(AgentState)

# Add nodes to the graph
workflow.add_node("agent", call_model)
workflow.add_node("tools", tool_node)

# Set the flow logic
workflow.add_edge(START, "agent")

# Add conditional routing after the agent node runs
workflow.add_conditional_edges(
    "agent",
    should_continue,
)

# Go back to agent after tools run
workflow.add_edge("tools", "agent")

# Compile with memory persistence
memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)

# --- 6. Execution Helper ---

def run_custom_agent(query: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    inputs = {"messages": [{"role": "user", "content": query}]}
    
    print(f"\n--- [Thread: {thread_id}] User asks: '{query}' ---")
    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, data in chunk.items():
            for message in data.get("messages", []):
                if node_name == "agent":
                    if message.tool_calls:
                        for tool_call in message.tool_calls:
                            print(f"[Agent] Decided to run tool: '{tool_call['name']}' with args: {tool_call['args']}")
                    elif message.content:
                        text = message.content if isinstance(message.content, str) else "".join([c.get("text", "") for c in message.content if c.get("type") == "text"])
                        print(f"[Agent] Response: {text}")
                elif node_name == "tools":
                    print(f"[Tool Result] {message.content}")

# Execute two runs to demonstrate state memory persistence
run_custom_agent("what is the time there?", thread_id="custom-session-1")
run_custom_agent("Udupi", thread_id="custom-session-1")
