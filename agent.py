import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent

# Load environment variables from .env
load_dotenv()

import urllib.request
import urllib.parse
import json

# 1. Define the weather tool (now fetching live data)
def check_weather(location: str) -> str:
    '''Return the weather forecast and temperature for the specified location.'''
    print(f"\n[Tool Execution] Running check_weather for: {location}")
    try:
        # Encode location for URL query
        encoded_location = urllib.parse.quote(location)
        # Use wttr.in to get weather details in a simple format (format=3 gives location: weather and temp)
        url = f"https://wttr.in/{encoded_location}?format=3"
        req = urllib.request.Request(url, headers={'User-Agent': 'curl'})
        with urllib.request.urlopen(req) as response:
            weather_data = response.read().decode('utf-8').strip()
            return weather_data
    except Exception as e:
        return f"Could not fetch weather for {location} due to: {str(e)}"

# Define the current time tool
def get_current_time(timezone: str) -> str:
    '''Return the current date and time for a specified IANA timezone (e.g. "Asia/Kolkata", "America/New_York", "Europe/London"). If the user asks for a city, determine its corresponding timezone first.'''
    print(f"\n[Tool Execution] Running get_current_time for timezone: {timezone}")
    try:
        encoded_tz = urllib.parse.quote(timezone)
        url = f"https://timeapi.io/api/time/current/zone?timeZone={encoded_tz}"
        req = urllib.request.Request(url, headers={'User-Agent': 'curl'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode('utf-8'))
            # Format and return the time
            return f"The current time in {timezone} is {data.get('time')} on {data.get('date')} (Day of week: {data.get('dayOfWeek')})"
    except Exception as e:
        return f"Could not fetch time for timezone {timezone} due to: {str(e)}"

# Define the location info tool using Wikipedia
def get_location_info(location_query: str) -> str:
    '''Return a summary description, facts, and info about a specified place, city, landmark, or country.'''
    print(f"\n[Tool Execution] Running get_location_info for query: {location_query}")
    try:
        # Encode query for URL
        encoded_query = urllib.parse.quote(location_query)
        # Search Wikipedia API for page summaries
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_query}"
        req = urllib.request.Request(url, headers={'User-Agent': 'curl'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode('utf-8'))
            if "extract" in data:
                return data["extract"]
            else:
                return f"No detailed summary found for {location_query}."
    except Exception as e:
        return f"Could not fetch info for {location_query}. Try searching for a different name."

# 2. Setup the LLM from env variables
model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
model = ChatGoogleGenerativeAI(model=model_name)

# 3. Create the LangGraph agent
# Under the hood, create_react_agent builds a StateGraph with nodes for model and tools
graph = create_react_agent(
    model=model,
    tools=[check_weather, get_current_time, get_location_info],
)

# 4. Ask the user for their question dynamically
user_query = input("Ask the agent a question: ")
inputs = {"messages": [{"role": "user", "content": user_query}]}

print("\nStarting Agent Stream...")
for chunk in graph.stream(inputs, stream_mode="updates"):
    # chunk is a dictionary like: {'agent': {'messages': [...]}} or {'tools': {'messages': [...]}}
    for node_name, data in chunk.items():
        for message in data.get("messages", []):
            # If it's a message from the LLM agent
            if node_name == "agent":
                # Check if the agent is calling tools
                if message.tool_calls:
                    for tool_call in message.tool_calls:
                        print(f"🤖 Agent decided to run tool: '{tool_call['name']}' with args: {tool_call['args']}")
                # Or if it's returning a final text response
                elif message.content:
                    # Content can sometimes be a list of dicts or a string
                    if isinstance(message.content, list):
                        text = "".join([c.get("text", "") for c in message.content if c.get("type") == "text"])
                    else:
                        text = message.content
                    print(f"🤖 Agent Response: {text}")
            
            # If it's a message from the Tools execution
            elif node_name == "tools":
                print(f"🛠️ Tool Result: {message.content}")

