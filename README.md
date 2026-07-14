# LangGraph Agent Basics

A beginner-friendly demonstration of building stateful LLM agents with tool-calling capabilities and conversation memory using **LangChain** and **LangGraph**.

This project implements a ReAct (Reasoning and Action) agent loop that dynamically answers questions about weather, time, and locations by calling external APIs and retaining memory of the conversation.

---

## Features

- **Live Weather Tool**: Fetches live temperature and conditions using the `wttr.in` API.
- **World Time Tool**: Decides and fetches the local time of cities by mapping them to their corresponding IANA timezones via `timeapi.io`.
- **Wikipedia Location Search**: Queries Wikipedia to fetch summary facts about locations.
- **Native Memory State Persistence**: Utilizes LangGraph's `MemorySaver` checkpointer to automatically track conversation context across steps using `thread_id`.
- **Two Architectures Demonstrated**:
  1. High-level prebuilt agent execution (`agent.py`).
  2. Low-level custom `StateGraph` manual implementation (`custom_graph.py`).

---

## Project Structure

- `agent.py`: Uses LangGraph's prebuilt `create_react_agent` executor.
- `custom_graph.py`: Builds the state graph, nodes, edges, and routing logic manually for granular control.
- `.env`: Holds model configuration and private Gemini API Key.
- `.gitignore`: Ensures API keys and local python environments are not committed to Git.

---

## Getting Started

### 1. Prerequisites
Ensure you have Python installed. Clone the repository and navigate to the folder:
```bash
git clone https://github.com/Deekshithpatkar/langgraph-agent-basics.git
cd langgraph-agent-basics
```

### 2. Set Up Virtual Environment
Create and activate a virtual environment, then install the dependencies:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
*(Dependencies: `langchain`, `langgraph`, `langchain-google-genai`, `python-dotenv`)*

### 3. Add API Keys
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.1-flash-lite
```

---

## Running the Code

### 1. Run the Prebuilt Agent
```bash
python agent.py
```

### 2. Run the Custom Manual Graph Agent
```bash
python custom_graph.py
```

---

## How It Works (LangGraph Architecture)

```mermaid
graph TD
    START((Start)) --> Agent[Node: agent]
    Agent --> Decide{Should call tool?}
    Decide -- Yes --> Tools[Node: tools]
    Tools --> Agent
    Decide -- No --> END((End))
```

1. **State**: The graph retains the chat history inside `messages: Annotated[list[BaseMessage], add_messages]`.
2. **Nodes**: 
   - `agent`: Invokes the LLM bound with tools and prepends instructions.
   - `tools`: Prebuilt executor that runs the python tools requested by the LLM.
3. **Conditional Routing**: Looks at the LLM's response. If a tool call exists, it routes to `tools`, otherwise it terminates.
4. **Memory Saver**: The checkpointer serializes and saves the state of the conversation between threads using a unique `thread_id`.
