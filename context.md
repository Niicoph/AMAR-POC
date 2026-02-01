# Project: AMAR - Microsoft 365 Agent

## Folder Structure
```
amar/
├── src/
│   ├── app.py
│   ├── start_server.py
│   ├── agents/
│   │   └── amar.py
│   └── plugins/
├── venv/
├── .env
├── .env.example
├── requirements.txt
└── context.md
```

## File Explanations
This section contains everything about what each file does.

### Configuration Files

#### .env.example
Contains environment variables for the application:
- `CONNECTIONS__SERVICE_CONNECTION__SETTINGS__CLIENTID`: Azure AD Client ID
- `CONNECTIONS__SERVICE_CONNECTION__SETTINGS__CLIENTSECRET`: Azure AD Client Secret
- `CONNECTIONS__SERVICE_CONNECTION__SETTINGS__TENANTID`: Azure AD Tenant ID
- `AZURE_OPENAI_ENDPOINT`: Azure OpenAI service endpoint
- `AZURE_OPENAI_API_VERSION`: Azure OpenAI API version
- `AZURE_OPENAI_API_KEY`: Azure OpenAI API key

#### requirements.txt
Python dependencies for the project:
- `pydantic`: Data validation and settings management
- `semantic-kernel`: Microsoft Semantic Kernel for AI orchestration
- `microsoft-agents-authentication-msal`: MSAL authentication for Microsoft Agents
- `microsoft-agents-hosting-core`: Core hosting functionality for Microsoft Agents
- `microsoft-agents-hosting-aiohttp`: AioHTTP hosting implementation for Microsoft Agents
- `microsoft-agents-activity`: Activity handling for Microsoft Agents

### Source Code

#### src/app.py
**Main application entry point** that orchestrates all components:

**Initialization:**
- Loads environment variables and agent SDK configuration
- Creates `MemoryStorage` for state persistence
- Initializes `MsalConnectionManager` for Azure AD authentication
- Sets up `CloudAdapter` for agent communication
- Configures `Authorization` with storage and connection manager
- Instantiates `AmarAgent` with Azure OpenAI client
- Creates `AgentApplication` to route and process requests

**Key Classes:**
- `ChatHistoryStoreItem`: Wraps `ChatHistory` for storage persistence
  - `store_item_to_json()`: Serializes chat history to dict for storage
  - `from_json_to_store_item()`: Deserializes from storage back to object
  - Used to maintain conversation context across message turns

**Activity Handlers:**
1. `@AGENT_APP.conversation_update("membersAdded")` → `on_members_added()`
   - Triggered when user joins the conversation
   - Sends welcome message: "Hello! I'm AMAR 🤖. How can i help you?"

2. `@AGENT_APP.activity("message")` → `on_message()`
   - Triggered when user sends a message
   - Shows "working" status update
   - Retrieves/initializes chat history from conversation state
   - Invokes the agent with user input and chat history
   - Saves updated chat history back to state
   - Sends agent's response to user

#### src/start_server.py
This file runs the server. Using the Microsoft 365 Agents SDK, it:
- Sets up an AioHTTP web server
- Configures JWT authorization middleware
- Exposes a `/api/messages` endpoint as the entry point for agent requests
- Initializes the CloudAdapter for handling agent communications
- Starts the agent process when a request is received
- Runs on localhost:3978 (default port)

#### src/agents/amar.py
**Agent definition and behavior** - This is a PASSIVE definition (blueprint):
- Defines `AmarAgent` class with finance-specific instructions
- Sets `MAX_CHAT_HISTORY_SIZE = 30` to prevent context window overflow
- Implements `invoke_agent(input, chat_history)` method:
  - Truncates chat history to last 30 messages if needed
  - Adds user message to chat history
  - Creates `ChatCompletionAgent` with Azure OpenAI service
  - Streams responses from the LLM
  - Accumulates response chunks into complete response
  - Returns response as plain string
  - Error handling: retries with error context if invocation fails
- Contains tool definitions for data queries (pandas, SharePoint, FRED, web search)

**Note:** This file only defines the agent - it doesn't execute until invoked by `app.py`

---

## Complete Application Flow

### Flow 1: User Joins Chat
```
1. User opens chat/joins conversation
   ↓
2. Microsoft Teams/Agent Framework fires "membersAdded" event
   ↓
3. app.py: @AGENT_APP.conversation_update("membersAdded") catches event
   ↓
4. app.py: on_members_added() executes
   ↓
5. Checks if added member is not the bot itself
   ↓
6. Sends welcome message to user
```

### Flow 2: User Sends Message (Main Flow)
```
1. User types message and sends
   ↓
2. HTTP POST → start_server.py: /api/messages endpoint
   ↓
3. start_server.py: JWT middleware validates request
   ↓
4. start_server.py: entry_point() receives request
   ↓
5. start_server.py: CloudAdapter processes the activity
   ↓
6. app.py: @AGENT_APP.activity("message") catches message event
   ↓
7. app.py: on_message() executes:

   [Step A: Show Working Status]
   → Sends "Hold tight 😊. I'm working on a response for you..."

   [Step B: Load Conversation Memory]
   → Retrieves ChatHistoryStoreItem from ConversationState
   → If first message: creates new ChatHistoryStoreItem()
   → If existing conversation: loads previous chat history

   [Step C: Invoke Agent]
   → Calls AGENT.invoke_agent(user_input, chat_history)
   → Routes to amar.py: invoke_agent() method

      [Inside amar.py:]
      → Truncates history to last 30 messages (if > 30)
      → Adds user's message to chat_history
      → Creates ChatCompletionAgent with:
        • Azure OpenAI service (GPT-4o-mini)
        • Agent name: "Amar"
        • Agent instructions (finance expert behavior)
        • Execution settings (function calling enabled)

      → Invokes agent.invoke() with chat history
      → Streams response chunks from Azure OpenAI
      → Accumulates chunks into complete response
      → Returns response as plain string

      [Error Handling:]
      → If exception occurs: retries with error context

   [Step D: Save Updated Memory]
   → Saves ChatHistoryStoreItem back to ConversationState
   → Chat history now includes both user message and agent response

   [Step E: Send Response to User]
   → Sends agent's response string to user's chat interface
```

### Key Architecture Points

1. **Separation of Concerns:**
   - `app.py`: Orchestration, state management, activity routing
   - `start_server.py`: HTTP server, authentication, request handling
   - `amar.py`: Agent logic, LLM interaction, response generation

2. **State Management:**
   - Each conversation has its own `ChatHistoryStoreItem`
   - Stored in `ConversationState.chatHistory`
   - Persists across multiple message exchanges
   - Automatically serialized/deserialized for storage

3. **Memory Management:**
   - 30-message history limit prevents context overflow
   - Oldest messages automatically truncated
   - Preserves recent conversation context

4. **Error Resilience:**
   - JWT authentication validates all requests
   - Agent invocation wrapped in try-except
   - Failed invocations retry with error context
   - User receives informative error messages
