# AMAR - Asset Management Assistant Robot

A Microsoft 365 Agent built with the Microsoft Agents SDK that helps analyze financial data, query macroeconomic information, and provide insights for asset management.

## 🏗️ Architecture

```
amar/
├── src/
│   ├── app.py                    # Main application & activity handlers
│   ├── main.py                   # Entry point
│   ├── start_server.py           # Server configuration
│   ├── agents/
│   │   └── amar.py              # Agent definition & instructions
│   └── plugins/
│       ├── __init__.py
│       └── execute_pandas_query_plugin.py  # Pandas query tool
├── .env.example                  # Environment variables template
├── requirements.txt              # Python dependencies
└── context.md                    # Detailed project documentation
```

## 🚀 Setup

### Prerequisites

- Python 3.10+
- Azure OpenAI account
- Microsoft Bot Framework registration
- ngrok (for local Teams testing)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/amar.git
   cd amar
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

5. **Required environment variables:**
   ```bash
   # Azure Bot Services
   CONNECTIONS__SERVICE_CONNECTION__SETTINGS__CLIENTID=
   CONNECTIONS__SERVICE_CONNECTION__SETTINGS__CLIENTSECRET=
   CONNECTIONS__SERVICE_CONNECTION__SETTINGS__TENANTID=

   # Azure OpenAI
   AZURE_OPENAI_ENDPOINT=
   AZURE_OPENAI_API_VERSION=
   AZURE_OPENAI_API_KEY=
   AZURE_OPENAI_DEPLOYMENT_NAME=

   # Blank Canvas API
   BLANK_CANVAS_BASE_URL=
   BLANK_CANVAS_ENDPOINT=
   BLANK_CANVAS_API_KEY=
   ```

## 🏃 Running

### Local Development

```bash
python -m src.main
```

Server runs on `http://localhost:3978`

### Testing with Teams

1. **Start ngrok:**
   ```bash
   ngrok http 3978
   ```

2. **Update Bot Configuration:**
   - Go to Azure Portal → Your Bot → Configuration
   - Set Messaging Endpoint: `https://YOUR_NGROK_URL.ngrok.io/api/messages`

3. **Test in Teams:**
   - Open Microsoft Teams
   - Find your bot
   - Send a message

## 📊 Example Queries

- "Show me all assets in GIF"
- "What is the total equity for GIF as of December 31, 2024?"
- "Compare revenue across all GIF assets for 2024"
- "Show me the revenue for Naturgy Energy Group"
- "Which asset had the highest revenue in 2024?"
