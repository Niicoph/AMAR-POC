from __future__ import annotations

from os import environ
from typing import Optional

import json
import logging
from dotenv import load_dotenv

# Get logger for this module
logger = logging.getLogger(__name__)

from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from microsoft_agents.hosting.core import (
    Authorization,
    AgentApplication,
    TurnState,
    TurnContext,
    MemoryStorage,
    StoreItem,
)
from microsoft_agents.hosting.aiohttp import CloudAdapter
from microsoft_agents.authentication.msal import MsalConnectionManager
from microsoft_agents.activity import Attachment, Activity, load_configuration_from_env
from semantic_kernel.contents import ChatHistory

from .agents.amar import AmarAgent

load_dotenv()
agents_sdk_config = load_configuration_from_env(environ)
STORAGE = MemoryStorage()
CONNECTION_MANAGER = MsalConnectionManager(**agents_sdk_config)
ADAPTER = CloudAdapter(connection_manager=CONNECTION_MANAGER)
AUTHORIZATION = Authorization(STORAGE, CONNECTION_MANAGER, **agents_sdk_config)

# Agent Object using AzureChatCompletion as Client
AGENT = AmarAgent(
    AzureChatCompletion(
        api_version=environ["AZURE_OPENAI_API_VERSION"],
        endpoint=environ["AZURE_OPENAI_ENDPOINT"],
        api_key=environ["AZURE_OPENAI_API_KEY"],
        deployment_name=environ.get("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini"),
    )
)

# object that routes and processes requests
AGENT_APP = AgentApplication[TurnState](
    storage=STORAGE, adapter=ADAPTER, authorization=AUTHORIZATION, **agents_sdk_config
)


# Stores conversation history in memory/state. Then its passed to the chat_history
class ChatHistoryStoreItem(StoreItem):

    def __init__(self, chat_history: Optional[ChatHistory] = None):
        self.chat_history = chat_history or ChatHistory()

    def store_item_to_json(self) -> dict:
        return self.chat_history.model_dump()

    @staticmethod
    def from_json_to_store_item(json_data: dict) -> ChatHistoryStoreItem:
        chat_history = ChatHistory.model_validate(json_data)
        return ChatHistoryStoreItem(chat_history)


# ===== Agent Activities =====
@AGENT_APP.conversation_update("membersAdded")
async def on_members_added(context: TurnContext, _state: TurnState):
    members_added = context.activity.members_added
    for member in members_added:
        if member.id != context.activity.recipient.id:
            await context.send_activity("Hello! I'm AMAR 🤖. How can i help you?")


@AGENT_APP.activity("message")
async def on_message(context: TurnContext, state: TurnState):
    user_message = context.activity.text
    logger.info(f"📩 Received message: {user_message[:100]}...")  # Log first 100 chars

    # Show typing indicator
    typing_activity = Activity(type="typing")
    await context.send_activity(typing_activity)

    # Retrieve or initialize chat history from conversation state
    chat_history_store_item = state.get_value(
        "ConversationState.chatHistory",
        lambda: ChatHistoryStoreItem(),
        target_cls=ChatHistoryStoreItem,
    )

    logger.info("🤖 Invoking AMAR agent...")

    # Invoke the agent, passing the user's input and the chat_history from memory
    amar_response = await AGENT.invoke_agent(
        user_message, chat_history_store_item.chat_history
    )

    # Save updated chat history back to state
    state.set_value("ConversationState.chatHistory", chat_history_store_item)

    logger.info(f"✅ Agent response ready ({len(amar_response)} chars)")

    # Send the agent's response to the user
    await context.send_activity(amar_response)
